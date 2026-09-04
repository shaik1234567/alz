/**
 * AIChat — patient Q&A panel powered by local Mistral 7B via Ollama.
 *
 * Features:
 *  - Shows LLM status badge (ready / offline)
 *  - Streaming responses — text appears token-by-token as the model generates
 *  - Multi-turn conversation with history context
 *  - Pre-loaded suggested questions
 *  - Falls back gracefully when Ollama is offline
 */

import React, { useState, useEffect, useRef } from 'react'
import { Bot, Send, Loader2, AlertCircle, CheckCircle, ChevronDown } from 'lucide-react'
import clsx from 'clsx'
import api from '../api'

const SUGGESTED_QUESTIONS = [
  "What does my current severity level mean?",
  "Why is a caretaker being recommended for me?",
  "What lifestyle changes would help reduce my risk?",
  "What does my MMSE score indicate?",
  "How fast is my condition progressing?",
  "What does the MRI result mean?",
  "What are the most important risk factors for me?",
  "Should I be worried about my current risk score?",
]

export default function AIChat({ predictionId }) {
  const [messages, setMessages]     = useState([])
  const [input, setInput]           = useState('')
  const [streaming, setStreaming]   = useState(false)
  const [llmStatus, setLlmStatus]   = useState(null)  // null = loading
  const [showSuggested, setShowSuggested] = useState(true)
  const bottomRef = useRef(null)
  const abortRef  = useRef(null)

  // Check LLM status on mount
  useEffect(() => {
    api.get('/llm/status')
      .then(res => setLlmStatus(res.data))
      .catch(() => setLlmStatus({ ready: false, ollama_running: false }))
  }, [])

  // Auto-scroll to bottom as tokens arrive
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendMessage = async (text) => {
    const question = text || input.trim()
    if (!question || streaming) return

    setInput('')
    setShowSuggested(false)

    // Add user message
    const userMsg = { role: 'user', content: question }
    const history = [...messages, userMsg]
    setMessages(history)

    // Add empty assistant message that we'll stream into
    const assistantMsg = { role: 'assistant', content: '', streaming: true }
    setMessages([...history, assistantMsg])
    setStreaming(true)

    try {
      // Build the SSE request
      const response = await fetch('/api/llm/chat/stream', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${localStorage.getItem('token')}`,
        },
        body: JSON.stringify({
          question,
          prediction_id: predictionId || null,
          history: messages.map(m => ({ role: m.role, content: m.content })),
        }),
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }

      const reader  = response.body.getReader()
      const decoder = new TextDecoder()
      let fullText  = ''

      abortRef.current = reader

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        const chunk = decoder.decode(value, { stream: true })
        const lines = chunk.split('\n')

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const data = line.slice(6).trim()
          if (data === '[DONE]') break

          try {
            const obj = JSON.parse(data)
            if (obj.token) {
              fullText += obj.token
              // Update the last message in-place
              setMessages(prev => {
                const updated = [...prev]
                updated[updated.length - 1] = {
                  role: 'assistant',
                  content: fullText,
                  streaming: true,
                }
                return updated
              })
            }
            if (obj.error) {
              fullText += `\n[Error: ${obj.error}]`
            }
          } catch {
            // ignore parse errors on partial chunks
          }
        }
      }

      // Mark streaming complete
      setMessages(prev => {
        const updated = [...prev]
        updated[updated.length - 1] = { role: 'assistant', content: fullText, streaming: false }
        return updated
      })

    } catch (err) {
      setMessages(prev => {
        const updated = [...prev]
        updated[updated.length - 1] = {
          role: 'assistant',
          content: 'Sorry, I could not connect to the AI assistant. Make sure Ollama is running.',
          streaming: false,
          error: true,
        }
        return updated
      })
    } finally {
      setStreaming(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="card flex flex-col h-[560px]">
      {/* Header */}
      <div className="flex items-center justify-between mb-4 flex-shrink-0">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 bg-primary-100 rounded-lg flex items-center justify-center">
            <Bot className="w-4 h-4 text-primary-600" />
          </div>
          <div>
            <h3 className="font-semibold text-gray-900 text-sm">AI Clinical Assistant</h3>
            <p className="text-xs text-gray-400">Powered by Mistral 7B (local)</p>
          </div>
        </div>
        <LLMStatusBadge status={llmStatus} />
      </div>

      {/* Offline notice */}
      {llmStatus && !llmStatus.ready && (
        <div className="mb-3 p-3 bg-amber-50 border border-amber-200 rounded-lg flex-shrink-0">
          <p className="text-xs font-medium text-amber-800 flex items-center gap-1.5">
            <AlertCircle className="w-3.5 h-3.5" />
            {llmStatus.ollama_running
              ? `Model not downloaded. Run: ollama run ${llmStatus.model}`
              : 'Ollama is not running. Install from ollama.com then run: ollama serve'}
          </p>
          {llmStatus.setup_command && (
            <code className="mt-1 block text-xs bg-amber-100 text-amber-900 px-2 py-1 rounded font-mono">
              {llmStatus.setup_command}
            </code>
          )}
        </div>
      )}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto space-y-3 pr-1 min-h-0">
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full text-center py-4">
            <Bot className="w-10 h-10 text-gray-200 mb-3" />
            <p className="text-sm text-gray-500 font-medium">Ask me about your results</p>
            <p className="text-xs text-gray-400 mt-1">
              I have access to your latest prediction data and can answer specific questions
            </p>
          </div>
        )}

        {messages.map((msg, i) => (
          <MessageBubble key={i} message={msg} />
        ))}

        <div ref={bottomRef} />
      </div>

      {/* Suggested questions */}
      {showSuggested && messages.length === 0 && (
        <div className="flex-shrink-0 mt-3">
          <button
            onClick={() => setShowSuggested(s => !s)}
            className="text-xs text-gray-400 flex items-center gap-1 mb-2 hover:text-gray-600"
          >
            <ChevronDown className="w-3 h-3" /> Suggested questions
          </button>
          <div className="flex flex-wrap gap-1.5">
            {SUGGESTED_QUESTIONS.slice(0, 4).map((q) => (
              <button
                key={q}
                onClick={() => sendMessage(q)}
                disabled={streaming || (llmStatus && !llmStatus.ready)}
                className="text-xs px-2.5 py-1.5 bg-primary-50 text-primary-700 rounded-full
                           hover:bg-primary-100 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Input */}
      <div className="flex gap-2 mt-3 flex-shrink-0">
        <textarea
          className="input flex-1 resize-none text-sm"
          rows={1}
          placeholder={llmStatus?.ready
            ? "Ask a question about your results..."
            : "AI assistant offline — start Ollama to enable"}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={streaming}
        />
        <button
          onClick={() => sendMessage()}
          disabled={!input.trim() || streaming}
          className="btn-primary px-3 flex-shrink-0 flex items-center justify-center"
          aria-label="Send message"
        >
          {streaming
            ? <Loader2 className="w-4 h-4 animate-spin" />
            : <Send className="w-4 h-4" />}
        </button>
      </div>
    </div>
  )
}

function MessageBubble({ message }) {
  const isUser = message.role === 'user'
  return (
    <div className={clsx('flex', isUser ? 'justify-end' : 'justify-start')}>
      {!isUser && (
        <div className="w-6 h-6 bg-primary-100 rounded-full flex items-center justify-center flex-shrink-0 mr-2 mt-1">
          <Bot className="w-3 h-3 text-primary-600" />
        </div>
      )}
      <div
        className={clsx(
          'max-w-[85%] rounded-2xl px-3.5 py-2.5 text-sm',
          isUser
            ? 'bg-primary-600 text-white rounded-tr-sm'
            : message.error
            ? 'bg-red-50 text-red-700 border border-red-200 rounded-tl-sm'
            : 'bg-gray-100 text-gray-800 rounded-tl-sm'
        )}
      >
        <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
        {message.streaming && (
          <span className="inline-block w-1.5 h-3.5 bg-current opacity-70 animate-pulse ml-0.5" />
        )}
      </div>
    </div>
  )
}

function LLMStatusBadge({ status }) {
  if (!status) return (
    <span className="text-xs text-gray-400 flex items-center gap-1">
      <Loader2 className="w-3 h-3 animate-spin" /> Checking...
    </span>
  )
  if (status.ready) return (
    <span className="text-xs text-green-700 bg-green-100 px-2 py-0.5 rounded-full flex items-center gap-1">
      <CheckCircle className="w-3 h-3" /> Ready
    </span>
  )
  return (
    <span className="text-xs text-amber-700 bg-amber-100 px-2 py-0.5 rounded-full flex items-center gap-1">
      <AlertCircle className="w-3 h-3" /> Offline
    </span>
  )
}
