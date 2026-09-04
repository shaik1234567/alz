import React, { useEffect, useState } from 'react'
import { CheckCircle, XCircle, Clock, Loader2 } from 'lucide-react'
import toast from 'react-hot-toast'
import { getMatchRequests, acceptMatch, rejectMatch } from '../../api'
import clsx from 'clsx'

const STATUS_CONFIG = {
  pending:  { color: 'bg-yellow-100 text-yellow-800', label: 'Pending',   icon: Clock },
  accepted: { color: 'bg-green-100 text-green-800',   label: 'Accepted',  icon: CheckCircle },
  rejected: { color: 'bg-red-100 text-red-800',       label: 'Rejected',  icon: XCircle },
  completed:{ color: 'bg-gray-100 text-gray-600',     label: 'Completed', icon: CheckCircle },
}

export default function MatchRequests() {
  const [requests, setRequests] = useState([])
  const [loading, setLoading] = useState(true)
  const [actioning, setActioning] = useState(null)

  useEffect(() => {
    getMatchRequests()
      .then((res) => setRequests(res.data))
      .finally(() => setLoading(false))
  }, [])

  const handleAccept = async (id) => {
    setActioning(id)
    try {
      await acceptMatch(id)
      setRequests((r) => r.map((req) => req.id === id ? { ...req, status: 'accepted' } : req))
      toast.success('Request accepted')
    } catch {
      toast.error('Failed to accept request')
    } finally {
      setActioning(null)
    }
  }

  const handleReject = async (id) => {
    setActioning(id)
    try {
      await rejectMatch(id)
      setRequests((r) => r.map((req) => req.id === id ? { ...req, status: 'rejected' } : req))
      toast.success('Request declined')
    } catch {
      toast.error('Failed to reject request')
    } finally {
      setActioning(null)
    }
  }

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  const pending = requests.filter((r) => r.status === 'pending')
  const others = requests.filter((r) => r.status !== 'pending')

  return (
    <div className="p-6 max-w-3xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Match Requests</h1>
        <p className="text-gray-500 text-sm mt-1">
          {pending.length} pending · {requests.length} total
        </p>
      </div>

      {requests.length === 0 ? (
        <div className="card text-center py-16">
          <Clock className="w-12 h-12 text-gray-200 mx-auto mb-4" />
          <p className="text-gray-400">No match requests yet.</p>
          <p className="text-gray-400 text-sm">Make sure your profile is complete and you're available.</p>
        </div>
      ) : (
        <>
          {/* Pending */}
          {pending.length > 0 && (
            <div className="space-y-3">
              <h2 className="text-sm font-semibold text-gray-600 uppercase tracking-wide">Pending ({pending.length})</h2>
              {pending.map((req) => (
                <RequestCard
                  key={req.id}
                  request={req}
                  onAccept={() => handleAccept(req.id)}
                  onReject={() => handleReject(req.id)}
                  actioning={actioning === req.id}
                />
              ))}
            </div>
          )}

          {/* History */}
          {others.length > 0 && (
            <div className="space-y-3">
              <h2 className="text-sm font-semibold text-gray-600 uppercase tracking-wide">History</h2>
              {others.map((req) => (
                <RequestCard key={req.id} request={req} />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}

function RequestCard({ request: req, onAccept, onReject, actioning }) {
  const sc = STATUS_CONFIG[req.status]
  const Icon = sc?.icon || Clock

  return (
    <div className="card">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-sm font-semibold text-gray-900">Request #{req.id}</p>
          <p className="text-xs text-gray-400 mt-0.5">
            {new Date(req.requested_at).toLocaleString()}
          </p>
          {req.match_score != null && (
            <p className="text-xs text-gray-500 mt-1">Match score: {req.match_score}/100</p>
          )}
          {req.notes && (
            <p className="text-sm text-gray-600 mt-2 bg-gray-50 rounded p-2">{req.notes}</p>
          )}
        </div>
        <span className={clsx('inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium', sc?.color)}>
          <Icon className="w-3 h-3" /> {sc?.label}
        </span>
      </div>

      {req.status === 'pending' && onAccept && (
        <div className="flex gap-3 mt-4">
          <button
            onClick={onAccept}
            disabled={actioning}
            className="flex-1 flex items-center justify-center gap-2 py-2 bg-green-600 text-white rounded-lg text-sm font-medium hover:bg-green-700 transition-colors disabled:opacity-50"
          >
            {actioning ? <Loader2 className="w-4 h-4 animate-spin" /> : <CheckCircle className="w-4 h-4" />}
            Accept
          </button>
          <button
            onClick={onReject}
            disabled={actioning}
            className="flex-1 flex items-center justify-center gap-2 py-2 bg-white border border-red-300 text-red-600 rounded-lg text-sm font-medium hover:bg-red-50 transition-colors disabled:opacity-50"
          >
            {actioning ? <Loader2 className="w-4 h-4 animate-spin" /> : <XCircle className="w-4 h-4" />}
            Decline
          </button>
        </div>
      )}
    </div>
  )
}
