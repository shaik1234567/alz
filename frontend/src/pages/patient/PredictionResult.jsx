import React, { useEffect, useState } from 'react'
import { Activity, RefreshCw, AlertTriangle, TrendingDown, CheckCircle, BarChart2, Brain } from 'lucide-react'
import { Bar } from 'react-chartjs-2'
import {
  Chart as ChartJS, CategoryScale, LinearScale,
  BarElement, Title, Tooltip, Legend
} from 'chart.js'
import toast from 'react-hot-toast'
import { getPredictions, runPrediction } from '../../api'
import AIChat from '../../components/AIChat'
import clsx from 'clsx'

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend)

const SEVERITY_CONFIG = {
  NonDemented:  { color: 'text-green-700',  bg: 'bg-green-100',  ring: 'ring-green-400',  label: 'Non Demented',  icon: '🟢' },
  VeryMild:     { color: 'text-yellow-700', bg: 'bg-yellow-100', ring: 'ring-yellow-400', label: 'Very Mild',     icon: '🟡' },
  Mild:         { color: 'text-orange-700', bg: 'bg-orange-100', ring: 'ring-orange-400', label: 'Mild',          icon: '🟠' },
  Moderate:     { color: 'text-red-700',    bg: 'bg-red-100',    ring: 'ring-red-400',    label: 'Moderate',      icon: '🔴' },
}

const TREND_CONFIG = {
  stable:             { color: 'text-green-600',  icon: '📈', label: 'Stable' },
  declining:          { color: 'text-yellow-600', icon: '📉', label: 'Declining' },
  rapidly_declining:  { color: 'text-red-600',    icon: '⚠️', label: 'Rapidly Declining' },
  insufficient_data:  { color: 'text-gray-500',   icon: '➖', label: 'Insufficient Data' },
}

export default function PredictionResult() {
  const [predictions, setPredictions] = useState([])
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)

  useEffect(() => {
    getPredictions()
      .then((res) => setPredictions(res.data))
      .finally(() => setLoading(false))
  }, [])

  const handleRunPrediction = async () => {
    setRunning(true)
    try {
      const res = await runPrediction()
      setPredictions((p) => [res.data, ...p])
      toast.success('Prediction complete')
    } catch (err) {
      toast.error(err.response?.data?.detail || 'Prediction failed. Make sure you have age and at least one visit with MMSE/CDR.')
    } finally {
      setRunning(false)
    }
  }

  const latest = predictions[0]
  const sev = latest ? SEVERITY_CONFIG[latest.severity_class] : null
  const trend = latest ? TREND_CONFIG[latest.longitudinal_trend] : null

  // SHAP bar chart
  const shapChart = latest?.shap_values
    ? (() => {
        const entries = Object.entries(latest.shap_values)
          .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
          .slice(0, 8)
        return {
          labels: entries.map(([k]) => k.replace(/_/g, ' ')),
          datasets: [{
            label: 'SHAP Value (impact on prediction)',
            data: entries.map(([, v]) => v),
            backgroundColor: entries.map(([, v]) => v >= 0 ? 'rgba(239,68,68,0.7)' : 'rgba(34,197,94,0.7)'),
            borderRadius: 4,
          }],
        }
      })()
    : null

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Prediction Results</h1>
          <p className="text-gray-500 text-sm mt-1">AI-powered Alzheimer's severity assessment</p>
        </div>
        <button
          onClick={handleRunPrediction}
          className="btn-primary flex items-center gap-2"
          disabled={running}
        >
          <RefreshCw className={clsx('w-4 h-4', running && 'animate-spin')} />
          {running ? 'Running...' : 'Run Prediction'}
        </button>
      </div>

      {!latest ? (
        <div className="card text-center py-16">
          <Activity className="w-12 h-12 text-gray-300 mx-auto mb-4" />
          <p className="text-gray-500 font-medium">No predictions yet</p>
          <p className="text-gray-400 text-sm mt-1 mb-4">
            Make sure you have added your age, at least one visit with MMSE and CDR scores.
          </p>
          <button onClick={handleRunPrediction} className="btn-primary" disabled={running}>
            {running ? 'Running...' : 'Run First Prediction'}
          </button>
        </div>
      ) : (
        <>
          {/* Main severity card */}
          <div className={clsx('card ring-2', sev?.ring)}>
            <div className="flex flex-col sm:flex-row sm:items-center gap-6">
              <div className={clsx('w-24 h-24 rounded-2xl flex items-center justify-center flex-shrink-0', sev?.bg)}>
                <span className="text-4xl">{sev?.icon}</span>
              </div>
              <div className="flex-1">
                <p className="text-sm font-medium text-gray-500">Current Severity</p>
                <h2 className={clsx('text-3xl font-bold', sev?.color)}>{sev?.label}</h2>
                <p className="text-gray-500 text-sm mt-1">
                  Overall risk score: <span className="font-semibold text-gray-900">{latest.risk_score}/100</span>
                  &nbsp;·&nbsp;Assessed {new Date(latest.created_at).toLocaleString()}
                </p>
              </div>
              {/* Risk bar */}
              <div className="w-full sm:w-32">
                <p className="text-xs text-gray-400 mb-1 text-center">Risk Score</p>
                <div className="h-3 bg-gray-200 rounded-full overflow-hidden">
                  <div
                    className={clsx('h-full rounded-full transition-all', {
                      'bg-green-500': latest.risk_score < 30,
                      'bg-yellow-500': latest.risk_score >= 30 && latest.risk_score < 60,
                      'bg-orange-500': latest.risk_score >= 60 && latest.risk_score < 80,
                      'bg-red-500': latest.risk_score >= 80,
                    })}
                    style={{ width: `${latest.risk_score}%` }}
                  />
                </div>
                <p className={clsx('text-sm font-bold text-center mt-1', sev?.color)}>{latest.risk_score}%</p>
              </div>
            </div>
          </div>

          {/* Detail cards row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {/* Trend */}
            <div className="card">
              <p className="text-xs font-medium text-gray-500 mb-2">Cognitive Trend</p>
              <div className="flex items-center gap-2">
                <span className="text-2xl">{trend?.icon}</span>
                <span className={clsx('font-semibold', trend?.color)}>{trend?.label}</span>
              </div>
              {latest.mmse_slope != null && (
                <p className="text-xs text-gray-400 mt-1">
                  MMSE: {latest.mmse_slope >= 0 ? '+' : ''}{latest.mmse_slope.toFixed(2)} pts/month
                </p>
              )}
            </div>

            {/* MRI */}
            <div className="card">
              <p className="text-xs font-medium text-gray-500 mb-2">MRI Analysis</p>
              {latest.mri_severity ? (
                <>
                  <p className="font-semibold text-gray-900">{latest.mri_severity}</p>
                  <p className="text-xs text-gray-400 mt-1">
                    Confidence: {(latest.mri_confidence * 100).toFixed(0)}%
                  </p>
                </>
              ) : (
                <p className="text-sm text-gray-400">No MRI scan uploaded</p>
              )}
            </div>

            {/* Tabular risk */}
            <div className="card">
              <p className="text-xs font-medium text-gray-500 mb-2">Clinical Risk</p>
              <p className="font-semibold text-gray-900">
                {latest.tabular_risk != null ? `${(latest.tabular_risk * 100).toFixed(0)}/100` : '—'}
              </p>
              <p className="text-xs text-gray-400 mt-1">From demographics & cognitive scores</p>
            </div>
          </div>

          {/* Grad-CAM heatmap — where the CNN focused on the scan */}
          {latest.grad_cam_path && (
            <div className="card">
              <h3 className="font-semibold text-gray-900 mb-3 flex items-center gap-2">
                <Brain className="w-4 h-4 text-primary-600" /> MRI Attention Map (Grad-CAM)
              </h3>
              <p className="text-xs text-gray-400 mb-4">
                Warmer (red/yellow) regions are the areas the CNN weighted most when
                classifying this scan as <span className="font-medium">{latest.mri_severity}</span>.
              </p>
              <div className="flex justify-center">
                <img
                  src={latest.grad_cam_path}
                  alt="Grad-CAM overlay of the MRI scan"
                  className="rounded-lg border border-gray-200 max-w-xs w-full"
                />
              </div>
            </div>
          )}

          {/* Caretaker alert */}
          {latest.caretaker_recommended && (
            <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-sm font-semibold text-red-800">Caretaker Recommended</p>
                <p className="text-sm text-red-700 mt-1">{latest.caretaker_trigger_reason}</p>
              </div>
            </div>
          )}

          {/* Clinical summary */}
          {latest.clinical_summary && (
            <div className="card">
              <h3 className="font-semibold text-gray-900 mb-3 flex items-center gap-2">
                <CheckCircle className="w-4 h-4 text-primary-600" /> Clinical Summary
              </h3>
              <p className="text-sm text-gray-700 leading-relaxed">{latest.clinical_summary}</p>
            </div>
          )}

          {/* SHAP explanation */}
          {shapChart && (
            <div className="card">
              <h3 className="font-semibold text-gray-900 mb-3 flex items-center gap-2">
                <BarChart2 className="w-4 h-4 text-primary-600" /> Feature Importance (SHAP)
              </h3>
              <p className="text-xs text-gray-400 mb-4">
                Red bars increase your risk. Green bars reduce it. Longer bar = stronger influence.
              </p>
              <Bar
                data={shapChart}
                options={{
                  indexAxis: 'y',
                  responsive: true,
                  plugins: { legend: { display: false } },
                  scales: { x: { title: { display: true, text: 'SHAP value' } } },
                }}
              />
            </div>
          )}

          {/* Top risk factors */}
          {latest.top_risk_factors?.length > 0 && !shapChart && (
            <div className="card">
              <h3 className="font-semibold text-gray-900 mb-3">Top Risk Factors</h3>
              <ul className="space-y-2">
                {latest.top_risk_factors.map((factor, i) => (
                  <li key={i} className="flex items-center gap-2 text-sm text-gray-700">
                    <span className="w-5 h-5 bg-red-100 text-red-700 rounded-full flex items-center justify-center text-xs font-bold flex-shrink-0">
                      {i + 1}
                    </span>
                    {factor.replace(/_/g, ' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Prediction history */}
          {predictions.length > 1 && (
            <div className="card">
              <h3 className="font-semibold text-gray-900 mb-4">Prediction History</h3>
              <div className="space-y-2">
                {predictions.map((pred, i) => {
                  const c = SEVERITY_CONFIG[pred.severity_class]
                  return (
                    <div key={pred.id} className="flex items-center justify-between py-2 border-b border-gray-100 last:border-0">
                      <div className="flex items-center gap-3">
                        <span className="text-lg">{c?.icon}</span>
                        <div>
                          <span className={clsx('text-sm font-medium', c?.color)}>{c?.label}</span>
                          <span className="text-xs text-gray-400 ml-2">Risk: {pred.risk_score}/100</span>
                        </div>
                      </div>
                      <span className="text-xs text-gray-400">
                        {new Date(pred.created_at).toLocaleDateString()}
                      </span>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* AI Clinical Assistant */}
          <AIChat predictionId={latest?.id} />
        </>
      )}
    </div>
  )
}
