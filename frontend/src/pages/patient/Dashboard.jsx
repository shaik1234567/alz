import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity, FileText, Heart, Users, AlertTriangle,
  TrendingDown, TrendingUp, Minus, ArrowRight
} from 'lucide-react'
import { Line } from 'react-chartjs-2'
import {
  Chart as ChartJS, CategoryScale, LinearScale,
  PointElement, LineElement, Title, Tooltip, Legend, Filler
} from 'chart.js'
import { getPatientProfile, getPredictions, getVisits } from '../../api'
import { useAuth } from '../../context/AuthContext'
import clsx from 'clsx'

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, Filler)

const severityColor = {
  NonDemented: 'badge-green',
  VeryMild: 'badge-yellow',
  Mild: 'badge-orange',
  Moderate: 'badge-red',
}

const trendIcon = {
  stable: <TrendingUp className="w-4 h-4 text-green-500" />,
  declining: <TrendingDown className="w-4 h-4 text-yellow-500" />,
  rapidly_declining: <TrendingDown className="w-4 h-4 text-red-500" />,
  insufficient_data: <Minus className="w-4 h-4 text-gray-400" />,
}

export default function PatientDashboard() {
  const { user } = useAuth()
  const [profile, setProfile] = useState(null)
  const [predictions, setPredictions] = useState([])
  const [visits, setVisits] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([
      getPatientProfile().catch(() => null),
      getPredictions().catch(() => ({ data: [] })),
      getVisits().catch(() => ({ data: [] })),
    ]).then(([p, preds, v]) => {
      setProfile(p?.data)
      setPredictions(preds.data)
      setVisits(v.data)
    }).finally(() => setLoading(false))
  }, [])

  const latestPred = predictions[0]

  // MMSE chart data
  const mmseData = {
    labels: visits.map((v) => new Date(v.visit_date).toLocaleDateString()),
    datasets: [
      {
        label: 'MMSE Score',
        data: visits.map((v) => v.mmse),
        borderColor: '#6366f1',
        backgroundColor: 'rgba(99,102,241,0.08)',
        fill: true,
        tension: 0.3,
        pointRadius: 4,
      },
    ],
  }

  const chartOptions = {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      y: { min: 0, max: 30, title: { display: true, text: 'MMSE Score' } },
    },
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600"></div>
      </div>
    )
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-gray-900">
          Welcome back, {user?.full_name?.split(' ')[0]} 👋
        </h1>
        <p className="text-gray-500 text-sm mt-1">Here's your health overview</p>
      </div>

      {/* Caretaker alert */}
      {latestPred?.caretaker_recommended && (
        <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-red-500 mt-0.5 flex-shrink-0" />
          <div>
            <p className="text-sm font-semibold text-red-800">Caretaker Recommended</p>
            <p className="text-sm text-red-700 mt-1">{latestPred.caretaker_trigger_reason}</p>
            <Link
              to="/patient/caretakers"
              className="inline-flex items-center gap-1 text-sm text-red-700 font-medium mt-2 hover:underline"
            >
              Find a caretaker <ArrowRight className="w-3 h-3" />
            </Link>
          </div>
        </div>
      )}

      {/* Stats grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Current Severity"
          value={latestPred?.severity_class || 'Not assessed'}
          badge={latestPred ? severityColor[latestPred.severity_class] : null}
          icon={<Activity className="w-5 h-5 text-primary-600" />}
          sub={latestPred ? `Risk score: ${latestPred.risk_score}/100` : 'Run prediction first'}
        />
        <StatCard
          label="MMSE Score"
          value={visits.length ? `${visits[visits.length - 1]?.mmse ?? '—'}/30` : '—'}
          icon={<FileText className="w-5 h-5 text-blue-600" />}
          sub={`${visits.length} visits recorded`}
        />
        <StatCard
          label="Trend"
          value={latestPred?.longitudinal_trend?.replace('_', ' ') || 'Insufficient data'}
          icon={trendIcon[latestPred?.longitudinal_trend || 'insufficient_data']}
          sub={latestPred?.mmse_slope != null ? `${latestPred.mmse_slope.toFixed(1)} pts/month` : ''}
        />
        <StatCard
          label="Caretaker Status"
          value={profile?.caretaker_recommended ? 'Recommended' : 'Not needed'}
          icon={<Users className="w-5 h-5 text-primary-600" />}
          sub={profile?.caretaker_recommended ? 'View matches below' : 'Condition stable'}
        />
      </div>

      {/* Charts + Actions row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* MMSE trend */}
        <div className="card lg:col-span-2">
          <h3 className="font-semibold text-gray-900 mb-4">MMSE Score Over Time</h3>
          {visits.length >= 2 ? (
            <Line data={mmseData} options={chartOptions} />
          ) : (
            <div className="flex flex-col items-center justify-center h-40 text-gray-400">
              <Minus className="w-8 h-8 mb-2" />
              <p className="text-sm">Add at least 2 visits to see your trend chart</p>
              <Link to="/patient/medical-records" className="text-primary-600 text-sm mt-2 hover:underline">
                Add a visit →
              </Link>
            </div>
          )}
        </div>

        {/* Quick actions */}
        <div className="card space-y-3">
          <h3 className="font-semibold text-gray-900 mb-1">Quick Actions</h3>
          <QuickAction
            to="/patient/medical-records"
            icon={<FileText className="w-4 h-4" />}
            label="Update Medical Records"
            desc="Add MMSE, CDR, and clinical data"
          />
          <QuickAction
            to="/patient/lifestyle"
            icon={<Heart className="w-4 h-4" />}
            label="Update Lifestyle"
            desc="Diet, sleep, activity, environment"
          />
          <QuickAction
            to="/patient/prediction"
            icon={<Activity className="w-4 h-4" />}
            label="Run New Prediction"
            desc="Get latest severity assessment"
          />
          <QuickAction
            to="/patient/caretakers"
            icon={<Users className="w-4 h-4" />}
            label="Browse Caretakers"
            desc="Find & request a caretaker"
          />
        </div>
      </div>

      {/* Recent predictions */}
      {predictions.length > 0 && (
        <div className="card">
          <h3 className="font-semibold text-gray-900 mb-4">Recent Predictions</h3>
          <div className="space-y-3">
            {predictions.slice(0, 5).map((pred) => (
              <div key={pred.id} className="flex items-center justify-between py-2 border-b border-gray-100 last:border-0">
                <div>
                  <span className={clsx('text-xs font-medium px-2 py-0.5 rounded-full',
                    pred.severity_class === 'NonDemented' ? 'bg-green-100 text-green-800' :
                    pred.severity_class === 'VeryMild' ? 'bg-yellow-100 text-yellow-800' :
                    pred.severity_class === 'Mild' ? 'bg-orange-100 text-orange-800' :
                    'bg-red-100 text-red-800'
                  )}>
                    {pred.severity_class}
                  </span>
                  <span className="text-sm text-gray-500 ml-3">
                    Risk: {pred.risk_score}/100
                  </span>
                </div>
                <span className="text-xs text-gray-400">
                  {new Date(pred.created_at).toLocaleDateString()}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function StatCard({ label, value, badge, icon, sub }) {
  return (
    <div className="card">
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-medium text-gray-500">{label}</span>
        <div className="w-9 h-9 bg-gray-50 rounded-lg flex items-center justify-center">{icon}</div>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-xl font-bold text-gray-900">{value}</span>
      </div>
      {sub && <p className="text-xs text-gray-400 mt-1">{sub}</p>}
    </div>
  )
}

function QuickAction({ to, icon, label, desc }) {
  return (
    <Link
      to={to}
      className="flex items-start gap-3 p-3 rounded-lg hover:bg-gray-50 transition-colors group"
    >
      <div className="w-8 h-8 bg-primary-100 rounded-lg flex items-center justify-center text-primary-600 flex-shrink-0">
        {icon}
      </div>
      <div>
        <p className="text-sm font-medium text-gray-900 group-hover:text-primary-600 transition-colors">{label}</p>
        <p className="text-xs text-gray-400">{desc}</p>
      </div>
    </Link>
  )
}
