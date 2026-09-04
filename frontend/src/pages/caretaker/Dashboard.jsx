import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Users, Bell, UserCircle, Star, ArrowRight } from 'lucide-react'
import { getAssignedPatients, getMatchRequests, getCaretakerProfile } from '../../api'
import { useAuth } from '../../context/AuthContext'
import clsx from 'clsx'

const severityColor = {
  NonDemented: 'text-green-700 bg-green-100',
  VeryMild: 'text-yellow-700 bg-yellow-100',
  Mild: 'text-orange-700 bg-orange-100',
  Moderate: 'text-red-700 bg-red-100',
}

export default function CaretakerDashboard() {
  const { user } = useAuth()
  const [profile, setProfile] = useState(null)
  const [patients, setPatients] = useState([])
  const [requests, setRequests] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([
      getCaretakerProfile().catch(() => null),
      getAssignedPatients().catch(() => ({ data: [] })),
      getMatchRequests().catch(() => ({ data: [] })),
    ]).then(([p, pat, req]) => {
      setProfile(p?.data)
      setPatients(pat.data)
      setRequests(req.data)
    }).finally(() => setLoading(false))
  }, [])

  const pendingRequests = requests.filter((r) => r.status === 'pending')

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">
          Welcome, {user?.full_name?.split(' ')[0]} 👋
        </h1>
        <p className="text-gray-500 text-sm mt-1">Your caretaker dashboard</p>
      </div>

      {/* Pending requests alert */}
      {pendingRequests.length > 0 && (
        <div className="bg-primary-50 border border-primary-200 rounded-xl p-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Bell className="w-5 h-5 text-primary-600" />
            <div>
              <p className="text-sm font-semibold text-primary-900">
                {pendingRequests.length} new match request{pendingRequests.length > 1 ? 's' : ''}
              </p>
              <p className="text-xs text-primary-600">Patients are requesting your services</p>
            </div>
          </div>
          <Link to="/caretaker/requests" className="btn-primary text-sm py-1.5">
            Review
          </Link>
        </div>
      )}

      {/* Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="card">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm text-gray-500">Active Patients</span>
            <Users className="w-5 h-5 text-primary-500" />
          </div>
          <p className="text-2xl font-bold text-gray-900">{patients.length}</p>
        </div>
        <div className="card">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm text-gray-500">Pending Requests</span>
            <Bell className="w-5 h-5 text-yellow-500" />
          </div>
          <p className="text-2xl font-bold text-gray-900">{pendingRequests.length}</p>
        </div>
        <div className="card">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm text-gray-500">Your Rating</span>
            <Star className="w-5 h-5 text-yellow-400" />
          </div>
          <p className="text-2xl font-bold text-gray-900">
            {profile?.average_rating > 0 ? `${profile.average_rating.toFixed(1)}/5` : '—'}
          </p>
        </div>
      </div>

      {/* Profile status */}
      {profile && !profile.bio && (
        <div className="card border-dashed border-2 border-gray-300 flex items-center justify-between">
          <div>
            <p className="text-sm font-medium text-gray-700">Complete your profile</p>
            <p className="text-xs text-gray-400">Add your bio, rates, and services to attract patients</p>
          </div>
          <Link to="/caretaker/profile" className="btn-secondary text-sm">
            Set up profile <ArrowRight className="w-3 h-3 inline ml-1" />
          </Link>
        </div>
      )}

      {/* Assigned patients */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h3 className="font-semibold text-gray-900">Assigned Patients</h3>
          <Link to="/caretaker/patients" className="text-xs text-primary-600 hover:underline">
            View all
          </Link>
        </div>
        {patients.length === 0 ? (
          <p className="text-gray-400 text-sm text-center py-8">No patients assigned yet.</p>
        ) : (
          <div className="space-y-3">
            {patients.slice(0, 4).map((p) => (
              <div key={p.match_id} className="flex items-center justify-between py-2 border-b border-gray-100 last:border-0">
                <div className="flex items-center gap-3">
                  <div className="w-9 h-9 bg-gray-100 rounded-full flex items-center justify-center">
                    <UserCircle className="w-5 h-5 text-gray-400" />
                  </div>
                  <div>
                    <p className="text-sm font-medium text-gray-900">{p.patient_name}</p>
                    <p className="text-xs text-gray-400">Risk: {p.risk_score}/100</p>
                  </div>
                </div>
                {p.severity && (
                  <span className={clsx('text-xs font-medium px-2 py-0.5 rounded-full', severityColor[p.severity])}>
                    {p.severity}
                  </span>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Quick links */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <Link to="/caretaker/profile" className="card hover:shadow-md transition-shadow flex items-center gap-4">
          <div className="w-10 h-10 bg-primary-100 rounded-xl flex items-center justify-center">
            <UserCircle className="w-5 h-5 text-primary-600" />
          </div>
          <div>
            <p className="text-sm font-semibold text-gray-900">My Profile</p>
            <p className="text-xs text-gray-400">Update rates, services, location</p>
          </div>
        </Link>
        <Link to="/caretaker/requests" className="card hover:shadow-md transition-shadow flex items-center gap-4">
          <div className="w-10 h-10 bg-yellow-100 rounded-xl flex items-center justify-center">
            <Bell className="w-5 h-5 text-yellow-600" />
          </div>
          <div>
            <p className="text-sm font-semibold text-gray-900">Match Requests</p>
            <p className="text-xs text-gray-400">Accept or decline patient requests</p>
          </div>
        </Link>
      </div>
    </div>
  )
}
