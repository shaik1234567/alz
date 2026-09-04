import React, { useEffect, useState } from 'react'
import { MapPin, Star, Clock, CheckCircle, XCircle, Loader2, AlertCircle, Stethoscope, ShieldCheck } from 'lucide-react'
import toast from 'react-hot-toast'
import { findCaretakers, requestCaretaker, getMyRequests, getCarePlan } from '../../api'
import clsx from 'clsx'

const LEVEL_STYLE = {
  specialized: { color: 'text-red-700', bg: 'bg-red-50', border: 'border-red-200', dot: 'bg-red-500' },
  assisted:    { color: 'text-amber-700', bg: 'bg-amber-50', border: 'border-amber-200', dot: 'bg-amber-500' },
  companion:   { color: 'text-emerald-700', bg: 'bg-emerald-50', border: 'border-emerald-200', dot: 'bg-emerald-500' },
}

export default function CaretakerMatch() {
  const [caretakers, setCaretakers] = useState([])
  const [myRequests, setMyRequests] = useState([])
  const [carePlan, setCarePlan] = useState(null)
  const [loading, setLoading] = useState(true)
  const [requesting, setRequesting] = useState(null) // caretaker id being requested
  const [tab, setTab] = useState('browse') // 'browse' | 'requests'

  useEffect(() => {
    // Try to get user's location for distance-aware ranking
    const load = (lat, lon) => {
      Promise.all([
        findCaretakers(lat, lon),
        getMyRequests().catch(() => ({ data: [] })),
        getCarePlan().catch(() => ({ data: null })),
      ]).then(([ct, req, plan]) => {
        setCaretakers(ct.data)
        setMyRequests(req.data)
        setCarePlan(plan.data)
      }).finally(() => setLoading(false))
    }

    if (navigator.geolocation) {
      navigator.geolocation.getCurrentPosition(
        (pos) => load(pos.coords.latitude, pos.coords.longitude),
        () => load(null, null)
      )
    } else {
      load(null, null)
    }
  }, [])

  const handleRequest = async (caretakerId) => {
    setRequesting(caretakerId)
    try {
      const res = await requestCaretaker(caretakerId)
      setMyRequests((r) => [res.data, ...r])
      toast.success('Request sent to caretaker!')
    } catch (err) {
      toast.error(err.response?.data?.detail || 'Failed to send request')
    } finally {
      setRequesting(null)
    }
  }

  const requestedIds = new Set(myRequests.filter((r) => r.status === 'pending' || r.status === 'accepted').map((r) => r.caretaker_id))

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Find a Caretaker</h1>
        <p className="text-gray-500 text-sm mt-1">
          Caretakers ranked for your clinical needs — like a ride app, but for care
        </p>
      </div>

      {/* Clinical care-plan banner */}
      {carePlan && (() => {
        const s = LEVEL_STYLE[carePlan.level] || LEVEL_STYLE.companion
        return (
          <div className={clsx('rounded-xl border p-4 flex items-start gap-3', s.bg, s.border)}>
            <Stethoscope className={clsx('w-5 h-5 mt-0.5 flex-shrink-0', s.color)} />
            <div className="flex-1">
              <div className="flex items-center gap-2">
                <span className={clsx('w-2 h-2 rounded-full', s.dot)} />
                <p className={clsx('text-sm font-semibold', s.color)}>
                  Recommended care level: {carePlan.label}
                </p>
              </div>
              <p className="text-sm text-gray-600 mt-1">{carePlan.note}</p>
              {carePlan.key_services?.length > 0 && (
                <div className="flex flex-wrap gap-1.5 mt-2">
                  {carePlan.key_services.map((k) => (
                    <span key={k} className="px-2 py-0.5 bg-white/70 border border-gray-200 rounded-full text-xs text-gray-600">
                      {k.replace(/_/g, ' ')}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        )
      })()}

      {/* Tabs */}
      <div className="flex gap-1 bg-gray-100 rounded-lg p-1 w-fit">
        <button
          onClick={() => setTab('browse')}
          className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${tab === 'browse' ? 'bg-white shadow text-gray-900' : 'text-gray-500 hover:text-gray-700'}`}
        >
          Browse ({caretakers.length})
        </button>
        <button
          onClick={() => setTab('requests')}
          className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${tab === 'requests' ? 'bg-white shadow text-gray-900' : 'text-gray-500 hover:text-gray-700'}`}
        >
          My Requests ({myRequests.length})
        </button>
      </div>

      {tab === 'browse' && (
        <>
          {caretakers.length === 0 ? (
            <div className="card text-center py-16">
              <AlertCircle className="w-12 h-12 text-gray-300 mx-auto mb-4" />
              <p className="text-gray-500">No caretakers available in your area yet.</p>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {caretakers.map((ct) => (
                <CaretakerCard
                  key={ct.id}
                  caretaker={ct}
                  isRequested={requestedIds.has(ct.id)}
                  isRequesting={requesting === ct.id}
                  onRequest={() => handleRequest(ct.id)}
                />
              ))}
            </div>
          )}
        </>
      )}

      {tab === 'requests' && (
        <>
          {myRequests.length === 0 ? (
            <div className="card text-center py-12">
              <p className="text-gray-400">No requests sent yet.</p>
            </div>
          ) : (
            <div className="space-y-3">
              {myRequests.map((req) => (
                <div key={req.id} className="card flex items-center justify-between">
                  <div>
                    <p className="text-sm font-medium text-gray-900">Request #{req.id}</p>
                    <p className="text-xs text-gray-400">
                      Sent {new Date(req.requested_at).toLocaleString()}
                    </p>
                    {req.match_score && (
                      <p className="text-xs text-gray-500 mt-1">Match score: {req.match_score}/100</p>
                    )}
                  </div>
                  <StatusBadge status={req.status} />
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}

function CaretakerCard({ caretaker: ct, isRequested, isRequesting, onRequest }) {
  return (
    <div className="card hover:shadow-md transition-shadow">
      {/* Header */}
      <div className="flex items-start justify-between mb-3">
        <div className="flex items-center gap-3">
          {ct.avatar_url ? (
            <img src={ct.avatar_url} alt={ct.full_name} className="w-12 h-12 rounded-full object-cover border border-slate-200" />
          ) : (
            <div className="w-12 h-12 bg-primary-100 rounded-full flex items-center justify-center text-xl">
              👨‍⚕️
            </div>
          )}
          <div>
            <p className="font-semibold text-gray-900">{ct.full_name}</p>
            {ct.city && (
              <p className="text-xs text-gray-500 flex items-center gap-1">
                <MapPin className="w-3 h-3" /> {ct.city}
              </p>
            )}
          </div>
        </div>
        {ct.match_score != null && (
          <div className="text-right">
            <div className={clsx(
              'text-xs font-bold px-2 py-1 rounded-full',
              ct.match_score >= 70 ? 'bg-green-100 text-green-700' :
              ct.match_score >= 40 ? 'bg-yellow-100 text-yellow-700' :
              'bg-gray-100 text-gray-600'
            )}>
              {ct.match_score}% match
            </div>
          </div>
        )}
      </div>

      {/* Stats row */}
      <div className="flex flex-wrap gap-3 mb-3 text-xs text-gray-500">
        <span className="flex items-center gap-1">
          <Star className="w-3 h-3 text-yellow-400" />
          {ct.average_rating > 0 ? `${ct.average_rating.toFixed(1)} (${ct.total_reviews})` : 'No reviews yet'}
        </span>
        <span className="flex items-center gap-1">
          <Clock className="w-3 h-3" />
          {ct.years_experience} yr{ct.years_experience !== 1 ? 's' : ''} experience
        </span>
        {ct.distance_km != null && (
          <span className="flex items-center gap-1">
            <MapPin className="w-3 h-3" />
            {ct.distance_km} km away
          </span>
        )}
      </div>

      {/* Bio */}
      {ct.bio && (
        <p className="text-xs text-gray-600 mb-3 line-clamp-2">{ct.bio}</p>
      )}

      {/* Price */}
      {(ct.hourly_rate || ct.daily_rate) && (
        <div className="flex gap-4 mb-3 text-xs text-gray-600">
          {ct.hourly_rate && <span>💰 ₹{ct.hourly_rate}/hr</span>}
          {ct.daily_rate && <span>💰 ₹{ct.daily_rate}/day</span>}
        </div>
      )}

      {/* Tags */}
      <div className="flex flex-wrap gap-1.5 mb-4">
        {ct.specializes_in_dementia && (
          <span className="px-2 py-0.5 bg-primary-100 text-primary-700 rounded-full text-xs font-medium">
            Dementia specialist
          </span>
        )}
        {(ct.services_offered || []).slice(0, 3).map((s) => (
          <span key={s} className="px-2 py-0.5 bg-blue-50 text-blue-700 rounded-full text-xs">
            {s}
          </span>
        ))}
        {ct.services_offered?.length > 3 && (
          <span className="px-2 py-0.5 bg-gray-100 text-gray-500 rounded-full text-xs">
            +{ct.services_offered.length - 3} more
          </span>
        )}
      </div>

      {/* Why this match — Ola-style reasons */}
      {ct.match_reasons?.length > 0 && (
        <div className="mb-4 space-y-1">
          <p className="text-[11px] font-medium text-gray-400 uppercase tracking-wide">Why this match</p>
          {ct.match_reasons.slice(0, 4).map((r, i) => {
            const warn = r.startsWith('⚠')
            return (
              <div key={i} className={clsx('flex items-start gap-1.5 text-xs', warn ? 'text-amber-600' : 'text-gray-600')}>
                {warn
                  ? <span className="mt-0.5">{r}</span>
                  : <><ShieldCheck className="w-3.5 h-3.5 text-green-500 mt-0.5 flex-shrink-0" /><span>{r}</span></>}
              </div>
            )
          })}
        </div>
      )}

      {/* Action */}
      <button
        onClick={onRequest}
        disabled={isRequested || isRequesting || !ct.available}
        className={clsx(
          'w-full py-2 rounded-lg text-sm font-medium transition-colors flex items-center justify-center gap-2',
          isRequested
            ? 'bg-green-50 text-green-700 border border-green-200 cursor-default'
            : !ct.available
            ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
            : 'btn-primary'
        )}
      >
        {isRequesting
          ? <><Loader2 className="w-4 h-4 animate-spin" /> Sending...</>
          : isRequested
          ? <><CheckCircle className="w-4 h-4" /> Request Sent</>
          : !ct.available
          ? 'Not Available'
          : 'Request Caretaker'}
      </button>
    </div>
  )
}

function StatusBadge({ status }) {
  const config = {
    pending:  { color: 'bg-yellow-100 text-yellow-800', label: 'Pending', icon: <Clock className="w-3 h-3" /> },
    accepted: { color: 'bg-green-100 text-green-800',   label: 'Accepted', icon: <CheckCircle className="w-3 h-3" /> },
    rejected: { color: 'bg-red-100 text-red-800',       label: 'Rejected', icon: <XCircle className="w-3 h-3" /> },
    completed:{ color: 'bg-gray-100 text-gray-700',     label: 'Completed', icon: <CheckCircle className="w-3 h-3" /> },
  }
  const c = config[status] || config.pending
  return (
    <span className={clsx('inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium', c.color)}>
      {c.icon} {c.label}
    </span>
  )
}
