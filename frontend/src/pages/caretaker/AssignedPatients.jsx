import React, { useEffect, useState } from 'react'
import { UserCircle, AlertTriangle, MapPin, Navigation, Phone } from 'lucide-react'
import { getAssignedPatients } from '../../api'
import clsx from 'clsx'

const severityColor = {
  NonDemented: 'text-green-700 bg-green-100',
  VeryMild: 'text-yellow-700 bg-yellow-100',
  Mild: 'text-orange-700 bg-orange-100',
  Moderate: 'text-red-700 bg-red-100',
}

export default function AssignedPatients() {
  const [patients, setPatients] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    getAssignedPatients()
      .then((res) => setPatients(res.data))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">My Patients</h1>
        <p className="text-gray-500 text-sm mt-1">
          {patients.length} patient{patients.length !== 1 ? 's' : ''} currently assigned to you
        </p>
      </div>

      {patients.length === 0 ? (
        <div className="card text-center py-16">
          <UserCircle className="w-12 h-12 text-gray-200 mx-auto mb-4" />
          <p className="text-gray-400">No patients assigned yet.</p>
          <p className="text-gray-400 text-sm">Accept match requests to start seeing patients here.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {patients.map((p) => (
            <div key={p.match_id} className="card">
              <div className="flex items-start gap-4">
                {p.avatar_url ? (
                  <img src={p.avatar_url} alt={p.patient_name} className="w-12 h-12 rounded-full object-cover border border-slate-200 flex-shrink-0" />
                ) : (
                  <div className="w-12 h-12 bg-primary-100 rounded-full flex items-center justify-center flex-shrink-0">
                    <UserCircle className="w-7 h-7 text-primary-500" />
                  </div>
                )}
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-semibold text-gray-900 truncate">{p.patient_name}</p>
                    {p.severity && (
                      <span className={clsx('text-xs font-medium px-2 py-0.5 rounded-full flex-shrink-0', severityColor[p.severity])}>
                        {p.severity}
                      </span>
                    )}
                  </div>

                  {p.risk_score != null && (
                    <div className="mt-2">
                      <div className="flex items-center justify-between text-xs text-gray-500 mb-1">
                        <span>Risk Score</span>
                        <span className="font-medium">{p.risk_score}/100</span>
                      </div>
                      <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                        <div
                          className={clsx('h-full rounded-full', {
                            'bg-green-500': p.risk_score < 30,
                            'bg-yellow-500': p.risk_score >= 30 && p.risk_score < 60,
                            'bg-orange-500': p.risk_score >= 60 && p.risk_score < 80,
                            'bg-red-500': p.risk_score >= 80,
                          })}
                          style={{ width: `${p.risk_score}%` }}
                        />
                      </div>
                    </div>
                  )}

                  {p.caretaker_recommended && (
                    <div className="flex items-center gap-1.5 mt-2 text-xs text-red-600">
                      <AlertTriangle className="w-3 h-3" />
                      High-risk — caretaker attention needed
                    </div>
                  )}

                  {/* Location & contact */}
                  {(p.address || p.phone) && (
                    <div className="mt-3 pt-3 border-t border-slate-100 space-y-1.5">
                      {p.address && (
                        <p className="text-xs text-slate-500 flex items-start gap-1.5">
                          <MapPin className="w-3.5 h-3.5 mt-0.5 flex-shrink-0" /> {p.address}
                        </p>
                      )}
                      {p.phone && (
                        <a href={`tel:${p.phone}`} className="text-xs text-slate-600 flex items-center gap-1.5 hover:text-primary-700">
                          <Phone className="w-3.5 h-3.5" /> {p.phone}
                        </a>
                      )}
                      {p.latitude != null && p.longitude != null && (
                        <a
                          href={`https://www.google.com/maps/dir/?api=1&destination=${p.latitude},${p.longitude}`}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1.5 mt-1 text-xs font-medium text-white bg-primary-600 hover:bg-primary-700 px-3 py-1.5 rounded-lg transition-colors"
                        >
                          <Navigation className="w-3.5 h-3.5" /> Navigate to patient
                        </a>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
