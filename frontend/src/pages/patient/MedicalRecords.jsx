import React, { useEffect, useState } from 'react'
import { Plus, Upload, FlaskConical, Brain, Trash2, MapPin } from 'lucide-react'
import toast from 'react-hot-toast'
import {
  getPatientProfile, updatePatientProfile, uploadPatientAvatar,
  getVisits, createVisit, deleteVisit,
  getMRIScans, uploadMRI, updateMRIMetrics, deleteMRI,
} from '../../api'
import AvatarUpload from '../../components/AvatarUpload'
import LocationPicker from '../../components/LocationPicker'

// ── Helpers ──────────────────────────────────────────────────────────────────

function FormSection({ title, icon, children }) {
  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-5">
        <div className="w-8 h-8 bg-primary-100 rounded-lg flex items-center justify-center text-primary-600">
          {icon}
        </div>
        <h2 className="font-semibold text-gray-900">{title}</h2>
      </div>
      {children}
    </div>
  )
}

function Field({ label, required, children }) {
  return (
    <div>
      <label className="label">
        {label} {required && <span className="text-red-400">*</span>}
      </label>
      {children}
    </div>
  )
}

function Toggle({ label, checked, onChange }) {
  return (
    <label className="flex items-center gap-3 cursor-pointer">
      <div
        className={`relative w-10 h-6 rounded-full transition-colors ${
          checked ? 'bg-primary-600' : 'bg-gray-300'
        }`}
        onClick={() => onChange(!checked)}
        role="checkbox"
        aria-checked={checked}
        tabIndex={0}
        onKeyDown={(e) => e.key === ' ' && onChange(!checked)}
      >
        <div
          className={`absolute top-1 w-4 h-4 bg-white rounded-full shadow transition-transform ${
            checked ? 'translate-x-5' : 'translate-x-1'
          }`}
        />
      </div>
      <span className="text-sm text-gray-700">{label}</span>
    </label>
  )
}

// ── Main component ────────────────────────────────────────────────────────────

export default function MedicalRecords() {
  const [profile, setProfile] = useState(null)
  const [visits, setVisits] = useState([])
  const [mriScans, setMriScans] = useState([])
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [tab, setTab] = useState('profile')

  // New visit form
  const [visitForm, setVisitForm] = useState({
    visit_date: new Date().toISOString().split('T')[0],
    mmse: '', cdr: '', adas_cog: '', notes: '',
  })
  const [mriMetrics, setMriMetrics] = useState({ nwbv: '', etiv: '', asf: '' })
  const [mriFile, setMriFile] = useState(null)
  const [uploadingMri, setUploadingMri] = useState(false)
  const [selectedScanId, setSelectedScanId] = useState(null)

  useEffect(() => {
    Promise.all([
      getPatientProfile(),
      getVisits().catch(() => ({ data: [] })),
      getMRIScans().catch(() => ({ data: [] })),
    ]).then(([p, v, m]) => {
      setProfile(p.data)
      setVisits(v.data)
      setMriScans(m.data)
      if (m.data.length) setSelectedScanId(m.data[0].id)
    }).finally(() => setLoading(false))
  }, [])

  const pf = (field, val) => setProfile((p) => ({ ...p, [field]: val }))

  const saveProfile = async () => {
    if (!profile?.avatar_url) {
      toast.error('Please upload a profile picture first')
      return
    }
    setSaving(true)
    try {
      await updatePatientProfile(profile)
      toast.success('Profile saved')
    } catch {
      toast.error('Failed to save profile')
    } finally {
      setSaving(false)
    }
  }

  const addVisit = async () => {
    if (!visitForm.visit_date || !visitForm.mmse) {
      toast.error('Visit date and MMSE score are required')
      return
    }
    setSaving(true)
    try {
      const res = await createVisit({
        ...visitForm,
        mmse: parseFloat(visitForm.mmse),
        cdr: visitForm.cdr ? parseFloat(visitForm.cdr) : null,
        adas_cog: visitForm.adas_cog ? parseFloat(visitForm.adas_cog) : null,
      })
      setVisits((v) => [...v, res.data].sort((a, b) => a.visit_date.localeCompare(b.visit_date)))
      setVisitForm({ visit_date: new Date().toISOString().split('T')[0], mmse: '', cdr: '', adas_cog: '', notes: '' })
      toast.success('Visit added')
    } catch {
      toast.error('Failed to add visit')
    } finally {
      setSaving(false)
    }
  }

  const handleMriUpload = async () => {
    if (!mriFile) return
    setUploadingMri(true)
    try {
      const res = await uploadMRI(mriFile)
      const newScan = res.data
      setMriScans((s) => [newScan, ...s])
      setSelectedScanId(newScan.id)
      setMriFile(null)
      toast.success('MRI uploaded successfully')
    } catch {
      toast.error('MRI upload failed')
    } finally {
      setUploadingMri(false)
    }
  }

  const handleDeleteVisit = async (visitId) => {
    if (!window.confirm('Delete this visit?')) return
    try {
      await deleteVisit(visitId)
      setVisits((v) => v.filter((x) => x.id !== visitId))
      toast.success('Visit deleted')
    } catch {
      toast.error('Failed to delete visit')
    }
  }

  const handleDeleteMri = async (scanId) => {
    if (!window.confirm('Delete this MRI scan? This cannot be undone.')) return
    try {
      await deleteMRI(scanId)
      setMriScans((s) => {
        const next = s.filter((sc) => sc.id !== scanId)
        if (selectedScanId === scanId) setSelectedScanId(next[0]?.id || null)
        return next
      })
      toast.success('MRI scan deleted')
    } catch {
      toast.error('Failed to delete scan')
    }
  }

  const saveMriMetrics = async () => {
    if (!selectedScanId) return
    setSaving(true)
    try {
      const payload = {}
      if (mriMetrics.nwbv) payload.nwbv = parseFloat(mriMetrics.nwbv)
      if (mriMetrics.etiv) payload.etiv = parseFloat(mriMetrics.etiv)
      if (mriMetrics.asf) payload.asf = parseFloat(mriMetrics.asf)
      const res = await updateMRIMetrics(selectedScanId, payload)
      setMriScans((s) => s.map((sc) => sc.id === selectedScanId ? res.data : sc))
      toast.success('MRI metrics saved')
    } catch {
      toast.error('Failed to save MRI metrics')
    } finally {
      setSaving(false)
    }
  }

  if (loading) return <div className="flex items-center justify-center h-64"><div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" /></div>

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Medical Records</h1>
        <p className="text-gray-500 text-sm mt-1">Keep your health data up to date for accurate predictions</p>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 bg-gray-100 rounded-lg p-1 w-fit">
        {[
          { id: 'profile', label: 'Demographics & History' },
          { id: 'visits', label: 'Clinical Visits' },
          { id: 'mri', label: 'MRI Scans' },
        ].map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`px-4 py-1.5 rounded-md text-sm font-medium transition-colors ${
              tab === t.id ? 'bg-white shadow text-gray-900' : 'text-gray-500 hover:text-gray-700'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* ── Tab: Profile ── */}
      {tab === 'profile' && (
        <>
          <FormSection title="Profile Picture" icon={<FlaskConical className="w-4 h-4" />}>
            <AvatarUpload
              value={profile?.avatar_url}
              required
              uploadFn={uploadPatientAvatar}
              onUploaded={(url) => pf('avatar_url', url)}
            />
          </FormSection>

          <FormSection title="Home Location" icon={<MapPin className="w-4 h-4" />}>
            <p className="text-xs text-slate-500 mb-3">
              Type your address and press Find, or click the map to drop a pin on your exact home.
              A matched caretaker uses this to reach you.
            </p>
            <LocationPicker
              value={{ address: profile?.address, latitude: profile?.latitude, longitude: profile?.longitude }}
              onChange={(loc) => setProfile((p) => ({ ...p, ...loc }))}
            />
          </FormSection>

          <FormSection title="Demographics" icon={<FlaskConical className="w-4 h-4" />}>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Field label="Age" required>
                <input type="number" className="input" value={profile?.age || ''} onChange={(e) => pf('age', parseInt(e.target.value))} min={1} max={120} />
              </Field>
              <Field label="Gender">
                <select className="input" value={profile?.gender || ''} onChange={(e) => pf('gender', e.target.value)}>
                  <option value="">Select</option>
                  <option value="M">Male</option>
                  <option value="F">Female</option>
                </select>
              </Field>
              <Field label="Education (years)">
                <input type="number" className="input" value={profile?.education_years || ''} onChange={(e) => pf('education_years', parseInt(e.target.value))} min={0} max={30} />
              </Field>
              <Field label="Socioeconomic Status (1-5)">
                <input type="number" className="input" value={profile?.ses || ''} onChange={(e) => pf('ses', parseInt(e.target.value))} min={1} max={5} />
              </Field>
              <Field label="Living Situation">
                <select className="input" value={profile?.living_situation || ''} onChange={(e) => pf('living_situation', e.target.value)}>
                  <option value="">Select</option>
                  <option value="alone">Living alone</option>
                  <option value="family">With family</option>
                  <option value="facility">Care facility</option>
                </select>
              </Field>
            </div>
          </FormSection>

          <FormSection title="Medical History" icon={<Plus className="w-4 h-4" />}>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Field label="ApoE4 Alleles (0/1/2)">
                <select className="input" value={profile?.apoe4_alleles ?? 0} onChange={(e) => pf('apoe4_alleles', parseInt(e.target.value))}>
                  <option value={0}>0 — No alleles</option>
                  <option value={1}>1 — Heterozygous</option>
                  <option value={2}>2 — Homozygous</option>
                </select>
              </Field>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
              {[
                ['family_history', 'Family history of Alzheimer\'s'],
                ['diabetes', 'Diabetes'],
                ['hypertension', 'Hypertension'],
                ['cardiovascular_disease', 'Cardiovascular disease'],
                ['head_injury', 'History of head injury'],
                ['depression', 'Depression / mental health history'],
              ].map(([key, label]) => (
                <Toggle
                  key={key}
                  label={label}
                  checked={!!profile?.[key]}
                  onChange={(val) => pf(key, val)}
                />
              ))}
            </div>
          </FormSection>

          <div className="flex justify-end">
            <button onClick={saveProfile} className="btn-primary" disabled={saving}>
              {saving ? 'Saving...' : 'Save profile'}
            </button>
          </div>
        </>
      )}

      {/* ── Tab: Visits ── */}
      {tab === 'visits' && (
        <>
          <FormSection title="Add Clinical Visit" icon={<Plus className="w-4 h-4" />}>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <Field label="Visit Date" required>
                <input type="date" className="input" value={visitForm.visit_date} onChange={(e) => setVisitForm({ ...visitForm, visit_date: e.target.value })} />
              </Field>
              <Field label="MMSE Score (0-30)" required>
                <input type="number" className="input" value={visitForm.mmse} onChange={(e) => setVisitForm({ ...visitForm, mmse: e.target.value })} min={0} max={30} step={0.5} placeholder="e.g. 26" />
              </Field>
              <Field label="CDR (0 / 0.5 / 1 / 2 / 3)">
                <select className="input" value={visitForm.cdr} onChange={(e) => setVisitForm({ ...visitForm, cdr: e.target.value })}>
                  <option value="">Select CDR</option>
                  <option value="0">0 — Normal</option>
                  <option value="0.5">0.5 — Very mild</option>
                  <option value="1">1 — Mild</option>
                  <option value="2">2 — Moderate</option>
                  <option value="3">3 — Severe</option>
                </select>
              </Field>
              <Field label="ADAS-Cog Score (optional)">
                <input type="number" className="input" value={visitForm.adas_cog} onChange={(e) => setVisitForm({ ...visitForm, adas_cog: e.target.value })} min={0} max={70} placeholder="e.g. 12" />
              </Field>
            </div>
            <Field label="Clinical Notes">
              <textarea className="input mt-2" rows={2} value={visitForm.notes} onChange={(e) => setVisitForm({ ...visitForm, notes: e.target.value })} placeholder="Doctor's notes, symptoms, medications..." />
            </Field>
            <div className="flex justify-end mt-4">
              <button onClick={addVisit} className="btn-primary" disabled={saving}>
                <Plus className="w-4 h-4 mr-1 inline" /> Add Visit
              </button>
            </div>
          </FormSection>

          {/* Visit history table */}
          <div className="card">
            <h3 className="font-semibold text-gray-900 mb-4">Visit History ({visits.length} records)</h3>
            {visits.length === 0 ? (
              <p className="text-gray-400 text-sm text-center py-8">No visits recorded yet. Add your first visit above.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-200">
                      {['Date', 'MMSE', 'CDR', 'ADAS-Cog', 'Notes', ''].map((h, i) => (
                        <th key={i} className="text-left text-xs font-medium text-gray-500 pb-2 pr-4">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {[...visits].reverse().map((v) => (
                      <tr key={v.id} className="border-b border-gray-50 hover:bg-gray-50">
                        <td className="py-2 pr-4">{v.visit_date}</td>
                        <td className="py-2 pr-4 font-medium">{v.mmse ?? '—'}</td>
                        <td className="py-2 pr-4">{v.cdr ?? '—'}</td>
                        <td className="py-2 pr-4">{v.adas_cog ?? '—'}</td>
                        <td className="py-2 pr-4 text-gray-500 max-w-xs truncate">{v.notes || '—'}</td>
                        <td className="py-2 pr-4 text-right">
                          <button
                            onClick={() => handleDeleteVisit(v.id)}
                            title="Delete visit"
                            className="text-gray-400 hover:text-red-600 transition-colors"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {/* ── Tab: MRI ── */}
      {tab === 'mri' && (
        <>
          <FormSection title="Upload MRI Scan" icon={<Brain className="w-4 h-4" />}>
            <div className="border-2 border-dashed border-gray-300 rounded-lg p-6 text-center hover:border-primary-400 transition-colors">
              <Upload className="w-8 h-8 text-gray-400 mx-auto mb-2" />
              <p className="text-sm text-gray-600 mb-1">Upload your brain MRI scan (JPG, PNG, DICOM)</p>
              <p className="text-xs text-gray-400 mb-3">Max file size: 50MB</p>
              <input
                type="file"
                accept="image/*"
                id="mri-file"
                className="hidden"
                onChange={(e) => setMriFile(e.target.files[0])}
              />
              <label htmlFor="mri-file" className="btn-secondary cursor-pointer">
                Choose file
              </label>
              {mriFile && <p className="text-sm text-green-600 mt-2">{mriFile.name}</p>}
            </div>
            {mriFile && (
              <div className="flex justify-end mt-3">
                <button onClick={handleMriUpload} className="btn-primary" disabled={uploadingMri}>
                  {uploadingMri ? 'Uploading...' : 'Upload MRI'}
                </button>
              </div>
            )}
          </FormSection>

          {/* MRI volume metrics from radiology report */}
          {mriScans.length > 0 && (
            <FormSection title="Brain Volume Metrics (from radiology report)" icon={<FlaskConical className="w-4 h-4" />}>
              <p className="text-xs text-gray-500 mb-4">
                Enter values from your MRI radiology report. These are used by the prediction model.
              </p>
              <div className="mb-4">
                <label className="label">Select MRI scan</label>
                <select className="input" value={selectedScanId || ''} onChange={(e) => setSelectedScanId(parseInt(e.target.value))}>
                  {mriScans.map((s) => (
                    <option key={s.id} value={s.id}>
                      {new Date(s.uploaded_at).toLocaleDateString()} — {s.predicted_severity || 'Not classified yet'}
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                {[
                  { key: 'nwbv', label: 'nWBV (Normalized Whole Brain Volume)', placeholder: '0.72' },
                  { key: 'etiv', label: 'eTIV (Total Intracranial Volume, cc)', placeholder: '1500' },
                  { key: 'asf', label: 'ASF (Atlas Scaling Factor)', placeholder: '1.0' },
                ].map(({ key, label, placeholder }) => (
                  <Field key={key} label={label}>
                    <input
                      type="number"
                      className="input"
                      step="0.001"
                      placeholder={placeholder}
                      value={mriMetrics[key]}
                      onChange={(e) => setMriMetrics({ ...mriMetrics, [key]: e.target.value })}
                    />
                  </Field>
                ))}
              </div>
              <div className="flex justify-end mt-4">
                <button onClick={saveMriMetrics} className="btn-primary" disabled={saving}>
                  Save metrics
                </button>
              </div>
            </FormSection>
          )}

          {/* MRI scan list */}
          <div className="card">
            <h3 className="font-semibold text-gray-900 mb-4">Uploaded Scans ({mriScans.length})</h3>
            {mriScans.length === 0 ? (
              <p className="text-gray-400 text-sm text-center py-6">No MRI scans uploaded yet.</p>
            ) : (
              <div className="space-y-3">
                {mriScans.map((scan) => (
                  <div key={scan.id} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                    <div className="flex items-center gap-3">
                      {scan.image_url && (
                        <a href={scan.image_url} target="_blank" rel="noreferrer" title="View full scan">
                          <img
                            src={scan.image_url}
                            alt="Uploaded MRI scan"
                            className="w-14 h-14 rounded-lg object-cover border border-gray-200 hover:ring-2 hover:ring-primary-400 transition"
                          />
                        </a>
                      )}
                      <div>
                        <p className="text-sm font-medium text-gray-900">
                          {new Date(scan.uploaded_at).toLocaleDateString()}
                        </p>
                        <p className="text-xs text-gray-500">
                          {scan.predicted_severity
                            ? `CNN prediction: ${scan.predicted_severity} (${(scan.confidence * 100).toFixed(0)}% confidence)`
                            : 'Awaiting classification'}
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      {scan.grad_cam_path && (
                        <a
                          href={`/uploads/${scan.grad_cam_path.split('uploads/').pop()}`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-xs text-primary-600 hover:underline"
                        >
                          View Grad-CAM
                        </a>
                      )}
                      <button
                        onClick={() => handleDeleteMri(scan.id)}
                        title="Delete scan"
                        className="text-gray-400 hover:text-red-600 transition-colors"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  )
}
