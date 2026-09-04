import React, { useEffect, useState } from 'react'
import { Save, Plus, X } from 'lucide-react'
import toast from 'react-hot-toast'
import { getCaretakerProfile, updateCaretakerProfile, uploadCaretakerAvatar } from '../../api'
import AvatarUpload from '../../components/AvatarUpload'
import LocationPicker from '../../components/LocationPicker'

const COMMON_SERVICES = [
  'Medication administration', 'Personal hygiene',
  'Meal preparation', 'Housekeeping', 'Transportation',
  'Memory activities', 'Night care', 'Physical therapy assistance',
  'Doctor appointment accompaniment', 'Emotional support',
]

function Field({ label, hint, children }) {
  return (
    <div>
      <label className="label">{label}</label>
      {hint && <p className="text-xs text-gray-400 mb-1">{hint}</p>}
      {children}
    </div>
  )
}

function TagInput({ label, values = [], onChange, suggestions = [] }) {
  const [input, setInput] = useState('')

  const add = (val) => {
    const trimmed = val.trim()
    if (trimmed && !values.includes(trimmed)) {
      onChange([...values, trimmed])
    }
    setInput('')
  }

  const remove = (idx) => onChange(values.filter((_, i) => i !== idx))

  return (
    <div>
      <label className="label">{label}</label>
      <div className="flex flex-wrap gap-1.5 mb-2">
        {values.map((v, i) => (
          <span key={i} className="inline-flex items-center gap-1 px-2.5 py-1 bg-primary-100 text-primary-800 rounded-full text-xs font-medium">
            {v}
            <button type="button" onClick={() => remove(i)} className="hover:text-red-600">
              <X className="w-3 h-3" />
            </button>
          </span>
        ))}
      </div>
      <div className="flex gap-2">
        <input
          className="input flex-1"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); add(input) } }}
          placeholder="Type and press Enter..."
        />
        <button type="button" onClick={() => add(input)} className="btn-secondary px-3">
          <Plus className="w-4 h-4" />
        </button>
      </div>
      {suggestions.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mt-2">
          {suggestions.filter((s) => !values.includes(s)).map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => onChange([...values, s])}
              className="px-2 py-0.5 bg-gray-100 text-gray-600 rounded-full text-xs hover:bg-primary-50 hover:text-primary-700 transition-colors"
            >
              + {s}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

export default function CaretakerProfilePage() {
  const [form, setForm] = useState({
    bio: '', years_experience: 0, hourly_rate: '', daily_rate: '',
    available: true, city: '', address: '', latitude: '', longitude: '',
    max_travel_km: 20, services_offered: [], services_refused: [],
    specializes_in_dementia: false, certifications: [], avatar_url: null,
  })
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    getCaretakerProfile()
      .then((res) => setForm({ ...form, ...res.data }))
      .finally(() => setLoading(false))
  }, [])

  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }))

  const handleSave = async () => {
    if (!form.avatar_url) { toast.error('Please upload a profile picture first'); return }
    setSaving(true)
    try {
      const payload = {
        ...form,
        hourly_rate: form.hourly_rate ? parseFloat(form.hourly_rate) : null,
        daily_rate: form.daily_rate ? parseFloat(form.daily_rate) : null,
        latitude: form.latitude ? parseFloat(form.latitude) : null,
        longitude: form.longitude ? parseFloat(form.longitude) : null,
      }
      await updateCaretakerProfile(payload)
      toast.success('Profile saved')
    } catch {
      toast.error('Failed to save profile')
    } finally {
      setSaving(false)
    }
  }

  if (loading) return (
    <div className="flex items-center justify-center h-64">
      <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-primary-600" />
    </div>
  )

  return (
    <div className="p-6 max-w-3xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">My Profile</h1>
          <p className="text-gray-500 text-sm mt-1">This is what patients see when browsing caretakers</p>
        </div>
        <button onClick={handleSave} className="btn-primary flex items-center gap-2" disabled={saving}>
          <Save className="w-4 h-4" />
          {saving ? 'Saving...' : 'Save'}
        </button>
      </div>

      {/* Availability toggle */}
      <div className="card flex items-center justify-between">
        <div>
          <p className="text-sm font-medium text-gray-900">Available for new patients</p>
          <p className="text-xs text-gray-400">Toggle off to stop receiving requests</p>
        </div>
        <button
          onClick={() => set('available', !form.available)}
          className={`w-12 h-6 rounded-full transition-colors relative ${form.available ? 'bg-green-500' : 'bg-gray-300'}`}
        >
          <div className={`absolute top-1 w-4 h-4 bg-white rounded-full shadow transition-transform ${form.available ? 'translate-x-7' : 'translate-x-1'}`} />
        </button>
      </div>

      {/* Profile picture */}
      <div className="card">
        <AvatarUpload
          value={form.avatar_url}
          required
          uploadFn={uploadCaretakerAvatar}
          onUploaded={(url) => set('avatar_url', url)}
        />
      </div>

      {/* Basic info */}
      <div className="card space-y-4">
        <h2 className="font-semibold text-gray-900">Basic Information</h2>
        <Field label="Bio / Introduction" hint="Tell patients about yourself, your approach, and experience">
          <textarea className="input" rows={3} value={form.bio} onChange={(e) => set('bio', e.target.value)} placeholder="I am a certified caretaker with 5 years of experience..." />
        </Field>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Field label="Years of experience">
            <input type="number" className="input" value={form.years_experience} onChange={(e) => set('years_experience', parseInt(e.target.value))} min={0} max={50} />
          </Field>
          <div className="flex items-center gap-3 pt-6">
            <input type="checkbox" id="dementia" checked={form.specializes_in_dementia} onChange={(e) => set('specializes_in_dementia', e.target.checked)} className="w-4 h-4 accent-primary-600" />
            <label htmlFor="dementia" className="text-sm text-gray-700">I specialize in dementia care</label>
          </div>
        </div>
      </div>

      {/* Pricing */}
      <div className="card space-y-4">
        <h2 className="font-semibold text-gray-900">Pricing</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Field label="Hourly rate (₹)">
            <input type="number" className="input" value={form.hourly_rate} onChange={(e) => set('hourly_rate', e.target.value)} placeholder="e.g. 200" min={0} />
          </Field>
          <Field label="Daily rate (₹)">
            <input type="number" className="input" value={form.daily_rate} onChange={(e) => set('daily_rate', e.target.value)} placeholder="e.g. 1500" min={0} />
          </Field>
        </div>
      </div>

      {/* Location */}
      <div className="card space-y-4">
        <h2 className="font-semibold text-gray-900">Location & Coverage</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Field label="City">
            <input className="input" value={form.city} onChange={(e) => set('city', e.target.value)} placeholder="Hyderabad" />
          </Field>
          <Field label="Max travel distance (km)">
            <input type="number" className="input" value={form.max_travel_km} onChange={(e) => set('max_travel_km', parseInt(e.target.value))} min={1} max={200} />
          </Field>
        </div>
        <LocationPicker
          value={{ address: form.address, latitude: form.latitude || null, longitude: form.longitude || null }}
          onChange={(loc) => setForm((f) => ({ ...f, ...loc }))}
        />
      </div>

      {/* Services */}
      <div className="card space-y-5">
        <h2 className="font-semibold text-gray-900">Services</h2>
        <TagInput
          label="Services I offer"
          values={form.services_offered}
          onChange={(v) => set('services_offered', v)}
          suggestions={COMMON_SERVICES}
        />
        <TagInput
          label="Services I do NOT provide"
          values={form.services_refused}
          onChange={(v) => set('services_refused', v)}
          suggestions={COMMON_SERVICES}
        />
        <TagInput
          label="Certifications"
          values={form.certifications}
          onChange={(v) => set('certifications', v)}
        />
      </div>

      <div className="flex justify-end pb-4">
        <button onClick={handleSave} className="btn-primary flex items-center gap-2" disabled={saving}>
          <Save className="w-4 h-4" />
          {saving ? 'Saving...' : 'Save profile'}
        </button>
      </div>
    </div>
  )
}
