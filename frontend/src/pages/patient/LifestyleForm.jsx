import React, { useEffect, useState } from 'react'
import { Heart, Save } from 'lucide-react'
import toast from 'react-hot-toast'
import { getLifestyle, updateLifestyle } from '../../api'

function Section({ title, children }) {
  return (
    <div className="card">
      <h2 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
        <Heart className="w-4 h-4 text-rose-500" /> {title}
      </h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">{children}</div>
    </div>
  )
}

function Field({ label, hint, children }) {
  return (
    <div>
      <label className="label">{label}</label>
      {hint && <p className="text-xs text-gray-400 mb-1">{hint}</p>}
      {children}
    </div>
  )
}

function SliderField({ label, hint, value, min, max, step = 1, onChange, displayValue }) {
  return (
    <div>
      <label className="label">{label}</label>
      {hint && <p className="text-xs text-gray-400 mb-1">{hint}</p>}
      <div className="flex items-center gap-3">
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          className="flex-1 accent-primary-600"
        />
        <span className="text-sm font-semibold text-primary-600 w-10 text-right">
          {displayValue ?? value}
        </span>
      </div>
    </div>
  )
}

const DEFAULTS = {
  physical_activity_days_per_week: 3,
  diet_quality_score: 5,
  alcohol_use: 'never',
  smoking_status: 'never',
  sleep_hours: 7,
  sleep_quality: 3,
  social_activity: 'moderate',
  cognitive_engagement: true,
  urban_pollution_level: 3,
}

export default function LifestyleForm() {
  const [form, setForm] = useState(DEFAULTS)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [lastUpdated, setLastUpdated] = useState(null)

  useEffect(() => {
    getLifestyle()
      .then((res) => {
        setForm({ ...DEFAULTS, ...res.data })
        setLastUpdated(res.data.updated_at)
      })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  const set = (key, val) => setForm((f) => ({ ...f, [key]: val }))

  const handleSave = async () => {
    setSaving(true)
    try {
      const res = await updateLifestyle(form)
      setLastUpdated(res.data.updated_at)
      toast.success('Lifestyle data saved')
    } catch {
      toast.error('Failed to save lifestyle data')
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
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Lifestyle & Environment</h1>
          <p className="text-gray-500 text-sm mt-1">
            These factors directly influence your prediction accuracy
            {lastUpdated && ` · Last updated ${new Date(lastUpdated).toLocaleDateString()}`}
          </p>
        </div>
        <button onClick={handleSave} className="btn-primary flex items-center gap-2" disabled={saving}>
          <Save className="w-4 h-4" />
          {saving ? 'Saving...' : 'Save'}
        </button>
      </div>

      {/* Physical Activity */}
      <Section title="Physical Activity">
        <SliderField
          label="Active days per week"
          hint="How many days a week do you exercise (walk, gym, yoga, etc.)?"
          value={form.physical_activity_days_per_week}
          min={0}
          max={7}
          onChange={(v) => set('physical_activity_days_per_week', v)}
          displayValue={`${form.physical_activity_days_per_week} days`}
        />
      </Section>

      {/* Diet */}
      <Section title="Diet & Nutrition">
        <SliderField
          label="Diet quality score"
          hint="How would you rate your overall diet quality? (1 = very poor, 10 = excellent)"
          value={form.diet_quality_score}
          min={1}
          max={10}
          step={0.5}
          onChange={(v) => set('diet_quality_score', v)}
          displayValue={`${form.diet_quality_score}/10`}
        />
        <Field label="Alcohol consumption">
          <select className="input" value={form.alcohol_use} onChange={(e) => set('alcohol_use', e.target.value)}>
            <option value="never">Never</option>
            <option value="occasional">Occasional (social drinking)</option>
            <option value="regular">Regular (daily/weekly)</option>
          </select>
        </Field>
        <Field label="Smoking status">
          <select className="input" value={form.smoking_status} onChange={(e) => set('smoking_status', e.target.value)}>
            <option value="never">Never smoked</option>
            <option value="former">Former smoker</option>
            <option value="current">Current smoker</option>
          </select>
        </Field>
      </Section>

      {/* Sleep */}
      <Section title="Sleep">
        <SliderField
          label="Average sleep hours per night"
          value={form.sleep_hours}
          min={3}
          max={12}
          step={0.5}
          onChange={(v) => set('sleep_hours', v)}
          displayValue={`${form.sleep_hours}h`}
        />
        <SliderField
          label="Sleep quality"
          hint="1 = very poor, 5 = excellent"
          value={form.sleep_quality}
          min={1}
          max={5}
          onChange={(v) => set('sleep_quality', v)}
          displayValue={['', 'Poor', 'Fair', 'Average', 'Good', 'Excellent'][form.sleep_quality]}
        />
      </Section>

      {/* Social & Cognitive */}
      <Section title="Social & Cognitive Engagement">
        <Field label="Social activity level">
          <select className="input" value={form.social_activity} onChange={(e) => set('social_activity', e.target.value)}>
            <option value="isolated">Isolated (rarely sees others)</option>
            <option value="moderate">Moderate (regular family/friend contact)</option>
            <option value="active">Active (frequent social activities)</option>
          </select>
        </Field>
        <Field
          label="Cognitive engagement"
          hint="Do you regularly read, do puzzles, play games, or have hobbies?"
        >
          <div className="flex gap-3 mt-1">
            {[true, false].map((v) => (
              <button
                key={String(v)}
                type="button"
                onClick={() => set('cognitive_engagement', v)}
                className={`flex-1 py-2 rounded-lg text-sm font-medium border-2 transition-colors ${
                  form.cognitive_engagement === v
                    ? 'border-primary-600 bg-primary-50 text-primary-700'
                    : 'border-gray-200 text-gray-600 hover:border-gray-300'
                }`}
              >
                {v ? '✅ Yes' : '❌ No'}
              </button>
            ))}
          </div>
        </Field>
      </Section>

      {/* Environment */}
      <Section title="Environment">
        <SliderField
          label="Urban pollution / noise level"
          hint="1 = rural/quiet, 5 = busy city centre with high pollution"
          value={form.urban_pollution_level}
          min={1}
          max={5}
          onChange={(v) => set('urban_pollution_level', v)}
          displayValue={['', 'Rural', 'Suburban', 'Town', 'Urban', 'Dense city'][form.urban_pollution_level]}
        />
      </Section>

      {/* Save */}
      <div className="flex justify-end pb-4">
        <button onClick={handleSave} className="btn-primary flex items-center gap-2" disabled={saving}>
          <Save className="w-4 h-4" />
          {saving ? 'Saving...' : 'Save lifestyle data'}
        </button>
      </div>
    </div>
  )
}
