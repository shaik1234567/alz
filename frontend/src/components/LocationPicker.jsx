import React, { useState } from 'react'
import { MapContainer, TileLayer, Marker, useMap, useMapEvents } from 'react-leaflet'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import icon from 'leaflet/dist/images/marker-icon.png'
import icon2x from 'leaflet/dist/images/marker-icon-2x.png'
import shadow from 'leaflet/dist/images/marker-shadow.png'
import { MapPin, Search, Loader2 } from 'lucide-react'
import toast from 'react-hot-toast'

// Fix Leaflet's default marker icon paths under a bundler.
L.Icon.Default.mergeOptions({ iconUrl: icon, iconRetinaUrl: icon2x, shadowUrl: shadow })

const DEFAULT_CENTER = [17.4239, 78.4483] // Hyderabad

function Recenter({ position }) {
  const map = useMap()
  React.useEffect(() => {
    if (position) map.setView(position, 15)
  }, [position]) // eslint-disable-line
  return null
}

function ClickCatcher({ onPick }) {
  useMapEvents({ click(e) { onPick(e.latlng.lat, e.latlng.lng) } })
  return null
}

/**
 * Address text + interactive map. The parent owns { address, latitude, longitude }
 * and receives updates via onChange({ address, latitude, longitude }).
 */
export default function LocationPicker({ value, onChange, height = 260 }) {
  const { address = '', latitude, longitude } = value || {}
  const [searching, setSearching] = useState(false)
  const position = (latitude != null && longitude != null) ? [latitude, longitude] : null

  const setPin = (lat, lon) => onChange({ ...value, latitude: lat, longitude: lon })

  const geocode = async () => {
    if (!address.trim()) { toast.error('Type an address first'); return }
    setSearching(true)
    try {
      const url = `https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(address)}`
      const res = await fetch(url, { headers: { 'Accept-Language': 'en' } })
      const data = await res.json()
      if (data.length) {
        setPin(parseFloat(data[0].lat), parseFloat(data[0].lon))
        toast.success('Location found — drag the pin to fine-tune')
      } else {
        toast.error('Address not found. Click on the map to drop a pin.')
      }
    } catch {
      toast.error('Search failed. Click on the map to drop a pin instead.')
    } finally {
      setSearching(false)
    }
  }

  const useMyLocation = () => {
    if (!navigator.geolocation) return toast.error('Geolocation not supported')
    navigator.geolocation.getCurrentPosition(
      (p) => { setPin(p.coords.latitude, p.coords.longitude); toast.success('Located you') },
      () => toast.error('Could not get your location')
    )
  }

  return (
    <div className="space-y-2">
      <label className="label">Address</label>
      <div className="flex gap-2">
        <input
          className="input"
          placeholder="House / flat, street, area, city"
          value={address}
          onChange={(e) => onChange({ ...value, address: e.target.value })}
          onKeyDown={(e) => e.key === 'Enter' && (e.preventDefault(), geocode())}
        />
        <button type="button" onClick={geocode} className="btn-secondary whitespace-nowrap flex items-center gap-1" disabled={searching}>
          {searching ? <Loader2 className="w-4 h-4 animate-spin" /> : <Search className="w-4 h-4" />} Find
        </button>
      </div>
      <div className="flex items-center justify-between">
        <p className="text-xs text-slate-500 flex items-center gap-1">
          <MapPin className="w-3 h-3" />
          {position ? `Pinned at ${position[0].toFixed(5)}, ${position[1].toFixed(5)}` : 'Click on the map to drop a pin'}
        </p>
        <button type="button" onClick={useMyLocation} className="text-xs text-primary-700 hover:underline">
          Use my current location
        </button>
      </div>
      <div className="rounded-lg overflow-hidden border border-slate-200" style={{ height }}>
        <MapContainer center={position || DEFAULT_CENTER} zoom={position ? 15 : 11} style={{ height: '100%', width: '100%' }}>
          <TileLayer
            attribution='&copy; OpenStreetMap'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          <ClickCatcher onPick={setPin} />
          <Recenter position={position} />
          {position && (
            <Marker
              position={position}
              draggable
              eventHandlers={{ dragend: (e) => { const ll = e.target.getLatLng(); setPin(ll.lat, ll.lng) } }}
            />
          )}
        </MapContainer>
      </div>
    </div>
  )
}
