import React, { useRef, useState } from 'react'
import { Camera, Loader2, User } from 'lucide-react'
import toast from 'react-hot-toast'

/**
 * Circular profile-picture uploader.
 * Props: value (url), uploadFn (file -> axios promise resolving {data:{avatar_url}}),
 *        onUploaded(url), required (bool).
 */
export default function AvatarUpload({ value, uploadFn, onUploaded, required }) {
  const inputRef = useRef(null)
  const [busy, setBusy] = useState(false)
  const [preview, setPreview] = useState(null)

  const pick = () => inputRef.current?.click()

  const onFile = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    if (!file.type.startsWith('image/')) return toast.error('Please choose an image')
    setPreview(URL.createObjectURL(file))
    setBusy(true)
    try {
      const res = await uploadFn(file)
      onUploaded(res.data.avatar_url)
      toast.success('Profile picture updated')
    } catch {
      toast.error('Upload failed')
      setPreview(null)
    } finally {
      setBusy(false)
    }
  }

  const src = preview || value

  return (
    <div className="flex items-center gap-4">
      <div className="relative">
        <button
          type="button"
          onClick={pick}
          className="w-20 h-20 rounded-full overflow-hidden border-2 border-slate-200 bg-slate-50 flex items-center justify-center hover:border-primary-400 transition-colors"
        >
          {src ? (
            <img src={src} alt="Profile" className="w-full h-full object-cover" />
          ) : (
            <User className="w-8 h-8 text-slate-300" />
          )}
        </button>
        <span className="absolute -bottom-1 -right-1 w-7 h-7 rounded-full bg-primary-600 text-white flex items-center justify-center border-2 border-white">
          {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Camera className="w-3.5 h-3.5" />}
        </span>
        <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={onFile} />
      </div>
      <div>
        <p className="text-sm font-medium text-slate-800">
          Profile picture {required && <span className="text-rose-500">*</span>}
        </p>
        <button type="button" onClick={pick} className="text-xs text-primary-700 hover:underline">
          {src ? 'Change photo' : 'Upload a photo'}
        </button>
        {required && !src && (
          <p className="text-xs text-rose-500 mt-0.5">A profile picture is required.</p>
        )}
      </div>
    </div>
  )
}
