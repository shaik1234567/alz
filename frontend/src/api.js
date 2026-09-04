/**
 * Axios API client — all backend calls go through here.
 * Token is automatically attached from localStorage.
 */
import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
})

// Attach JWT token on every request
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// Redirect to login on 401
api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401) {
      localStorage.removeItem('token')
      localStorage.removeItem('user')
      window.location.href = '/login'
    }
    return Promise.reject(err)
  }
)

// ------------------------------------------------------------------
// Auth
// ------------------------------------------------------------------
export const register = (data) => api.post('/auth/register', data)
export const login = (email, password) => {
  const form = new URLSearchParams()
  form.append('username', email)
  form.append('password', password)
  return api.post('/auth/login', form, {
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
  })
}
export const getMe = () => api.get('/auth/me')

// ------------------------------------------------------------------
// Patient
// ------------------------------------------------------------------
export const getPatientProfile = () => api.get('/patient/profile')
export const updatePatientProfile = (data) => api.put('/patient/profile', data)
export const uploadPatientAvatar = (file) => {
  const form = new FormData(); form.append('file', file)
  return api.post('/patient/avatar', form)
}

export const getVisits = () => api.get('/patient/visits')
export const createVisit = (data) => api.post('/patient/visits', data)
export const deleteVisit = (visitId) => api.delete(`/patient/visits/${visitId}`)

export const getLifestyle = () => api.get('/patient/lifestyle')
export const updateLifestyle = (data) => api.put('/patient/lifestyle', data)

export const uploadMRI = (file) => {
  const form = new FormData()
  form.append('file', file)
  return api.post('/patient/mri/upload', form)
}
export const getMRIScans = () => api.get('/patient/mri')
export const updateMRIMetrics = (scanId, data) => api.put(`/patient/mri/${scanId}/metrics`, data)
export const deleteMRI = (scanId) => api.delete(`/patient/mri/${scanId}`)

export const runPrediction = () => api.post('/patient/predict')
export const getPredictions = () => api.get('/patient/predictions')

// ------------------------------------------------------------------
// Matching
// ------------------------------------------------------------------
export const findCaretakers = (lat, lon) =>
  api.get('/match/caretakers', { params: { lat, lon } })
export const getCarePlan = () => api.get('/match/care-plan')
export const requestCaretaker = (caretakerId, notes) =>
  api.post('/match/request', { caretaker_id: caretakerId, notes })
export const getMyRequests = () => api.get('/match/my-requests')

// ------------------------------------------------------------------
// Caretaker
// ------------------------------------------------------------------
export const getCaretakerProfile = () => api.get('/caretaker/profile')
export const updateCaretakerProfile = (data) => api.put('/caretaker/profile', data)
export const uploadCaretakerAvatar = (file) => {
  const form = new FormData(); form.append('file', file)
  return api.post('/caretaker/avatar', form)
}
export const getMatchRequests = () => api.get('/caretaker/requests')
export const acceptMatch = (id) => api.put(`/caretaker/requests/${id}/accept`)
export const rejectMatch = (id) => api.put(`/caretaker/requests/${id}/reject`)
export const getAssignedPatients = () => api.get('/caretaker/patients')

export default api
