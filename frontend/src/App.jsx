import React from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AuthProvider, useAuth } from './context/AuthContext'

// Pages
import LoginPage from './pages/LoginPage'
import RegisterPage from './pages/RegisterPage'

// Patient pages
import PatientLayout from './layouts/PatientLayout'
import PatientDashboard from './pages/patient/Dashboard'
import MedicalRecords from './pages/patient/MedicalRecords'
import LifestyleForm from './pages/patient/LifestyleForm'
import PredictionResult from './pages/patient/PredictionResult'
import CaretakerMatch from './pages/patient/CaretakerMatch'

// Caretaker pages
import CaretakerLayout from './layouts/CaretakerLayout'
import CaretakerDashboard from './pages/caretaker/Dashboard'
import CaretakerProfilePage from './pages/caretaker/Profile'
import AssignedPatients from './pages/caretaker/AssignedPatients'
import MatchRequests from './pages/caretaker/MatchRequests'

function ProtectedRoute({ children, role }) {
  const { user, loading } = useAuth()
  if (loading) return <div className="min-h-screen flex items-center justify-center">Loading...</div>
  if (!user) return <Navigate to="/login" replace />
  if (role && user.role !== role) return <Navigate to="/" replace />
  return children
}

function RootRedirect() {
  const { user, loading } = useAuth()
  if (loading) return <div className="min-h-screen flex items-center justify-center">Loading...</div>
  if (!user) return <Navigate to="/login" replace />
  if (user.role === 'patient') return <Navigate to="/patient/dashboard" replace />
  if (user.role === 'caretaker') return <Navigate to="/caretaker/dashboard" replace />
  return <Navigate to="/login" replace />
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Toaster position="top-right" />
        <Routes>
          {/* Public */}
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />

          {/* Patient */}
          <Route
            path="/patient"
            element={
              <ProtectedRoute role="patient">
                <PatientLayout />
              </ProtectedRoute>
            }
          >
            <Route path="dashboard" element={<PatientDashboard />} />
            <Route path="medical-records" element={<MedicalRecords />} />
            <Route path="lifestyle" element={<LifestyleForm />} />
            <Route path="prediction" element={<PredictionResult />} />
            <Route path="caretakers" element={<CaretakerMatch />} />
            <Route index element={<Navigate to="dashboard" replace />} />
          </Route>

          {/* Caretaker */}
          <Route
            path="/caretaker"
            element={
              <ProtectedRoute role="caretaker">
                <CaretakerLayout />
              </ProtectedRoute>
            }
          >
            <Route path="dashboard" element={<CaretakerDashboard />} />
            <Route path="profile" element={<CaretakerProfilePage />} />
            <Route path="patients" element={<AssignedPatients />} />
            <Route path="requests" element={<MatchRequests />} />
            <Route index element={<Navigate to="dashboard" replace />} />
          </Route>

          {/* Root */}
          <Route path="/" element={<RootRedirect />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
