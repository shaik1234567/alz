# AlzCare — local dev launcher
# Starts the FastAPI backend (port 8010) and the Vite frontend (port 3000).
# Usage:  right-click > Run with PowerShell   OR   ./start.ps1

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

# --- Backend (FastAPI on 8010) ---
# Run with 'alz' as the import root (PYTHONPATH + cwd) so the package is
# 'backend.*' — this matches how the ML model pickles were saved, otherwise
# unpickling the trained models fails with "No module named 'backend'".
$py = Join-Path $root "backend\.venv\Scripts\python.exe"
Write-Host "Starting backend on http://localhost:8010 ..." -ForegroundColor Cyan
$env:PYTHONPATH = $root
$env:KMP_DUPLICATE_LIB_OK = "TRUE"   # allow torch + xgboost OpenMP to coexist
Start-Process -FilePath $py `
    -ArgumentList "-m","uvicorn","backend.main:app","--port","8010" `
    -WorkingDirectory $root

# --- Frontend (Vite on 3000) ---
$env:PATH = "C:\Program Files\nodejs;" + $env:PATH
Write-Host "Starting frontend on http://localhost:3000 ..." -ForegroundColor Cyan
Start-Process -FilePath "C:\Program Files\nodejs\npm.cmd" `
    -ArgumentList "run","dev" `
    -WorkingDirectory (Join-Path $root "frontend")

Start-Sleep -Seconds 4
Write-Host ""
Write-Host "AlzCare is starting up:" -ForegroundColor Green
Write-Host "  Frontend:  http://localhost:3000"
Write-Host "  Backend:   http://localhost:8010  (docs at /docs)"
Write-Host ""
Write-Host "Both run in separate windows. Close those windows to stop." -ForegroundColor Yellow
