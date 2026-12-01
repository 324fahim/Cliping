@echo off
REM Starts the ClipForge backend (port 8000) and frontend (port 3000) in two windows.
cd /d "%~dp0"
start "ClipForge API" cmd /k "cd backend && venv\Scripts\python -m uvicorn app.main:app --reload --port 8000"
start "ClipForge UI" cmd /k "cd frontend && npm run dev"
timeout /t 6 >nul
start http://localhost:3000
