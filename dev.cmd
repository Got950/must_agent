@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [must_agent] Creating venv...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if errorlevel 1 (
    echo [must_agent] ERROR: Could not create .venv — install Python 3.11+ and try again.
    pause
    exit /b 1
  )
  call .\.venv\Scripts\python.exe -m pip install -q -r backend\requirements.txt
)
echo [must_agent] Server: http://127.0.0.1:8000/  (Ctrl+C to stop^)
echo [must_agent] Python: .venv\Scripts\python.exe
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
exit /b %errorlevel%
