@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto failed
)
if not exist ".venv\packages.ready" (
  .venv\Scripts\python.exe -m pip install -r "requirements.txt"
  if errorlevel 1 goto failed
  echo ok> ".venv\packages.ready"
)
.venv\Scripts\python.exe doloop_live.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Please check the setup notes in README.md.
pause
exit /b 1
if errorlevel 1 pause
