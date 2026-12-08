@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 goto fail
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m racing.app
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup or execution failed. See README.md.
pause
exit /b 1
