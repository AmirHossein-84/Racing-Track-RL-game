@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
if errorlevel 1 (
  echo Setup or execution failed. See README.md and the error above.
  if "%CI%"=="" pause
  exit /b 1
)
exit /b 0
