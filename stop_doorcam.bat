@echo off
setlocal
cd /d "%~dp0"

echo Stopping EYEONCAM...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\stop_all.ps1"
endlocal
