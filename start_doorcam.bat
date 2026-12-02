@echo off
setlocal
cd /d "%~dp0"

echo Starting EYEONCAM (camera dashboard + admin panel)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\start_all.ps1" -NoTunnel

if errorlevel 1 (
    echo.
    echo Startup failed. Check the logs in %TEMP%\eyeoncam
    pause
)
endlocal
