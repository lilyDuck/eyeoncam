# ============================================
#  EYEONCAM - Start everything
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Starts:
#    1. Flask camera app   -> http://localhost:5000
#    2. Streamlit admin    -> http://127.0.0.1:8501
#    3. cloudflared tunnel -> https://cam./admin.<your-domain>
#
#  Usage:  .\tools\start_all.ps1
#          .\tools\start_all.ps1 -NoTunnel
#
#  Both Python services are already registered by their own launcher
#  logic; this script just starts them hidden with UTF-8 enabled.
# ============================================

param(
    [switch]$NoTunnel,
    [string]$TunnelName = "eyeoncam"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$python = Join-Path $Root ".venv\Scripts\python.exe"
$streamlit = Join-Path $Root ".venv\Scripts\streamlit.exe"
$logDir = Join-Path $env:TEMP "eyeoncam"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Start-Hidden {
    param([string]$File, [string[]]$Arguments, [string]$LogName)

    $stdout = Join-Path $logDir "$LogName.out.log"
    $stderr = Join-Path $logDir "$LogName.err.log"

    $process = Start-Process -FilePath $File `
        -ArgumentList $Arguments `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -PassThru

    Write-Host ("  [{0}] PID {1}  ->  {2}" -f $LogName, $process.Id, $stdout)
    return $process
}

Write-Host "EYEONCAM starting..." -ForegroundColor Cyan

if (-not (Test-Path $python)) {
    Write-Error "Python venv not found at $python"
    exit 1
}

Write-Host "Camera app (http://localhost:5000)"
Start-Hidden -File $python -Arguments @("app.py") -LogName "app" | Out-Null

if (Test-Path $streamlit) {
    Write-Host "Admin panel (http://127.0.0.1:8501)"
    Start-Hidden -File $streamlit -Arguments @(
        "run", "tools\admin_dashboard.py",
        "--server.address", "127.0.0.1",
        "--server.port", "8501",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false"
    ) -LogName "admin" | Out-Null
} else {
    Write-Warning "Streamlit not installed; skipping the admin panel."
}

if (-not $NoTunnel) {
    if (Get-Command cloudflared -ErrorAction SilentlyContinue) {
        Write-Host "Cloudflare tunnel ($TunnelName)"
        Start-Hidden -File "cloudflared" -Arguments @(
            "tunnel", "run", $TunnelName
        ) -LogName "tunnel" | Out-Null
    } else {
        Write-Warning "cloudflared not installed; skipping the tunnel. See CLOUDFLARE.md."
    }
}

Start-Sleep -Seconds 8

Write-Host ""
Write-Host "Health check:" -ForegroundColor Cyan
try {
    $status = (Invoke-WebRequest http://localhost:5000/api/status -UseBasicParsing -TimeoutSec 10).Content
    Write-Host "  camera : $status"
} catch {
    Write-Warning "  camera : $($_.Exception.Message)"
}
try {
    $code = (Invoke-WebRequest http://127.0.0.1:8501 -UseBasicParsing -TimeoutSec 15).StatusCode
    Write-Host "  admin  : HTTP $code"
} catch {
    Write-Warning "  admin  : $($_.Exception.Message)"
}

Write-Host ""
Write-Host "Logs: $logDir" -ForegroundColor Cyan
