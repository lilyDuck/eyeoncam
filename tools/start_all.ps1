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
    [switch]$NoBrowser,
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
    $cloudflared = $null
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) {
        $cloudflared = $cmd.Source
    } else {
        $localCloudflared = Join-Path $Root "tools\bin\cloudflared.exe"
        if (Test-Path $localCloudflared) {
            $cloudflared = $localCloudflared
        }
    }

    if ($cloudflared) {
        Write-Host "Cloudflare tunnel ($TunnelName)"
        Start-Hidden -File $cloudflared -Arguments @(
            "tunnel", "run", $TunnelName
        ) -LogName "tunnel" | Out-Null
    } else {
        Write-Warning "cloudflared not found (PATH and tools\bin). See CLOUDFLARE.md."
    }
}

function Wait-Http {
    param([string]$Url, [int]$TimeoutSec = 60)

    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            return Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 5
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    return $null
}

Write-Host ""
Write-Host "Health check:" -ForegroundColor Cyan
$status = Wait-Http -Url "http://localhost:5000/api/status" -TimeoutSec 60
if ($status) {
    Write-Host "  camera : $($status.Content)"
} else {
    Write-Warning "  camera : not responding yet (see logs below)"
}

$admin = Wait-Http -Url "http://127.0.0.1:8501" -TimeoutSec 60
if ($admin) {
    Write-Host "  admin  : HTTP $($admin.StatusCode)"
} else {
    Write-Warning "  admin  : not responding yet (see logs below)"
}

Write-Host ""
Write-Host "Logs: $logDir" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Write-Host "Opening http://localhost:5000 ..." -ForegroundColor Cyan
    Start-Process "http://localhost:5000"
}
