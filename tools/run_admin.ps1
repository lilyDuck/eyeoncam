# ============================================
#  EYEONCAM - Run the Streamlit admin panel
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Usage:  .\tools\run_admin.ps1
#  Open:   http://localhost:8501
#
#  Binds to 127.0.0.1 only. To expose it remotely, point a
#  Cloudflare Tunnel at http://localhost:8501 (see CLOUDFLARE.md).
# ============================================

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$python = Join-Path $Root ".venv\Scripts\streamlit.exe"
if (-not (Test-Path $python)) {
    Write-Error "Streamlit is not installed. Run: .\.venv\Scripts\python.exe -m pip install streamlit"
    exit 1
}

& $python run "tools\admin_dashboard.py" `
    --server.address 127.0.0.1 `
    --server.port 8501 `
    --server.headless true `
    --browser.gatherUsageStats false

    # If the page loads but the UI never finishes connecting through Cloudflare,
    # add these and restart (only safe because Cloudflare Access protects it):
    # --server.enableCORS false
    # --server.enableXsrfProtection false
