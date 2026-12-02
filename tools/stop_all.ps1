# ============================================
#  EYEONCAM - Stop local services
# ============================================

$pids = Get-NetTCPConnection -LocalPort 5000, 8501 -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique

if ($pids) {
    $pids | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
    Write-Host "Stopped EYEONCAM (PIDs: $($pids -join ', '))." -ForegroundColor Green
} else {
    Write-Host "Nothing is listening on ports 5000/8501." -ForegroundColor Yellow
}
