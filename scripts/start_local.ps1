# Start NetGuard locally on Windows (without Docker):  powershell -ExecutionPolicy Bypass -File scripts\start_local.ps1
# Starts PostgreSQL (if a local portable install is configured) and the FastAPI app, then opens the browser.
param(
    [int]$Port = 8095,
    [string]$Python = "$env:USERPROFILE\nids-venv\Scripts\python.exe",
    [string]$PgHome = "$env:USERPROFILE\nids-postgres"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path $Python)) { $Python = "python" }

# 1. PostgreSQL
$pgUp = Get-NetTCPConnection -LocalPort 5432 -State Listen -ErrorAction SilentlyContinue
if (-not $pgUp) {
    if (Test-Path "$PgHome\pgsql\bin\pg_ctl.exe") {
        Write-Host "Starting PostgreSQL..."
        Start-Process -FilePath "$PgHome\pgsql\bin\pg_ctl.exe" -ArgumentList '-D', "$PgHome\data", '-l', "$PgHome\postgres.log", 'start' -WindowStyle Hidden
        Start-Sleep -Seconds 4
    } else {
        Write-Warning "PostgreSQL is not running on port 5432. Start it (or use 'docker compose up') and check DATABASE_URL in .env."
    }
} else { Write-Host "PostgreSQL already running." }

# 2. App
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Port $Port is already in use - the app may already be running."
} else {
    Write-Host "Starting NetGuard on http://localhost:$Port (logs in logs\app.log)..."
    New-Item -ItemType Directory -Force logs | Out-Null
    Start-Process -FilePath $Python -ArgumentList '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', $Port `
        -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput logs\app.out.log -RedirectStandardError logs\app.log
}
for ($i = 0; $i -lt 60; $i++) {
    try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2; break } catch { Start-Sleep -Seconds 2 }
}
if ($h) {
    Write-Host "Ready: models $($h.models_loaded -join ', ') | $($h.database)" -ForegroundColor Green
    Start-Process "http://localhost:$Port"
} else { Write-Warning "App did not become healthy - see logs\app.log" }
