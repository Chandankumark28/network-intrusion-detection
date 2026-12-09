# Stop the locally started NetGuard app and PostgreSQL.
param([int]$Port = 8095, [string]$PgHome = "$env:USERPROFILE\nids-postgres")
$c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($c) { Stop-Process -Id $c.OwningProcess -Force; Write-Host "App stopped." }
if (Test-Path "$PgHome\pgsql\bin\pg_ctl.exe") { & "$PgHome\pgsql\bin\pg_ctl.exe" -D "$PgHome\data" stop -m fast }
