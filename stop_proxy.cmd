@echo off
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 18765 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force; Write-Host ('Stopped PID ' + $_.OwningProcess) }"
