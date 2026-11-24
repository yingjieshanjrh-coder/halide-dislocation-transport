# Measures MD speed and tells what limits it. Takes 2-5 minutes.
# Usage (from any folder):  powershell -ExecutionPolicy Bypass -File windows\diagnose.ps1
. "$PSScriptRoot\common.ps1"
& $Py -u scripts\diagnose_speed.py
Write-Host ""
Write-Host "Result saved in runs\diagnose_speed.txt" -ForegroundColor Green
