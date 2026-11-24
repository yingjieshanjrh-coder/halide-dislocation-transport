# Shared settings for the Windows helper scripts. ASCII only (Windows PowerShell 5.1).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "Python environment not found at $Py" -ForegroundColor Red
    Write-Host "Create it first (see README, Installation)." -ForegroundColor Red
    exit 1
}
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONIOENCODING = "utf-8"

# keep the computer awake while this script runs (no admin rights needed,
# reverts automatically when the window is closed)
Add-Type -Namespace Hdt -Name Power -MemberDefinition @"
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
"@
[void][Hdt.Power]::SetThreadExecutionState([uint32]2147483649)
