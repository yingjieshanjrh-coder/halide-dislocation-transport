# Runs the whole workflow (skips finished steps, resumes MD after an interruption).
# Usage:  powershell -ExecutionPolicy Bypass -File windows\run.ps1
# Leave the window open; the computer will not go to sleep while it runs.
# Plug in the charger and close other GPU programs (games, Steam, browsers with video).
. "$PSScriptRoot\common.ps1"
$start = Get-Date
& $Py -u scripts\run_all.py --config config.yaml
$code = $LASTEXITCODE
$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
if ($code -eq 0) {
    Write-Host "Finished in $h h. Results: runs\results, figures: runs\figures" -ForegroundColor Green
} else {
    Write-Host "Stopped with an error after $h h. See runs\pipeline.log and runs\logs\" -ForegroundColor Red
}
