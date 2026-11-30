# Optional: core/bulk Li diffusion at 450 K with SevenNet-0 (runs_crosscheck\).
# Resumable; MD continues from its last checkpoint after an interruption.
. "$PSScriptRoot\common.ps1"
$start = Get-Date
& "$PSScriptRoot\setup_7net.ps1"
if ($LASTEXITCODE -ne 0) { exit 1 }
$P7 = Join-Path $Root ".venv-7net\Scripts\python.exe"
$maxAttempts = 3
for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
    & $P7 -u scripts\run_all.py --config config_crosscheck.yaml
    $code = $LASTEXITCODE
    if ($code -eq 0) { break }
    if ($attempt -lt $maxAttempts) {
        Write-Host "Attempt $attempt ended with exit code $code; retrying in 60 s." -ForegroundColor Yellow
        Start-Sleep -Seconds 60
    }
}
$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
if ($code -eq 0) {
    Write-Host "Finished in $h h. Results: runs_crosscheck\results\summary.txt" -ForegroundColor Green
} else {
    Write-Host "Stopped with an error after $h h. See runs_crosscheck\pipeline.log" -ForegroundColor Red
}
