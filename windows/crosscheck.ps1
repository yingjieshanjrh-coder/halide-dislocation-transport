# Cross-check of the Peierls barriers with a second potential (SevenNet-0).
# Resumable: finished steps are skipped.
. "$PSScriptRoot\common.ps1"
$start = Get-Date
& "$PSScriptRoot\setup_7net.ps1"
if ($LASTEXITCODE -ne 0) { exit 1 }
$P7 = Join-Path $Root ".venv-7net\Scripts\python.exe"
& $P7 -u scripts\check_calculator.py --config config_crosscheck.yaml
if ($LASTEXITCODE -ne 0) {
    Write-Host "SevenNet does not run on this computer; see the messages above." -ForegroundColor Red
    exit 1
}
& $P7 -u scripts\run_peierls.py --override config_7net.yaml
$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
Write-Host "Finished after $h h. Comparison: runs\peierls_comparison_7net.txt (log: runs_peierls.log)" -ForegroundColor Green
