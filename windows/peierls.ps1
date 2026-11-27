# Peierls barriers of the basal screw dislocation in Li3InCl6, Li3ScCl6 and Li3ErCl6.
# Finished steps are skipped, so it can be restarted after an interruption.
. "$PSScriptRoot\common.ps1"
$start = Get-Date
& $Py -u scripts\run_peierls.py
$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
Write-Host "Finished after $h h. Comparison: runs\peierls_comparison.txt (log: runs_peierls.log)" -ForegroundColor Green
