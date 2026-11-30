# MD at 450 K for Li3ScCl6 and Li3ErCl6 (Li3InCl6 is already done): core/bulk Li
# transport and the motion of the dislocation cores. Resumable.
. "$PSScriptRoot\common.ps1"
$start = Get-Date
$failed = @()
foreach ($cfg in @("config_Li3ScCl6.yaml", "config_Li3ErCl6.yaml")) {
    $code = 1
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Write-Host "== $cfg (attempt $attempt) ==" -ForegroundColor Cyan
        & $Py -u scripts\run_all.py --config $cfg
        $code = $LASTEXITCODE
        if ($code -eq 0) { break }
        if ($attempt -lt 3) { Start-Sleep -Seconds 60 }
    }
    if ($code -ne 0) { $failed += $cfg }
}
$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
if ($failed.Count -eq 0) {
    Write-Host "Finished in $h h." -ForegroundColor Green
} else {
    Write-Host "Finished in $h h; failed: $($failed -join ', ') (see runs_*\pipeline.log)" -ForegroundColor Red
}
