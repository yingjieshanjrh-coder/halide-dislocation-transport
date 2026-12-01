# All remaining calculations in one go (resumable; finished parts are skipped):
#   1. SevenNet environment and a quick test on this GPU
#   2. two more 450 K runs each for Li3ScCl6 and Li3ErCl6 (cores started elsewhere)
#   3. Li3InCl6 at 450 K with SevenNet (second potential)
#   4. core tracking and mobility for all runs
. "$PSScriptRoot\common.ps1"
$start = Get-Date
$P7 = Join-Path $Root ".venv-7net\Scripts\python.exe"
$notes = @()

function Run-WithRetry($python, $cfg) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Write-Host "== $cfg (attempt $attempt) ==" -ForegroundColor Cyan
        & $python -u scripts\run_all.py --config $cfg
        if ($LASTEXITCODE -eq 0) { return $true }
        if ($attempt -lt 3) { Start-Sleep -Seconds 60 }
    }
    return $false
}

Write-Host "== 1/4 SevenNet environment ==" -ForegroundColor Cyan
& "$PSScriptRoot\setup_7net.ps1"
$ok7 = ($LASTEXITCODE -eq 0)
if ($ok7) {
    & $P7 -u scripts\check_calculator.py --config config_crosscheck.yaml
    $ok7 = ($LASTEXITCODE -eq 0)
}
if (-not $ok7) { $notes += "SevenNet could not be set up or does not run on this GPU (see above); step 3 skipped" }

Write-Host "== 2/4 replicas for Li3ScCl6 and Li3ErCl6 ==" -ForegroundColor Cyan
foreach ($cfg in @("config_Li3ScCl6.yaml", "config_Li3ErCl6.yaml")) {
    if (-not (Run-WithRetry $Py $cfg)) { $notes += "$cfg failed (see its pipeline.log)" }
}

if ($ok7) {
    Write-Host "== 3/4 Li3InCl6 with SevenNet ==" -ForegroundColor Cyan
    if (-not (Run-WithRetry $P7 "config_crosscheck.yaml")) { $notes += "config_crosscheck.yaml failed (see runs_crosscheck\pipeline.log)" }
}

Write-Host "== 4/4 core tracking ==" -ForegroundColor Cyan
$cfgs = @("config.yaml", "config_Li3ScCl6.yaml", "config_Li3ErCl6.yaml")
if (Test-Path "runs_crosscheck\md") { $cfgs += "config_crosscheck.yaml" }
& $Py -u scripts\09_core_mobility.py --configs $cfgs
if ($LASTEXITCODE -ne 0) { $notes += "core tracking failed" }

$h = [math]::Round(((Get-Date) - $start).TotalHours, 1)
if ($notes.Count -eq 0) {
    Write-Host "Finished in $h h. Results: runs\core_mobility.txt and runs_*\results\summary.txt" -ForegroundColor Green
} else {
    Write-Host "Finished in $h h with problems:" -ForegroundColor Yellow
    $notes | ForEach-Object { Write-Host "  - $_" -ForegroundColor Yellow }
}
