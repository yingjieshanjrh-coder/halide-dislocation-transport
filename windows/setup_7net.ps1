# Separate Python environment for SevenNet. SevenNet needs e3nn >= 0.5 while
# MACE pins e3nn 0.4.4, so the two potentials cannot share .venv.
# Created once (a few GB of downloads); later calls return immediately.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$P7 = Join-Path $Root ".venv-7net\Scripts\python.exe"
if (-not (Test-Path $P7)) {
    $line = Get-Content (Join-Path $Root ".venv\pyvenv.cfg") | Where-Object { $_ -match '^executable\s*=' }
    if (-not $line) { Write-Host "cannot find the base Python in .venv\pyvenv.cfg" -ForegroundColor Red; exit 1 }
    $Base = ($line -split '=', 2)[1].Trim()
    Write-Host "Creating .venv-7net with $Base"
    & $Base -m venv .venv-7net
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
& $P7 -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('sevenn') and u.find_spec('ase') and u.find_spec('yaml') else 1)"
if ($LASTEXITCODE -eq 0) { exit 0 }
Write-Host "Installing PyTorch (CUDA 13) and SevenNet into .venv-7net ..." -ForegroundColor Cyan
& $P7 -m pip install --upgrade pip
& $P7 -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) { Write-Host "PyTorch installation failed" -ForegroundColor Red; exit 1 }
& $P7 -m pip install -c windows\constraints_7net.txt sevenn numpy scipy matplotlib pyyaml "ase>=3.23"
if ($LASTEXITCODE -ne 0) { Write-Host "SevenNet installation failed (see the pip messages above)" -ForegroundColor Red; exit 1 }
exit 0
