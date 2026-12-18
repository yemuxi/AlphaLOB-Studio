# Fixed environment setup script for AlphaLOB-Studio (Windows PowerShell 5.1)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[setup] Creating virtual environment .venv ..."
    python -m venv .venv
}

$Py = Join-Path $Root ".venv\Scripts\python.exe"

Write-Host "[setup] Upgrading pip/setuptools/wheel ..."
& $Py -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] Installing PyTorch with CUDA 12.4 ..."
& $Py -m pip install torch --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] Installing project dependencies and editable package ..."
& $Py -m pip install -e ".[dev]"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] Writing requirements.lock ..."
& $Py -m pip freeze | Out-File -Encoding utf8 requirements.lock

Write-Host "[setup] Environment setup complete."
