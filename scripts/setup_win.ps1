# AlphaLab Windows one-shot setup (PowerShell 5.1+ / 7+).
# Creates an isolated .venv (never installs into Anaconda base), installs -e ".[dev]", runs pytest.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (Test-Path ".venv\Scripts\python.exe") {
    Write-Host "[1/4] Reusing existing .venv"
} else {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($uv) {
        Write-Host "[1/4] Creating .venv with uv"
        & uv venv --python 3.12 .venv
    } else {
        Write-Host "[1/4] uv not found; creating .venv with Python 3.12"
        $py = Get-Command py -ErrorAction SilentlyContinue
        if (-not $py) {
            throw "Python 3.12 not found. Install Python 3.12 from python.org or install uv, then rerun."
        }
        $exe = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $exe) {
            throw "py -3.12 not available. Install Python 3.12 from python.org or install uv."
        }
        if ($exe -match "anaconda|miniconda") {
            Write-Host "NOTE: only an Anaconda Python 3.12 found; creating an isolated venv (base env is NOT modified)."
            Write-Host "      Prefer installing python.org Python 3.12 or uv for a fully independent interpreter."
        }
        & $exe -m venv .venv
    }
}

$vpy = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { throw "Failed to create .venv\Scripts\python.exe" }

Write-Host "[2/4] Upgrading pip inside .venv"
& $vpy -m pip install --upgrade pip

Write-Host "[3/4] Installing package in editable mode with dev extras"
if (Get-Command uv -ErrorAction SilentlyContinue) {
    & uv pip install --python $vpy -e ".[dev]"
} else {
    & $vpy -m pip install -e ".[dev]"
}

Write-Host "[4/4] Running pytest"
& $vpy -m pytest tests -v
if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
Write-Host "AlphaLab Windows setup complete."
