# Set up the project on Windows and run the tests.
# Run from the project folder (where pyproject.toml is):
#     powershell -ExecutionPolicy Bypass -File setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }

# 1. Find a Python 3.11 or newer.
Step "Looking for Python 3.11+"
$python = $null
foreach ($candidate in @("py -3.13", "py -3.12", "py -3.11", "python")) {
    $exe, $arg = $candidate.Split(" ", 2)
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    $argList = @(); if ($arg) { $argList += $arg }
    $ok = & $exe @argList -c "import sys; print(sys.version_info >= (3, 11))" 2>$null
    if ($ok -eq "True") { $python = $candidate; break }
}
if (-not $python) {
    Write-Host "Python 3.11 or newer was not found. Install it from python.org (tick 'Add to PATH'), then run this again." -ForegroundColor Red
    exit 1
}
Write-Host "Using: $python"

# 2. Create the virtual environment (once).
Step "Creating the virtual environment in .venv"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    $exe, $arg = $python.Split(" ", 2)
    $argList = @(); if ($arg) { $argList += $arg }
    & $exe @argList -m venv .venv
} else {
    Write-Host ".venv already exists; reusing it"
}
$venvPy = ".venv\Scripts\python.exe"

# 3. Install the project and its test tools.
Step "Installing the project"
& $venvPy -m pip install --upgrade pip --quiet
& $venvPy -m pip install -e ".[dev]" --quiet
if ($LASTEXITCODE -ne 0) { Write-Host "Install failed." -ForegroundColor Red; exit 1 }

# 4. Create .env from the example if it does not exist yet.
Step "Checking .env"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env: open it and paste your Gemini key." -ForegroundColor Yellow
} else {
    Write-Host ".env exists"
}

# 5. Run the tests.
Step "Running the tests"
& $venvPy -m pytest -q
if ($LASTEXITCODE -ne 0) { Write-Host "Some tests failed: copy the output above and send it." -ForegroundColor Red; exit 1 }

Write-Host "`nAll good. To use this environment in a new terminal: .venv\Scripts\Activate.ps1" -ForegroundColor Green
