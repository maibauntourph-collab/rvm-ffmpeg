# Local installer for the RVM + Chroma Studio MVP (Windows PowerShell).
#
# Usage:
#   .\install.ps1
#   .\install.ps1 -NoVenv
#   .\install.ps1 -NoModel
#
# If PowerShell blocks the script, run once:
#   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned

param(
    [switch]$NoVenv,
    [switch]$NoModel
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot '..')

function OK   { param($m) Write-Host "[OK]  $m" -ForegroundColor Green }
function WARN { param($m) Write-Host "[!]   $m" -ForegroundColor Yellow }
function ERR  { param($m) Write-Host "[X]   $m" -ForegroundColor Red }

Write-Host "=== RVM + Chroma Studio MVP installer ===`n"

# 1. Python ----------------------------------------------------------------
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    ERR "python not on PATH. Install Python 3.10+ from https://www.python.org/"
    Write-Host "    During install, tick 'Add Python to PATH'."
    exit 1
}
$pyv = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
OK "python $pyv detected"

# 2. ffmpeg ----------------------------------------------------------------
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
if (-not $ffmpeg) {
    WARN "ffmpeg not on PATH."
    Write-Host "    winget install Gyan.FFmpeg"
    Write-Host "    or:    choco install ffmpeg"
    Write-Host "    or download: https://ffmpeg.org/download.html"
    Write-Host "    Continuing — chroma path will fail until ffmpeg is on PATH."
} else {
    OK "ffmpeg detected"
}

# 3. Virtualenv ------------------------------------------------------------
if (-not $NoVenv) {
    if (-not (Test-Path '.venv')) {
        & python -m venv .venv
        OK "created .venv"
    }
    & .\.venv\Scripts\Activate.ps1
    OK "activated .venv"
}

# 4. pip deps --------------------------------------------------------------
& python -m pip install --upgrade pip | Out-Null
& python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { ERR "pip install failed."; exit 1 }
OK "installed requirements.txt"

# 5. RVM weights -----------------------------------------------------------
if (-not $NoModel) {
    $existing = Get-ChildItem -Path "models" -Filter "*.torchscript" -ErrorAction SilentlyContinue
    if ($existing) {
        OK "RVM checkpoint already present in models\"
    } else {
        & python scripts\download_rvm_model.py --variant mobilenetv3 --precision fp32
        OK "RVM mobilenetv3 fp32 downloaded into models\"
    }
}

Write-Host ""
OK "install complete"
Write-Host ""
Write-Host "Run the UI:"
if (-not $NoVenv) { Write-Host "  .\.venv\Scripts\Activate.ps1" }
Write-Host "  python app.py            # http://localhost:7860"
Write-Host ""
Write-Host "Or:"
Write-Host "  python scripts\run_chroma_demo.py --help"
