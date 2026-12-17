param(
    [string]$IndexUrl = "https://pypi.org/simple"
)

# Native tools (uv/pip) may write progress or warnings to stderr; do not let
# Windows PowerShell treat those as terminating errors.  Exit codes are checked
# explicitly below.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv")) {
    python -m venv .venv --system-site-packages
}

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Virtual environment Python not found: $Python"
}

$baseOk = & $Python -c "import torch, numpy, scipy, matplotlib; print(torch.__version__, torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) {
    throw "The base Python environment must already provide torch/numpy/scipy/matplotlib (see environment/base-packages.txt)."
}
Write-Host "Reused base packages (torch numpy scipy matplotlib): $baseOk"

$requirements = Join-Path $Root "environment\requirements.txt"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($uv) {
    Write-Host "Using uv: $($uv.Source)"
    & $uv.Source pip install --python $Python --no-deps --index-url $IndexUrl -r $requirements
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $uv.Source pip install --python $Python --no-deps --index-url $IndexUrl -e upstream\pinns-torch
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    & $Python -m pip install --no-deps --index-url $IndexUrl -r $requirements
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python -m pip install --no-deps --no-build-isolation --index-url $IndexUrl -e upstream\pinns-torch
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Python -m pip list --format=freeze |
    Select-String -Pattern "^(torch|torchvision|lightning|torchmetrics|hydra-core|pinnstorch|numpy|scipy|matplotlib|rootutils|PyDOE)=="
