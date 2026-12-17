param(
    [int]$ForwardEpochs = 30000,
    [int]$InverseEpochs = 40000,
    [switch]$SkipInverse
)

# See setup_env.ps1: native tools can emit warnings on stderr.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Run scripts\setup_env.ps1 first (missing $Python)."
}

& $Python scripts\download_data.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$console = Join-Path $Root "runs\burgers_forward.log"
New-Item -ItemType Directory -Force (Split-Path $console) | Out-Null
& $Python scripts\run_experiment.py --experiment burgers_forward --run-name burgers_forward --epochs $ForwardEpochs *> $console
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python scripts\evaluate_burgers.py --run-dir runs\burgers_forward --results-dir results\burgers_forward --mode forward --console-log $console
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Forward L-BFGS refinement (independent implementation, from scratch)
$console = Join-Path $Root "runs\burgers_forward_lbfgs.log"
& $Python src\minimal_pinn.py --mode forward --steps 0 --lbfgs-steps 20000 `
    --sampling legacy --init xavier_uniform --seed 1234 `
    --output results\burgers_forward_lbfgs *> $console
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python scripts\evaluate_minimal.py --result-dir results\burgers_forward_lbfgs --mode forward
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $SkipInverse) {
    $console = Join-Path $Root "runs\burgers_inverse.log"
    & $Python scripts\run_experiment.py --experiment burgers_inverse --run-name burgers_inverse --epochs $InverseEpochs *> $console
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python scripts\evaluate_burgers.py --run-dir runs\burgers_inverse --results-dir results\burgers_inverse --mode inverse --console-log $console
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Inverse L-BFGS refinement (continue from the upstream Adam checkpoint)
    $console = Join-Path $Root "runs\burgers_inverse_lbfgs.log"
    & $Python src\minimal_pinn.py --mode inverse --steps 0 --lbfgs-steps 20000 `
        --init-checkpoint runs\burgers_inverse\checkpoints\last.ckpt `
        --seed 1234 --output results\burgers_inverse_lbfgs *> $console
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python scripts\evaluate_minimal.py --result-dir results\burgers_inverse_lbfgs --mode inverse
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
