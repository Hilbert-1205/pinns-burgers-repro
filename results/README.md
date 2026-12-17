# Result directories

Each directory contains the machine-readable metrics, figures and prediction
arrays for one run.  The full commands and reproduction notes are in the
top-level [README](../README.md) and [report](../report.md).

| Directory | Experiment | Method | Key result |
|---|---|---|---|
| `burgers_forward/` | Forward | Upstream `pinns-torch`, Adam 30,000 epochs | relative L2 = 2.5351e-2 |
| `burgers_forward_lbfgs/` | Forward | `src/minimal_pinn.py`, Torch L-BFGS from scratch | relative L2 = 1.5521e-3 |
| `burgers_inverse/` | Inverse | Upstream `pinns-torch`, Adam 40,000 epochs | relative L2(u) = 1.0043e-2; λ2 relative error = 17.43% |
| `burgers_inverse_lbfgs/` | Inverse | Torch L-BFGS, continuing from the upstream Adam checkpoint | relative L2(u) = 1.4628e-3; λ2 relative error = 0.0872% |

Common files:

- `metrics.json` / `evaluation.json`: exact metrics and run metadata.
- `predictions.npz`: `x`, `t`, `exact`, `pred` arrays on the reference grid.
- `solution_fields.png`: exact solution, PINN prediction, absolute error.
- `solution_slices.png`: slices at t = 0.25, 0.50, 0.75.
- `training_loss.png` (upstream runs) or `training_history.png` (minimal runs).
- `resolved_config.yaml`, `hydra_overrides.yaml`, `training_metrics.csv.gz`
  for upstream runs; `model.pt`, `training_points.npz`, `history.csv` for
  minimal runs.
