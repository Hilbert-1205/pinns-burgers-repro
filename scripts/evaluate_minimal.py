#!/usr/bin/env python3
"""Create figures and an evaluation summary for a src/minimal_pinn.py run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_burgers import save_solution_fields, save_solution_slices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "upstream" / "pinns-torch" / "data" / "burgers_shock.mat"


def display_path(path: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("forward", "inverse"), required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    arrays = np.load(result_dir / "predictions.npz")
    x = arrays["x"]
    t = arrays["t"]
    exact = arrays["exact"]
    pred = arrays["pred"]

    summary = {
        "result_dir": display_path(result_dir),
        "mode": args.mode,
        "relative_l2_error": float(np.linalg.norm(pred - exact) / np.linalg.norm(exact)),
        "max_abs_error": float(np.max(np.abs(pred - exact))),
        "mae": float(np.mean(np.abs(pred - exact))),
    }
    metrics_path = result_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in ("steps", "lbfgs_steps", "elapsed_seconds", "init_checkpoint", "seed"):
            if key in metrics:
                summary[key] = metrics[key]
        if args.mode == "inverse":
            for key in ("lambda1", "lambda2", "true_lambda1", "true_lambda2"):
                if key in metrics:
                    summary[key] = metrics[key]
            if "lambda1" in summary:
                summary["lambda1_rel_error"] = abs(summary["lambda1"] - 1.0) / 1.0
            if "lambda2" in summary:
                summary["lambda2_rel_error"] = (
                    abs(summary["lambda2"] - (0.01 / math.pi)) / (0.01 / math.pi)
                )

    save_solution_fields(pred, exact, x, t, result_dir / "solution_fields.png")
    save_solution_slices(pred, exact, x, t, result_dir / "solution_slices.png")

    history_path = result_dir / "history.csv"
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        steps, errs, losses = [], [], []
        for row in rows:
            if not row.get("rel_l2"):
                continue
            steps.append(float(row["step"]))
            errs.append(float(row["rel_l2"]))
            losses.append(float(row["loss"]) if row.get("loss") not in (None, "") else math.nan)
        if steps:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
            axes[0].plot(steps, errs, marker="o", linewidth=1.5)
            axes[0].set_xlabel("step")
            axes[0].set_ylabel("relative L2 error")
            axes[0].set_title("Validation error")
            axes[0].grid(alpha=0.3)
            finite = [(s, l) for s, l in zip(steps, losses) if math.isfinite(l)]
            if finite:
                axes[1].semilogy([s for s, _ in finite], [l for _, l in finite], marker="o", linewidth=1.5)
                axes[1].set_ylabel("loss")
                axes[1].set_xlabel("step")
                axes[1].set_title("Training loss")
                axes[1].grid(alpha=0.3)
            fig.savefig(result_dir / "training_history.png", dpi=200)
            plt.close(fig)

    (result_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
