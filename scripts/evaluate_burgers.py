#!/usr/bin/env python3
"""Evaluate a completed PINNs-Torch Burgers run and produce result artifacts.

Reads the upstream ``predictions.pkl`` + checkpoint from a run under
``runs/<name>`` and writes figures, metrics and a compact prediction archive
under ``results/<name>``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import pickle
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "upstream" / "pinns-torch" / "data" / "burgers_shock.mat"


def display_path(path: Path) -> str:
    """Return a path relative to the repository root when possible."""
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()


def pde_fn(*args, **kwargs):  # noqa: ANN002, ANN003
    """Placeholder so Lightning checkpoints that persisted ``__main__.pde_fn`` can be loaded."""
    raise RuntimeError("Placeholder function; never called.")


def read_data_fn(*args, **kwargs):  # noqa: ANN002, ANN003
    """Placeholder for upstream Lightning checkpoint deserialization."""
    raise RuntimeError("Placeholder function; never called.")


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_predictions(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as fh:
        obj = pickle.load(fh)
    out: dict[str, np.ndarray] = {}
    for key, value in obj.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.detach().cpu().numpy()
        else:
            out[key] = np.asarray(value)
    return out


def load_metrics_csv(run_dir: Path) -> list[dict[str, str]]:
    candidates = sorted((run_dir / "csv").glob("version_*/metrics.csv"))
    if not candidates:
        return []
    with candidates[-1].open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def as_number(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def extract_extra_variables(run_dir: Path) -> dict[str, float]:
    ckpt = run_dir / "checkpoints" / "last.ckpt"
    if not ckpt.exists():
        return {}
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", {})
    out: dict[str, float] = {}
    for key, value in state.items():
        if key.startswith("extra_variables."):
            name = key.split(".", 1)[1]
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                out[name] = float(value.detach().cpu())
    return out


def save_solution_fields(pred: np.ndarray, exact: np.ndarray, x: np.ndarray, t: np.ndarray, path: Path) -> None:
    extent = [float(t.min()), float(t.max()), float(x.min()), float(x.max())]
    vmin, vmax = float(exact.min()), float(exact.max())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    panels = [
        ("Exact", exact, "rainbow", vmin, vmax),
        ("PINN prediction", pred, "rainbow", vmin, vmax),
        ("Absolute error", np.abs(pred - exact), "viridis", None, None),
    ]
    for ax, (title, data, cmap, lo, hi) in zip(axes, panels):
        image = ax.imshow(data, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.set_xlabel("t")
        ax.set_ylabel("x")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_solution_slices(pred: np.ndarray, exact: np.ndarray, x: np.ndarray, t: np.ndarray, path: Path) -> None:
    indices = [25, 50, 75]
    fig, axes = plt.subplots(1, len(indices), figsize=(12.5, 4.0), constrained_layout=True)
    for ax, idx in zip(axes, indices):
        ax.plot(x, exact[:, idx], "b-", linewidth=2, label="Exact")
        ax.plot(x, pred[:, idx], "r--", linewidth=2, label="Prediction")
        ax.set_title(f"t = {t[idx]:.3f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u")
        ax.set_xlim([-1.1, 1.1])
        ax.set_ylim([-1.1, 1.1])
    axes[0].legend()
    fig.suptitle("Burgers equation: exact vs PINN")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_loss_curve(rows: list[dict[str, str]], path: Path) -> None:
    points: list[tuple[int, float]] = []
    for row in rows:
        step = as_number(row.get("step"))
        loss = as_number(row.get("train/loss"))
        if step is not None and loss is not None and math.isfinite(loss):
            points.append((int(step), loss))
    if not points:
        return
    steps = np.array([p[0] for p in points])
    losses = np.array([p[1] for p in points])
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.semilogy(steps, losses, color="tab:blue", alpha=0.35, linewidth=0.8, label="training loss")
    if len(losses) >= 50:
        window = max(10, len(losses) // 100)
        kernel = np.ones(window) / window
        smoothed = np.convolve(losses, kernel, mode="valid")
        ax.semilogy(steps[window - 1 :], smoothed, color="tab:red", linewidth=1.8, label=f"moving mean ({window})")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss")
    ax.set_title("Training loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_parameter_evolution(rows: list[dict[str, str]], extras: dict[str, float], path: Path) -> None:
    columns = [c for c in (rows[0].keys() if rows else []) if c in {"l1", "l2"}]
    if not columns:
        return
    steps, values = [], {c: [] for c in columns}
    for row in rows:
        step = as_number(row.get("step"))
        if step is None:
            continue
        present = [as_number(row.get(c)) for c in columns]
        if all(v is None for v in present):
            continue
        steps.append(int(step))
        for c, v in zip(columns, present):
            values[c].append(v)
    if not steps:
        return
    fig, axes = plt.subplots(len(columns), 1, figsize=(8, 3.0 * len(columns)), squeeze=False, constrained_layout=True)
    for ax, column in zip(axes[:, 0], columns):
        series = np.array([np.nan if v is None else v for v in values[column]], dtype=float)
        ax.plot(steps, series, linewidth=1.2)
        ax.set_xlabel("step")
        ax.set_ylabel(column)
        ax.grid(alpha=0.3)
        ax.set_title(f"Recovered {column} during training")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def parse_elapsed(console_log: Path | None) -> float | None:
    if console_log is None or not console_log.exists():
        return None
    text = read_text(console_log)
    matches = re.findall(r"Elapsed time:\s*([0-9.eE+-]+)", text)
    if not matches:
        return None
    return float(matches[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("forward", "inverse"), required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--console-log", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    results_dir = (args.results_dir or (ROOT / "results" / run_dir.name)).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    data = scipy.io.loadmat(args.data)
    x = np.asarray(data["x"]).ravel().astype(np.float64)
    t = np.asarray(data["t"]).ravel().astype(np.float64)
    exact = np.asarray(np.real(data["usol"]), dtype=np.float64)

    preds = load_predictions(run_dir / "predictions.pkl")
    if "u" not in preds:
        raise SystemExit("predictions.pkl does not contain key 'u'")
    pred = np.asarray(preds["u"]).reshape(exact.shape).astype(np.float64)

    rows = load_metrics_csv(run_dir)
    extras = extract_extra_variables(run_dir) if args.mode == "inverse" else {}
    metrics: dict[str, Any] = {
        "run_dir": display_path(run_dir),
        "results_dir": display_path(results_dir),
        "mode": args.mode,
        "data_path": display_path(args.data),
        "data_sha256": sha256(args.data),
        "shape": list(exact.shape),
        "relative_l2_error": float(np.linalg.norm(pred - exact) / np.linalg.norm(exact)),
        "max_abs_error": float(np.max(np.abs(pred - exact))),
        "mae": float(np.mean(np.abs(pred - exact))),
        "training_elapsed_seconds": parse_elapsed(args.console_log),
    }
    config_path = run_dir / ".hydra" / "config.yaml"
    if config_path.exists():
        try:
            cfg = yaml.safe_load(read_text(config_path))
            metrics["hyperparameters"] = {
                "seed": cfg.get("seed"),
                "N_f": cfg.get("N_f"),
                "N0": cfg.get("N0"),
                "N_b": cfg.get("N_b"),
                "N_u": cfg.get("N_u"),
                "max_epochs": (cfg.get("trainer") or {}).get("max_epochs"),
                "layers": (cfg.get("net") or {}).get("layers"),
                "loss_fn": (cfg.get("model") or {}).get("loss_fn"),
                "cudagraph_compile": (cfg.get("model") or {}).get("cudagraph_compile"),
            }
        except Exception as exc:  # pragma: no cover - keep evaluation robust
            metrics["hyperparameters_error"] = str(exc)

    if rows:
        final_row = rows[-1]
        for key in ("val/error_u", "val/loss"):
            value = as_number(final_row.get(key))
            if value is not None:
                metrics[key.replace("/", "_")] = value
        readme_config = run_dir / ".hydra" / "config.yaml"
        if readme_config.exists():
            shutil.copyfile(readme_config, results_dir / "resolved_config.yaml")
        overrides = run_dir / ".hydra" / "overrides.yaml"
        if overrides.exists():
            shutil.copyfile(overrides, results_dir / "hydra_overrides.yaml")
        src_csv = sorted((run_dir / "csv").glob("version_*/metrics.csv"))[-1]
        with src_csv.open("rb") as src, gzip.open(results_dir / "training_metrics.csv.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)

    if args.mode == "inverse":
        l1 = extras.get("l1")
        l2 = extras.get("l2")
        if l2 is not None:
            metrics["recovered_lambda1"] = l1
            metrics["recovered_lambda2"] = float(math.exp(l2))
            metrics["recovered_log_lambda2"] = l2
            metrics["true_lambda1"] = 1.0
            metrics["true_lambda2"] = 0.01 / math.pi
            metrics["lambda1_abs_error"] = abs(float(l1) - 1.0) if l1 is not None else None
            metrics["lambda2_abs_error"] = abs(float(math.exp(l2)) - 0.01 / math.pi)
            metrics["lambda1_rel_error"] = abs(float(l1) - 1.0) / 1.0 if l1 is not None else None
            metrics["lambda2_rel_error"] = (
                abs(float(math.exp(l2)) - 0.01 / math.pi) / (0.01 / math.pi)
            )

    save_solution_fields(pred, exact, x, t, results_dir / "solution_fields.png")
    save_solution_slices(pred, exact, x, t, results_dir / "solution_slices.png")
    save_loss_curve(rows, results_dir / "training_loss.png")
    if args.mode == "inverse":
        save_parameter_evolution(rows, extras, results_dir / "parameter_evolution.png")

    np.savez_compressed(
        results_dir / "predictions.npz",
        x=x,
        t=t,
        exact=exact.astype(np.float32),
        pred=pred.astype(np.float32),
    )
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
