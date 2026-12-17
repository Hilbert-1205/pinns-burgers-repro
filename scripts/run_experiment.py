#!/usr/bin/env python3
"""Run one of the upstream PINNs-Torch Burgers experiments.

This is a thin, explicit wrapper around the vendored upstream example.  It
keeps the Hydra overrides in one place and writes every run to
``runs/<run-name>`` so that commands, configs, metrics and predictions stay
together.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "pinns-torch"

EXPERIMENTS = {
    "burgers_forward": "burgers_continuous_forward",
    "burgers_inverse": "burgers_continuous_inverse",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS))
    parser.add_argument("--run-name", required=True, help="Directory name under runs/.")
    parser.add_argument("--epochs", type=int, default=None, help="Override trainer.max_epochs.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--cudagraph",
        choices=("default", "on", "off"),
        default="default",
        help="Override model.cudagraph_compile (default leaves upstream setting).",
    )
    parser.add_argument(
        "--overrides",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional Hydra overrides appended after the standard ones.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if not (UPSTREAM / ".project-root").exists():
        raise SystemExit(
            f"Upstream source not found at {UPSTREAM}.\n"
            "Extract the vendored archive under upstream/ first."
        )

    example = EXPERIMENTS[args.experiment]
    entry = UPSTREAM / "examples" / example / "train.py"

    command = [
        sys.executable,
        str(entry),
        f"hydra.run.dir=../../runs/{args.run_name}",
        "+save_pred=true",
        f"seed={args.seed}",
        # Rich's progress-bar renderer can raise UnicodeEncodeError on a
        # GBK/legacy Windows console (the bullet character is not encodable).
        "callbacks.rich_progress_bar=null",
        "trainer.enable_progress_bar=false",
    ]

    if args.epochs is not None:
        command.append(f"trainer.max_epochs={args.epochs}")
    if args.device == "cpu":
        command.extend(["trainer.accelerator=cpu", "trainer.devices=1"])
    elif args.device == "gpu":
        command.extend(["trainer.accelerator=gpu", "trainer.devices=[0]"])
    if args.cudagraph == "on":
        command.append("model.cudagraph_compile=true")
    elif args.cudagraph == "off":
        command.append("model.cudagraph_compile=false")

    command.extend(args.overrides)

    printable = subprocess.list2cmdline(command)
    print(f"Working directory: {UPSTREAM}")
    print(f"Command: {printable}")
    if args.dry_run:
        return 0

    run_dir = ROOT / "runs" / args.run_name
    if run_dir.exists():
        print(
            f"ERROR: run directory already exists: {run_dir}\n"
            "Choose a new --run-name or move the old run away before re-running.",
            file=sys.stderr,
        )
        return 2

    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    result = subprocess.run(command, cwd=UPSTREAM, env=env)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
