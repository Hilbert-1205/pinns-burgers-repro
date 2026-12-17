#!/usr/bin/env python3
"""Small environment check for the PINNs reproduction."""

from __future__ import annotations

import hashlib
import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "upstream" / "pinns-torch" / "data" / "burgers_shock.mat"
EXPECTED_SHA = "f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf"


def main() -> int:
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("Executable:", sys.executable)

    failed = False
    for name in ("torch", "numpy", "scipy", "matplotlib", "lightning", "hydra", "pinnstorch", "pyDOE"):
        try:
            module = importlib.import_module(name)
            print(f"{name}: {getattr(module, '__version__', 'imported')}")
        except Exception as exc:  # pragma: no cover - diagnostic path
            failed = True
            print(f"{name}: MISSING ({type(exc).__name__}: {exc})")

    try:
        import torch

        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
    except Exception as exc:  # pragma: no cover
        print("CUDA check failed:", exc)

    if DATA.exists():
        h = hashlib.sha256(DATA.read_bytes()).hexdigest()
        print("data:", DATA)
        print("data sha256:", h, "(expected match:", h == EXPECTED_SHA, ")")
    else:
        print("data: MISSING", DATA)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
