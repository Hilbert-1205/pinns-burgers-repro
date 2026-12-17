#!/usr/bin/env python3
"""Download the reference data used by PINNs-Torch for the Burgers experiment.

The upstream package can download this file automatically, but doing it here
keeps the download source and checksum explicit and reusable.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "upstream" / "pinns-torch" / "data"

SOURCES = {
    "burgers_shock.mat": (
        "https://raw.githubusercontent.com/maziarraissi/PINNs/"
        "master/appendix/Data/burgers_shock.mat"
    ),
}

SHA256 = {
    "burgers_shock.mat": "f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, dest_dir: Path, force: bool) -> Path:
    if name not in SOURCES:
        raise SystemExit(f"Unknown data file: {name}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    expected = SHA256.get(name)

    if dest.exists() and not force:
        actual = digest(dest)
        if expected is None or actual == expected:
            print(f"[ok] {dest} (sha256={actual})")
            return dest
        raise SystemExit(
            f"Checksum mismatch for existing {dest}.\n"
            f"  expected: {expected}\n  actual:   {actual}\n"
            "Re-run with --force to download it again."
        )

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {name}\n  from {SOURCES[name]}\n  to   {dest}")
    try:
        request = urllib.request.Request(
            SOURCES[name], headers={"User-Agent": "pinns-reproduction/1.0"}
        )
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        actual = digest(tmp)
        if expected is not None and actual != expected:
            raise SystemExit(
                f"Checksum mismatch for downloaded {name}.\n"
                f"  expected: {expected}\n  actual:   {actual}"
            )
        if dest.exists():
            dest.unlink()
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()

    print(f"[ok] {dest} (sha256={digest(dest)})")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file",
        dest="files",
        nargs="+",
        default=["burgers_shock.mat"],
        choices=sorted(SOURCES),
        help="Data file(s) to download (default: burgers_shock.mat).",
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination directory.")
    parser.add_argument("--force", action="store_true", help="Download even if the file exists.")
    args = parser.parse_args()

    for name in args.files:
        fetch(name, args.dest, args.force)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
