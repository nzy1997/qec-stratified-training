"""Example: Generate stratified datasets for other paper scenes or a custom Stim circuit."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> None:
    out_root = Path("demo_generated")
    commands = [
        [
            sys.executable, "-m", "qec_stratified_training.cli",
            "generate-train", "--scene", "color_d7_p001",
            "--shots", "10000", "--shard-size", "10000",
            "--output", str(out_root / "color_d7_p001_regmix"),
        ],
        [
            sys.executable, "-m", "qec_stratified_training.cli",
            "generate-train", "--scene", "surface_d7_p002",
            "--shots", "10000", "--shard-size", "10000",
            "--output", str(out_root / "surface_d7_p002_regmix"),
        ],
        [
            sys.executable, "-m", "qec_stratified_training.cli",
            "generate-train", "--scene", "surface_d5_p001",
            "--shots", "4096", "--shard-size", "4096", "--ilp-clean", "--workers", "2",
            "--output", str(out_root / "surface_d5_p001_regmix_ilp"),
        ],
    ]
    for cmd in commands:
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
