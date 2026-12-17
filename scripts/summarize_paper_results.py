"""Print Table 1 and key audited headline numbers directly from paper_results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "paper_results"

    print("=== 1. Surface d=5, p=0.001 (100k updates, 4 paired seeds, 20M test) ===")
    surf = json.loads((root / "surface_d5_p001_100k_curves.json").read_text(encoding="utf-8"))
    for arm in ("p", "10p", "20p", "RegMix"):
        vals_10k = [r["ler"] for r in surf["rows"] if r["arm"] == arm and r["step"] == 10_000]
        vals_100k = [r["ler"] for r in surf["rows"] if r["arm"] == arm and r["step"] == 100_000]
        print(f"  {arm:8s} | 10k={np.mean(vals_10k)*100:8.4f}% | 100k={np.mean(vals_100k)*100:8.5f}%")

    print("\n=== 2. Surface d=5, p=0.005 (100k updates, 4 paired seeds, 20M test) ===")
    p005 = json.loads((root / "surface_d5_p005_100k_summary.json").read_text(encoding="utf-8"))
    for arm, label in (("5p", "q=p (natural)"), ("10p", "q=2p"), ("RegMix", "RegMix (transferred)")):
        print(f"  {label:22s} | 100k={p005['means'][arm]*100:.4f}%")
    m5 = json.loads((root / "surface_d5_p005_native_regmix.json").read_text(encoding="utf-8"))
    print(f"  {'RegMix (native)':22s} | 100k={m5['mean_100k_ler']*100:.4f}% ± {m5['sem_100k_ler']*100:.4f}%")

    print("\n=== 3. Color d=7, p=0.001 (100k updates, 4 paired seeds, 20M test) ===")
    col = json.loads((root / "color_d7_p001_100k_curves.json").read_text(encoding="utf-8"))
    for arm in ("1p", "5p", "10p", "RegMix"):
        vals_10k = [r["ler"] for r in col["rows"] if r["arm"] == arm and r["step"] == 10_000]
        vals_100k = [r["ler"] for r in col["rows"] if r["arm"] == arm and r["step"] == 100_000]
        if vals_100k:
            print(f"  {arm:8s} | 10k={np.mean(vals_10k)*100:8.4f}% | 100k={np.mean(vals_100k)*100:8.4f}%")

    print("\n=== 4. Surface d=7, p=0.002 (30k updates, 2 paired seeds, 10M test) ===")
    d7 = json.loads((root / "surface_d7_p002_30k_scaling.json").read_text(encoding="utf-8"))
    print(f"  MWPM ref | LER={d7['test_002_lock']['mwpm']['ler']*100:.5f}%")
    for arm, info in d7["arm_summary"].items():
        print(f"  {arm:8s} | p=0.002={info['mean_002']*100:.5f}% | p=0.001={info['mean_001']*100:.5f}%")


if __name__ == "__main__":
    main()
