# qec-stratified-training

Official companion code, locked RegMix quotas, 3D-CNN neural decoder architecture, HiGHS ILP conflict cleaner, curated paper result summaries, and MirrorQ validator for:

> **Stratified Training Distributions and Sample Selection for Low-Noise Neural Quantum Error-Correction Decoders**  
> Zhong-Yi Ni and Jin-Guo Liu (2026)

- **Benchmark Portal & Leaderboard**: [MirrorQ (`https://bench.qudeleap.com`)](https://bench.qudeleap.com)
- **Repository**: [https://github.com/nzy1997/qec-stratified-training](https://github.com/nzy1997/qec-stratified-training)

## Key Highlights

- **Exact Fault-Count-Stratified Sampling**: draws complete independent-Bernoulli DEM histories from $Q_w(e) = \sum_{k=0}^{K_{\max}} w_k P_p(e \mid K=k)$ while preserving exact target-noise conditional distributions $P_p(e \mid K=k)$ within every fault-count stratum (`stratified.py`).
- **RegMix Surrogate Quota Selection**: Gaussian-kernel surrogate optimization over simplex proposals (`regmix.py`) together with the four paper-locked RegMix quotas (`configs/quotas/`).
- **BP+OSD-0 + HiGHS ILP Single-History Conflict Cleaning**: syndrome-only parallel product-sum BP50+OSD-0 screening followed by persistent HiGHS MILP dual lower-bound verification (`ilp_cleaner.py`).
  > **Note**: `ilp_clean_mask` and `ilp_delta_c` certify **single-history minimum DEM cost gaps** ($\Delta c = b(s, y) - c_p(e') > \ln 10 + \varepsilon_{\mathrm{tol}}$), **not** exact logical MAP posteriors. Physical simulated labels $y = Le$ are always preserved.
- **3D-CNN Neural Decoder & Fixed-Budget Training**: exact 3D residual convolutional decoders (`670,593` / `1,004,097` / `1,276,801` parameters in `model.py`), AdamW + 1k warmup / 200k cosine schedule (`train.py`), MWPM reference scoring, per-$K$ error decomposition, and dual-paired Satterthwaite/Bonferroni CIs (`evaluate.py`).
- **Curated Paper Results & MirrorQ Validator v3**: audited lightweight JSON summaries (`paper_results/` + `scripts/summarize_paper_results.py`) and a Validator Contract v3 implementation (`mirrorq_validator/`).

## Installation

```bash
git clone https://github.com/nzy1997/qec-stratified-training.git
cd qec-stratified-training
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
make check PYTHON=.venv/bin/python
```

## Built-in Paper Scenes

| Scene | Circuit Family | $d$ | Rounds | Target $p$ | Detectors | Mechanisms | 3D-CNN Params | Locked RegMix $\bar{K}$ | Locked Test Shots |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `surface_d5_p001` | `surface_code:rotated_memory_z` | 5 | 5 | 0.001 | 120 | 1,677 | 670,593 | 8.36 | 20,000,000 |
| `surface_d5_p005` | `surface_code:rotated_memory_z` | 5 | 5 | 0.005 | 120 | 1,677 | 670,593 | 10.88 | 20,000,000 |
| `color_d7_p001` | `color_code:memory_xyz` | 7 | 7 | 0.001 | 126 | 3,651 | 1,004,097 | 6.63 | 20,000,000 |
| `surface_d7_p002` | `surface_code:rotated_memory_z` | 7 | 7 | 0.002 | 336 | 5,471 | 1,276,801 | 15.42 | 10,000,000 |

## Quick Start

### 1. Reproduce Paper Summary Numbers

```bash
python scripts/summarize_paper_results.py
```

### 2. Generate Stratified / ILP-Cleaned Datasets (Built-in or Custom `.stim`)

```bash
# Surface code d=5, p=0.001 with locked RegMix quota + HiGHS ILP certification
qec-stratified-training generate-train \
  --scene surface_d5_p001 --shots 20480000 --shard-size 256000 \
  --ilp-clean --workers 8 --resume --output ./data/train/surface_d5_p001_regmix_ilp

# Color code d=7 or Surface code d=7 with locked RegMix quota
qec-stratified-training generate-train --scene color_d7_p001 --shots 1000000 --output ./data/color_d7

# Any custom Stim circuit + quota JSON
qec-stratified-training generate-custom \
  --stim path/to/circuit.stim --quota path/to/quota.json \
  --shots 1000000 --ilp-clean --output ./data/custom
```

### 3. Train & Evaluate the 3D-CNN Decoder

```bash
qec-stratified-training train \
  --scene surface_d5_p001 --mode regmix --steps 100000 \
  --test-npz ./data/test/surface_d5_p001/test.npz --output ./runs/d5_regmix

qec-stratified-training eval \
  --scene surface_d5_p001 \
  --test-npz ./data/test/surface_d5_p001/test.npz \
  --checkpoint ./runs/d5_regmix/model_step100000.pt
```

### 4. Pre-computed Datasets & Checkpoints

- **Pre-computed 577 MB Dataset Bundle (`dataset-v1`)**: 20,480,000-shot `surface_d5_p001` RegMix + HiGHS ILP cleaned training set (80 shards, 203 MB; `0.3183%` certified conflicts, `0` solver timeouts) + all four locked paper test sets (374 MB total, bit-for-bit paper SHA-256).
- **Representative 100k Checkpoints**: Inference-only weights (`RegMix` and natural baseline for `surface_d5_p001` and `color_d7_p001`) attached to GitHub Release `v1.0.0`.
- **MirrorQ Benchmark Validator**: See [mirrorq_validator/README.md](mirrorq_validator/README.md).

## License

- Code: **Apache-2.0** (see [LICENSE](LICENSE))
- Pre-computed datasets & published benchmark snapshots: **CC BY 4.0**
