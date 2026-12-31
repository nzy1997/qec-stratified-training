# qec-stratified-training

Official companion code, exact posterior-preserving syndrome stratification (PSS) and fault-count-stratified sampling (FSS) samplers, locked RegMix proportions, exact $d=3$ and Section 4 coverage-LP verification scripts, 3D-CNN neural decoders, HiGHS ILP conflict cleaner, curated paper result summaries, and MirrorQ validator for:

> **Sampling Principles for Low-Noise Neural Quantum Decoding**  
> Zhong-Yi Ni, Jia-Han Chen, Xin Wang, and Jin-Guo Liu (2026)

- **Benchmark Portal & Leaderboard**: [MirrorQ QEC Decoder Benchmark](https://bench.qudeleap.com/benchmark/qec-decoder)
- **Repository**: [https://github.com/nzy1997/qec-stratified-training](https://github.com/nzy1997/qec-stratified-training)

## Key Highlights

- **Exact Posterior-Preserving Syndrome Stratification (PSS)**: partitions detectors into disjoint-mechanism masks via balanced descending-degree graph coloring and draws exact histories from $P_p(e \mid T_A = t)$ in $O(|A| + m)$ operations per shot via two backward dynamic programs (`pss.py`), preserving exact target logical posteriors $Q_v(y \mid s) = P_p(y \mid s)$ without rejection sampling.
- **Exact Fault-Count-Stratified Sampling (FSS) & RegMix**: draws complete independent-Bernoulli DEM histories from $Q_w(e) = \sum_{k=0}^{K_{\max}} w_k P_p(e \mid K=k)$ (`stratified.py`) and optimizes proportions via Gaussian-kernel regression (`regmix.py`), shipped with locked paper proportions (`configs/quotas/`).
- **Exact Population & Coverage-LP Verification Scripts**:
  - `scripts/verify_distance3.py`: exact $2^{16}$-syndrome floating-point propagation verifying the distance-3 posterior-reversal stress test and generating-function identity $\Phi_A(z, u)$ (Table 1 & Appendix E).
  - `scripts/verify_coverage_lp.py`: evaluates the Section 4 coverage-constrained linear program, maximum-weight independent-set (MWIS) mask augmentation, and Proposition 4 two-pair adaptive rule directly on the unsplit $d=5$ surface-code and $d=7$ color-code Stim DEMs (Section 4.2 & Appendix G, Table G1).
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

| Scene | Circuit Family | $d$ | Rounds | Target $p$ | Detectors | Mechanisms | 3D-CNN Params | Locked FSS $\bar{K}$ | PSS Masks (sizes) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `surface_d5_p001` | `surface_code:rotated_memory_z` | 5 | 5 | 0.001 | 120 | 1,677 | 670,593 | 8.36 | 9 (13--14) |
| `surface_d5_p005` | `surface_code:rotated_memory_z` | 5 | 5 | 0.005 | 120 | 1,677 | 670,593 | 10.88 | 9 (13--14) |
| `color_d7_p001` | `color_code:memory_xyz` | 7 | 7 | 0.001 | 126 | 3,651 | 1,004,097 | 6.63 | 15 (8--9) |
| `surface_d7_p002` | `surface_code:rotated_memory_z` | 7 | 7 | 0.002 | 336 | 5,471 | 1,276,801 | 16.74 | 11 (30--31) |

## Quick Start

### 1. Reproduce Paper Summary Numbers & Theoretical Checks

```bash
# Print audited 4-seed FSS & PSS benchmark tables from paper_results/*.json
python scripts/summarize_paper_results.py

# Exact 2^16-syndrome distance-3 posterior-reversal stress test (Table 1 & Appendix E)
python scripts/verify_distance3.py

# Section 4 coverage-constrained LP & Proposition 4 adaptive rule on d=5 / d=7 DEMs (Table G1)
python scripts/verify_coverage_lp.py
```

### 2. Draw Posterior-Preserving Syndrome-Stratified (PSS) Batches

```python
from qec_stratified_training import TStratifiedDemSampler, load_scene_layout

layout = load_scene_layout("surface_d5_p001")
sampler = TStratifiedDemSampler(layout.dem, target_kbar=8.36, natural_frac=0.05)
det_packed, obs, k_counts = sampler.sample_block(n_shots=4096, seed=0, pack_bits=True)
```

### 3. Generate Stratified / ILP-Cleaned Datasets (Built-in or Custom `.stim`)

```bash
# Surface code d=5, p=0.001 with locked FSS proportions + HiGHS ILP certification
qec-stratified-training generate-train \
  --scene surface_d5_p001 --shots 20480000 --shard-size 256000 \
  --ilp-clean --workers 8 --resume --output ./data/train/surface_d5_p001_regmix_ilp

# Color code d=7 or Surface code d=7 with locked FSS proportions
qec-stratified-training generate-train --scene color_d7_p001 --shots 1000000 --output ./data/color_d7

# Any custom Stim circuit + proportion JSON
qec-stratified-training generate-custom \
  --stim path/to/circuit.stim --quota path/to/quota.json \
  --shots 1000000 --ilp-clean --output ./data/custom
```

### 4. Train & Evaluate the 3D-CNN Decoder

```bash
qec-stratified-training train \
  --scene surface_d5_p001 --mode regmix --steps 100000 \
  --test-npz ./data/test/surface_d5_p001/test.npz --output ./runs/d5_regmix

qec-stratified-training eval \
  --scene surface_d5_p001 \
  --test-npz ./data/test/surface_d5_p001/test.npz \
  --checkpoint ./runs/d5_regmix/model_step100000.pt
```

### 5. Pre-computed Datasets & Checkpoints

- **Pre-computed Dataset Bundle & Representative 100k Checkpoints (`v1.0.0`)**: 20,480,000-shot `surface_d5_p001` RegMix + HiGHS ILP cleaned training set (80 shards; `0.3183%` certified conflicts, `0` solver timeouts), locked paper test sets, and inference-only 100k checkpoints attached to GitHub Release `v1.0.0`.
- **MirrorQ Benchmark Validator**: See [mirrorq_validator/README.md](mirrorq_validator/README.md).

## License

- Code: **Apache-2.0** (see [LICENSE](LICENSE))
- Pre-computed datasets & published benchmark snapshots: **CC BY 4.0**
