# Agent instructions

This repository is the public companion codebase for *"Stratified Training Distributions and Sample Selection for Low-Noise Neural Quantum Error-Correction Decoders"*.

## Core scientific invariants

- Always preserve the distinction between **single-history minimum DEM cost ILP certification** (`ilp_clean_mask`, `ilp_delta_c`) and **exact logical MAP** posteriors.
- Keep physical simulated labels `y = Le` intact in all datasets and evaluations.
- Never commit large binary datasets (`.npz`), checkpoints (`.pt`), credentials, or machine-local paths.

## Layout

- `src/qec_stratified_training/`: circuits, exact conditional $P_p(e\mid K=k)$ sampler, RegMix surrogate, BP+OSD-0 + HiGHS ILP cleaner, 3D-CNN architecture, training, evaluation, and CLI.
- `paper_results/`: curated lightweight JSON summaries matching the manuscript's reported tables and figures.
- `mirrorq_validator/`: MirrorQ Validator Contract v3 implementation and `Dockerfile` for `bench.qudeleap.com`.
- `tests/`: unit and contract tests.

## Validation

Run `make check` after any code change.
