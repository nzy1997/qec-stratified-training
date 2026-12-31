"""Public API for qec-stratified-training."""
from .circuits import (
    SCENES,
    DemLayout,
    SceneSpec,
    build_mwpm_matcher,
    circuit_to_layout,
    detector_geometry,
    load_custom_circuit,
    load_scene_circuit,
    load_scene_layout,
    load_scene_quota,
    make_circuit,
)
from .evaluate import evaluate_mwpm, evaluate_neural_decoder, paired_ler_ci
from .ilp_cleaner import (
    GAP,
    STATUS_CERTIFIED_CLEAN,
    STATUS_CERTIFIED_CONFLICT,
    STATUS_NOT_NOMINATED,
    STATUS_UNVERIFIED,
    OwnClassBoundVerifier,
    WitnessBpOsd0Screener,
    generate_ilp_cleaned_shard,
    is_strong_conflict,
    witness_nominated,
)
from .io import atomic_save_npz, atomic_write_json, load_shard, sha256_file, unpack_syndromes, verify_manifest
from .pss import MaskPlan, TStratifiedDemSampler
from .regmix import design_candidates, fit_gaussian_kernel, select_regmix_quota
from .stratified import (
    ConditionalBernoulli,
    FixedKDemSampler,
    allocate_quota_counts,
    sample_natural_dem,
    sample_stratified_block,
)

try:
    from .model import AdaptedCNN, DetectorCNN, ResidualBlock3D, build_decoder, count_parameters
    from .train import cosine_warmup_lr, focal_bce_loss, train_decoder
except ImportError:  # torch is optional when using data generation / ILP cleaning only
    pass

__all__ = [
    "SCENES",
    "DemLayout",
    "SceneSpec",
    "build_mwpm_matcher",
    "circuit_to_layout",
    "detector_geometry",
    "load_custom_circuit",
    "load_scene_circuit",
    "load_scene_layout",
    "load_scene_quota",
    "make_circuit",
    "GAP",
    "STATUS_NOT_NOMINATED",
    "STATUS_CERTIFIED_CLEAN",
    "STATUS_CERTIFIED_CONFLICT",
    "STATUS_UNVERIFIED",
    "OwnClassBoundVerifier",
    "WitnessBpOsd0Screener",
    "generate_ilp_cleaned_shard",
    "is_strong_conflict",
    "witness_nominated",
    "atomic_save_npz",
    "atomic_write_json",
    "load_shard",
    "sha256_file",
    "unpack_syndromes",
    "verify_manifest",
    "ResidualBlock3D",
    "DetectorCNN",
    "AdaptedCNN",
    "build_decoder",
    "count_parameters",
    "MaskPlan",
    "TStratifiedDemSampler",
    "design_candidates",
    "fit_gaussian_kernel",
    "select_regmix_quota",
    "ConditionalBernoulli",
    "FixedKDemSampler",
    "allocate_quota_counts",
    "sample_natural_dem",
    "sample_stratified_block",
    "cosine_warmup_lr",
    "focal_bce_loss",
    "train_decoder",
    "evaluate_neural_decoder",
    "evaluate_mwpm",
    "paired_ler_ci",
]
