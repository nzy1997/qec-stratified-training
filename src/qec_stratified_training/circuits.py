"""Circuit and detector error model (DEM) construction for built-in and custom QEC scenes."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pymatching
import scipy.sparse as sp
import stim


@dataclass(frozen=True)
class SceneSpec:
    """Declarative specification for a paper benchmark scene."""

    name: str
    family: str
    distance: int
    rounds: int
    target_p: float
    flatten_loops: bool
    num_detectors: int
    num_mechanisms: int
    quota_levels: int
    quota_file: str
    test_shots: int
    test_seed: int
    test_sha256: str
    reference_decoder: str
    description: str


SCENES: dict[str, SceneSpec] = {
    "surface_d5_p001": SceneSpec(
        name="surface_d5_p001",
        family="surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        target_p=0.001,
        flatten_loops=False,
        num_detectors=120,
        num_mechanisms=1677,
        quota_levels=14,
        quota_file="surface_d5_p001.json",
        test_shots=20_000_000,
        test_seed=6031372771800969277,
        test_sha256="c16f65cdbad21cf072753b7c86d3c322d535a2e00c3bca170cb529331e734e89",
        reference_decoder="mwpm",
        description="Rotated surface code (d=5, r=5, Z memory) at target physical noise p=0.001.",
    ),
    "surface_d5_p005": SceneSpec(
        name="surface_d5_p005",
        family="surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        target_p=0.005,
        flatten_loops=False,
        num_detectors=120,
        num_mechanisms=1677,
        quota_levels=20,
        quota_file="surface_d5_p005.json",
        test_shots=20_000_000,
        test_seed=5095549475218888943,
        test_sha256="06c30b07857f44d918e96c39e8b7009e6618da40d841bd0a43e37885c803ebbe",
        reference_decoder="mwpm",
        description="Rotated surface code (d=5, r=5, Z memory) at target physical noise p=0.005.",
    ),
    "color_d7_p001": SceneSpec(
        name="color_d7_p001",
        family="color_code:memory_xyz",
        distance=7,
        rounds=7,
        target_p=0.001,
        flatten_loops=False,
        num_detectors=126,
        num_mechanisms=3651,
        quota_levels=25,
        quota_file="color_d7_p001.json",
        test_shots=20_000_000,
        test_seed=8708007713372693055,
        test_sha256="402fcb45e58157d2c2789465803c23f6c5abc1e933ec1abd61d8111383046058",
        reference_decoder="none",
        description="Color code (d=7, r=7, XYZ memory) at target physical noise p=0.001.",
    ),
    "surface_d7_p002": SceneSpec(
        name="surface_d7_p002",
        family="surface_code:rotated_memory_z",
        distance=7,
        rounds=7,
        target_p=0.002,
        flatten_loops=True,
        num_detectors=336,
        num_mechanisms=5471,
        quota_levels=26,
        quota_file="surface_d7_p002.json",
        test_shots=10_000_000,
        test_seed=20261210702,
        test_sha256="25b528d2b1d77b75f09cffdf3dd4485937092dd534f11243c2e6db1586a29063",
        reference_decoder="mwpm",
        description="Rotated surface code (d=7, r=7, Z memory) at target physical noise p=0.002.",
    ),
}


@dataclass
class DemLayout:
    """Unsplit independent-Bernoulli detector error model parsed into sparse matrices."""

    dem: stim.DetectorErrorModel
    h: sp.csc_matrix
    l: sp.csc_matrix
    probabilities: np.ndarray
    signatures: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

    @classmethod
    def parse(cls, dem: stim.DetectorErrorModel) -> "DemLayout":
        if dem.num_observables != 1:
            raise ValueError("DemLayout requires exactly one logical observable")
        signatures: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        probabilities: list[float] = []
        row: list[int] = []
        col: list[int] = []
        logical_col: list[int] = []

        for instruction in dem.flattened():
            if instruction.type != "error":
                continue
            p = float(instruction.args_copy()[0])
            if not 0.0 < p < 0.5:
                raise ValueError(f"Unsupported DEM mechanism probability: {p}")
            ds: set[int] = set()
            ls: set[int] = set()
            for target in instruction.targets_copy():
                if target.is_relative_detector_id():
                    ds.symmetric_difference_update([target.val])
                elif target.is_logical_observable_id() and target.val == 0:
                    ls.symmetric_difference_update([target.val])
                else:
                    raise ValueError("Unsplit DEM required (pass decompose_errors=False)")
            signature = (tuple(sorted(ds)), tuple(sorted(ls)))
            if signature in seen:
                raise ValueError("Ambiguous duplicate DEM mechanisms; enable flatten_loops=True")
            j = len(signatures)
            seen.add(signature)
            signatures.append(signature)
            probabilities.append(p)
            row.extend(sorted(ds))
            col.extend([j] * len(ds))
            if ls:
                logical_col.append(j)

        n = len(signatures)
        if not n:
            raise ValueError("Empty detector error model")
        h = sp.csc_matrix(
            (np.ones(len(row), dtype=np.uint8), (row, col)),
            shape=(dem.num_detectors, n),
            dtype=np.uint8,
        )
        l = sp.csc_matrix(
            (np.ones(len(logical_col), dtype=np.uint8), (np.zeros(len(logical_col), dtype=int), logical_col)),
            shape=(1, n),
            dtype=np.uint8,
        )
        return cls(dem, h, l, np.asarray(probabilities, dtype=np.float64), tuple(signatures))

    @property
    def num_detectors(self) -> int:
        return int(self.h.shape[0])

    @property
    def num_mechanisms(self) -> int:
        return int(self.h.shape[1])

    @property
    def packed_bytes(self) -> int:
        return (self.num_detectors + 7) // 8

    @property
    def costs(self) -> np.ndarray:
        """Relative negative log-likelihood weight ln((1 - r_j) / r_j) per mechanism."""
        return np.log((1.0 - self.probabilities) / self.probabilities)


def make_circuit(family: str, distance: int, rounds: int, noise: float) -> stim.Circuit:
    """Build a standard circuit-level depolarizing + measurement/reset noise Stim circuit."""
    if family not in ("surface_code:rotated_memory_z", "color_code:memory_xyz"):
        raise ValueError(f"Unsupported built-in circuit family: {family}")
    return stim.Circuit.generated(
        family,
        distance=int(distance),
        rounds=int(rounds),
        after_clifford_depolarization=float(noise),
        before_round_data_depolarization=float(noise),
        before_measure_flip_probability=float(noise),
        after_reset_flip_probability=float(noise),
    )


def circuit_to_layout(circuit: stim.Circuit, *, flatten_loops: bool = False) -> DemLayout:
    """Extract an unsplit independent-Bernoulli DEM layout from any Stim circuit."""
    dem = circuit.detector_error_model(
        decompose_errors=False,
        approximate_disjoint_errors=False,
        flatten_loops=flatten_loops,
    )
    return DemLayout.parse(dem)


def load_scene_circuit(scene_name: str, *, noise: float | None = None) -> stim.Circuit:
    if scene_name not in SCENES:
        raise KeyError(f"Unknown scene {scene_name!r}; choose from {sorted(SCENES)}")
    spec = SCENES[scene_name]
    p = spec.target_p if noise is None else float(noise)
    return make_circuit(spec.family, spec.distance, spec.rounds, p)


def load_scene_layout(scene_name: str, *, noise: float | None = None) -> DemLayout:
    spec = SCENES[scene_name]
    circ = load_scene_circuit(scene_name, noise=noise)
    layout = circuit_to_layout(circ, flatten_loops=spec.flatten_loops)
    if noise is None:
        if layout.num_detectors != spec.num_detectors or layout.num_mechanisms != spec.num_mechanisms:
            raise RuntimeError(
                f"Scene {scene_name} DEM mismatch: got ({layout.num_detectors}, {layout.num_mechanisms}), "
                f"expected ({spec.num_detectors}, {spec.num_mechanisms})"
            )
    return layout


def load_custom_circuit(stim_path: str | Path, *, flatten_loops: bool = True) -> tuple[stim.Circuit, DemLayout]:
    """Load an arbitrary external .stim circuit file and parse its unsplit DEM."""
    circuit = stim.Circuit.from_file(str(stim_path))
    layout = circuit_to_layout(circuit, flatten_loops=flatten_loops)
    return circuit, layout


def build_mwpm_matcher(circuit: stim.Circuit) -> pymatching.Matching:
    """Build a decomposed-DEM PyMatching MWPM decoder for graphlike codes (e.g. surface codes)."""
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem)


def quota_config_path(scene_name: str) -> Path:
    spec = SCENES[scene_name]
    return Path(__file__).resolve().parent / "configs" / "quotas" / spec.quota_file


def load_scene_quota(scene_name: str) -> dict[str, Any]:
    path = quota_config_path(scene_name)
    data = json.loads(path.read_text(encoding="utf-8"))
    weights = np.asarray(data["weights"], dtype=np.float64)
    if not np.isclose(weights.sum(), 1.0, atol=1e-9):
        raise ValueError(f"Quota weights in {path} do not sum to 1 (sum={weights.sum()})")
    return data


def detector_geometry(family: str, distance: int, rounds: int, noise: float = 0.001) -> dict[str, Any]:
    """Build the injective 3D spatiotemporal grid embedding used by the 3D-CNN decoder.

    - Surface codes: 2 event types (circuit X/Z ancilla stabilizer types).
    - Color codes: 3 event types (temporal phase modulo 3).
    """
    circuit = make_circuit(family, distance, rounds, noise)
    coords = np.array(
        [circuit.get_detector_coordinates()[i] for i in range(circuit.num_detectors)],
        dtype=np.float64,
    )
    axes = [np.unique(coords[:, j]) for j in range(3)]
    for axis in axes:
        if len(axis) > 2 and not np.allclose(np.diff(axis), np.diff(axis)[0]):
            raise ValueError("Non-affine detector coordinates require an explicit coordinate adapter")
    xyz = np.column_stack([np.searchsorted(axis, coords[:, j]) for j, axis in enumerate(axes)])
    if len(np.unique(xyz, axis=0)) != len(coords):
        raise ValueError("Colliding detector grid coordinates")

    if family.startswith("surface_code:"):
        first_h = next(inst for inst in circuit.flattened() if inst.name == "H")
        x_ancillas = {t.value for t in first_h.targets_copy()}
        kinds = {
            tuple(xy): int(q not in x_ancillas)
            for q, xy in circuit.get_final_qubit_coordinates().items()
        }
        kind = np.array([kinds[tuple(c[:2])] for c in coords], dtype=np.int64)
        types = 2
        semantics = "circuit X/Z ancilla types"
    else:
        if not np.all(coords[:, 2] == np.rint(coords[:, 2])):
            raise ValueError("Color-code temporal phase requires integer time coordinates")
        kind = coords[:, 2].astype(np.int64) % 3
        types = 3
        semantics = "temporal phase modulo 3"

    shape = tuple(int(len(a)) for a in axes[::-1])  # (T, Y, X)
    return {
        "xyz": xyz,
        "kind": kind,
        "shape": shape,
        "types": types,
        "coordinates": coords,
        "event_semantics": semantics,
    }
