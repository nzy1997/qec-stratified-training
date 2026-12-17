"""3D residual convolutional neural decoder architecture used across all paper scenes.

Parameter counts (matching Section 2.4 of the paper):
  - Surface code d=5, r=5 : 7 x 6 x 6 x 6 input ->   670,593 parameters
  - Color code   d=7, r=7 : 9 x 7 x 9 x 6 input -> 1,004,097 parameters
  - Surface code d=7, r=7 : 7 x 8 x 8 x 8 input -> 1,276,801 parameters
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .circuits import SCENES, detector_geometry, make_circuit


class ResidualBlock3D(nn.Module):
    """Two-layer 3D convolution residual block with 8-group GroupNorm and GELU."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.gelu(x + self.net(x))


def _head_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Unsupported head_activation {name!r}; choose 'gelu' or 'leaky_relu'")


class DetectorCNN(nn.Module):
    """Exact historical distance-5 rotated surface-code 3D-CNN architecture (670,593 params)."""

    def __init__(self, *, head_activation: str = "gelu") -> None:
        super().__init__()
        c = make_circuit("surface_code:rotated_memory_z", 5, 5, 0.001)
        coords = c.get_detector_coordinates()
        qubit_coords = c.get_final_qubit_coordinates()
        first_h = next(inst for inst in c.flattened() if inst.name == "H")
        x_ancillas = {t.value for t in first_h.targets_copy()}
        kind_by_xy = {tuple(map(int, xy)): int(q in x_ancillas) for q, xy in qubit_coords.items()}

        positions = np.zeros((c.num_detectors, 3), dtype=np.float32)
        kinds = np.zeros(c.num_detectors, dtype=np.int64)
        for idx in range(c.num_detectors):
            x, y, t = coords[idx]
            positions[idx] = (x / 10.0, y / 10.0, t / 5.0)
            kinds[idx] = kind_by_xy[(int(x), int(y))]

        grid = np.rint(positions * 5.0).astype(np.int64)
        if np.any(grid < 0) or np.any(grid > 5) or len(grid) != 120:
            raise ValueError("Unexpected d=5 surface-code CNN coordinates")
        if len(set(map(tuple, grid))) != len(grid):
            raise ValueError("Duplicate d=5 detector grid coordinates")

        self.register_buffer("t", torch.as_tensor(grid[:, 2]))
        self.register_buffer("y", torch.as_tensor(grid[:, 1]))
        self.register_buffer("x", torch.as_tensor(grid[:, 0]))
        self.register_buffer("kind", torch.as_tensor(1 - kinds))

        fixed = torch.zeros(1, 5, 6, 6, 6)
        fixed[0, 1, self.t, self.y, self.x] = torch.as_tensor(kinds == 1, dtype=torch.float32)
        fixed[0, 2, self.t, self.y, self.x] = torch.as_tensor(kinds == 0, dtype=torch.float32)
        axis = torch.linspace(-1.0, 1.0, 6)
        fixed[0, 3] = axis[:, None, None]
        fixed[0, 4] = axis[None, :, None]
        fixed[0, 0] = axis[None, None, :]
        self.register_buffer("fixed", fixed)

        self.stem = nn.Sequential(nn.Conv3d(7, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.blocks = nn.Sequential(*(ResidualBlock3D(32) for _ in range(4)))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 6 ** 3, 64),
            _head_activation(head_activation),
            nn.Linear(64, 1),
        )

    def forward(self, detector: torch.Tensor) -> torch.Tensor:
        b = detector.shape[0]
        events = torch.zeros((b, 2, 6, 6, 6), dtype=torch.float32, device=detector.device)
        events[:, self.kind, self.t, self.y, self.x] = detector.float()
        inp = torch.cat((events, self.fixed.expand(b, -1, -1, -1, -1)), dim=1)
        return self.head(self.blocks(self.stem(inp))).reshape(-1)


class AdaptedCNN(nn.Module):
    """General spatiotemporal 3D-CNN for rotated surface codes (d=7) and color codes (d=7)."""

    def __init__(
        self,
        family: str,
        distance: int,
        rounds: int,
        *,
        head_activation: str = "gelu",
    ) -> None:
        super().__init__()
        g = detector_geometry(family, distance, rounds)
        self.shape = g["shape"]
        self.types = int(g["types"])
        for name, values in zip(("x", "y", "t"), g["xyz"].T):
            self.register_buffer(name, torch.as_tensor(values, dtype=torch.int64))
        self.register_buffer("kind", torch.as_tensor(g["kind"], dtype=torch.int64))

        fixed = torch.zeros(1, self.types + 3, *self.shape)
        fixed[0, self.kind, self.t, self.y, self.x] = 1.0
        for channel, axis in enumerate(range(3)):
            view = [1, 1, 1]
            view[axis] = self.shape[axis]
            fixed[0, self.types + channel] = torch.linspace(-1.0, 1.0, self.shape[axis]).reshape(view)
        self.register_buffer("fixed", fixed)

        in_channels = 2 * self.types + 3
        self.stem = nn.Sequential(nn.Conv3d(in_channels, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.blocks = nn.Sequential(*(ResidualBlock3D(32) for _ in range(4)))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * int(np.prod(self.shape)), 64),
            _head_activation(head_activation),
            nn.Linear(64, 1),
        )

    def embed(self, detector: torch.Tensor) -> torch.Tensor:
        events = torch.zeros((len(detector), self.types, *self.shape), dtype=torch.float32, device=detector.device)
        events[:, self.kind, self.t, self.y, self.x] = detector.float()
        return events

    def forward(self, detector: torch.Tensor) -> torch.Tensor:
        events = self.embed(detector)
        inp = torch.cat((events, self.fixed.expand(len(detector), -1, -1, -1, -1)), dim=1)
        return self.head(self.blocks(self.stem(inp))).reshape(-1)


def build_decoder(
    scene_name: str,
    *,
    head_activation: str = "gelu",
    seed: int | None = None,
) -> nn.Module:
    """Instantiate the exact paper 3D-CNN architecture for a built-in scene."""
    if seed is not None:
        torch.manual_seed(int(seed))
    spec = SCENES[scene_name]
    if spec.family == "surface_code:rotated_memory_z" and spec.distance == 5 and spec.rounds == 5:
        return DetectorCNN(head_activation=head_activation)
    return AdaptedCNN(spec.family, spec.distance, spec.rounds, head_activation=head_activation)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
