"""Example: Evaluate a released 100k checkpoint on a locked test .npz file."""
from __future__ import annotations

import argparse
import json

import torch

from qec_stratified_training import SCENES, build_decoder, evaluate_neural_decoder, load_shard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, choices=sorted(SCENES))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-npz", required=True)
    parser.add_argument("--max-shots", type=int, default=None)
    args = parser.parse_args()

    spec = SCENES[args.scene]
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_decoder(spec.name, head_activation=ckpt.get("head_activation", "gelu")).to(dev)
    net.load_state_dict(state, strict=True)

    data = load_shard(args.test_npz)
    res = evaluate_neural_decoder(
        net, data["x"], data["y"], data["k"],
        num_detectors=spec.num_detectors, max_shots=args.max_shots, device=dev,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
