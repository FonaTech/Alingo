#!/usr/bin/env python3
"""Export the upstream Conv-TasNet Libri3Mix checkpoint for local meeting inference."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from asteroid.models import ConvTasNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checksum = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checksum != "d6d512bf70fde36d2bcce4fc9873d823f4db278b95fee7107862141d9eaf75a9":
        raise ValueError("Unexpected Conv-TasNet source checkpoint")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = ConvTasNet.from_pretrained(weights).eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 48000),
        str(args.output),
        input_names=["mixture"],
        output_names=["sources"],
        dynamic_axes={"mixture": {1: "samples"}, "sources": {2: "samples"}},
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    main()
