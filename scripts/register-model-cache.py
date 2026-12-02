#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def link_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(source.resolve())


def register_repo(
    cache: Path, repo_id: str, revision: str, source: Path, filenames: list[str]
) -> None:
    repo = cache / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo / "snapshots" / revision
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(revision, encoding="ascii")
    for filename in filenames:
        local = source / filename
        if not local.is_file():
            raise FileNotFoundError(f"Missing cache source: {local}")
        link_file(local, snapshot / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Register Alingo models in its offline HF cache")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    data = args.data_dir.resolve()
    models = data / "models" / "huggingface"
    cache = data / "models" / "huggingface-cache" / "hub"

    s3 = models / "mlx-community--S3TokenizerV2"
    if (s3 / ".alingo-complete").is_file():
        register_repo(
            cache,
            "mlx-community/S3TokenizerV2",
            "e0c9886f0e1c35ae85b1f27277416fb19fc72bec",
            s3,
            ["config.json", "model.safetensors"],
        )

    chatterbox = models / "mlx-community--chatterbox-4bit"
    if (chatterbox / ".alingo-complete").is_file():
        # MTLTokenizer also requests Cangjie with the model directory as cache_dir.
        for destination in (cache, chatterbox):
            register_repo(
                destination,
                "ResembleAI/chatterbox",
                "05e904af2b5c7f8e482687a9d7336c5c824467d9",
                chatterbox,
                ["Cangjie5_TC.json"],
            )


if __name__ == "__main__":
    main()
