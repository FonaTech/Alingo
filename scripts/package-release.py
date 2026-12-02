#!/usr/bin/env python3
"""Build a source release ZIP without drawing from any local runtime directory."""

from __future__ import annotations

import argparse
import hashlib
import re
import stat
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    ".env.example",
    ".gitignore",
    "Caddyfile",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "NOTICE",
    "README.md",
    "README.zh-CN.md",
    "RELEASE_NOTES.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
    "uv.lock",
    "frontend/index.html",
    "frontend/package.json",
    "frontend/pnpm-lock.yaml",
    "frontend/tsconfig.app.json",
    "frontend/tsconfig.json",
    "frontend/tsconfig.node.json",
    "frontend/vite.config.ts",
    "docs/assets/alingo-room.png",
    "docs/assets/alingo-room-en.png",
    "backend/alingo/services/smart-turn-v3.2-cpu.onnx",
    "backend/alingo/services/smart-turn-LICENSE.txt",
    "backend/alingo/services/turn_endpoint_model.json",
    "backend/alingo/services/turn_endpoint_multilingual.json",
)
SOURCE_TREES = {
    ".github/workflows": {".yml"},
    "backend": {".py"},
    "deploy": {".template"},
    "docs": {".md", ".svg"},
    "frontend/public": {".js"},
    "frontend/src": {".css", ".ts", ".tsx"},
    "models": {".csv", ".json", ".md"},
    "scripts": {".py", ".sh"},
}


def release_files() -> list[Path]:
    paths = {ROOT / name for name in ROOT_FILES}
    for folder, extensions in SOURCE_TREES.items():
        paths.update(
            path
            for path in (ROOT / folder).rglob("*")
            if not any(part.startswith(".") for part in path.relative_to(ROOT / folder).parts)
            and "__pycache__" not in path.parts
            and path.suffix in extensions
            and path.is_file()
        )
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(f"Release file is missing or is not a project file: {path}")
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".release")
    options = parser.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:rc(\d+))?", version)
    if not match:
        raise ValueError(f"Unsupported release version: {version}")
    tag = f"v{match[1]}" + (f"-rc.{match[2]}" if match[2] else "")
    prefix = f"alingo-{tag}"
    options.output.mkdir(parents=True, exist_ok=True)
    archive = options.output / f"{prefix}-source.zip"
    partial = archive.with_suffix(".zip.part")
    try:
        with zipfile.ZipFile(partial, "w") as output:
            for path in release_files():
                member = zipfile.ZipInfo(f"{prefix}/{path.relative_to(ROOT).as_posix()}")
                member.create_system = 3
                mode = 0o755 if path.suffix == ".sh" and path.stat().st_mode & 0o111 else 0o644
                member.external_attr = (stat.S_IFREG | mode) << 16
                output.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    checksum = archive.with_suffix(".zip.sha256")
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive)
    print(checksum)


if __name__ == "__main__":
    main()
