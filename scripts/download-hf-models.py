#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shutil
import subprocess
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_FILES = {
    "mlx-community/chatterbox-4bit": [
        "*.json",
        "*.safetensors",
        "*.wav",
    ],
    "mlx-community/OmniVoice-4bit": [
        "*.json",
        "*.jinja",
        "*.safetensors",
        "audio_tokenizer/*",
    ],
    "mlx-community/Qwen3-ASR-0.6B-8bit": [
        "*.json",
        "*.txt",
        "*.safetensors",
    ],
    "intfloat/multilingual-e5-small": [
        "1_Pooling/config.json",
        "config.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ],
    "speechbrain/spkrec-ecapa-voxceleb": [
        "*.ckpt",
        "*.json",
        "*.txt",
        "*.yaml",
    ],
}


def included(filename: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(filename, pattern) for pattern in patterns)


def repo_directory(root: Path, repo_id: str) -> Path:
    return root / repo_id.replace("/", "--")


def detect_system_proxy() -> str | None:
    try:
        output = subprocess.check_output(["scutil", "--proxy"], text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    enabled = re.search(r"HTTPSEnable\s*:\s*1", output)
    host = re.search(r"HTTPSProxy\s*:\s*(\S+)", output)
    port = re.search(r"HTTPSPort\s*:\s*(\d+)", output)
    if enabled and host and port:
        return f"http://{host.group(1)}:{port.group(1)}"
    return None


def curl_base(proxy: str | None) -> list[str]:
    command = ["curl", "--http1.1"]
    if proxy:
        command.extend(["--proxy", proxy])
    else:
        command.append("-4")
    return command


def remote_file_info(url: str, proxy: str | None) -> tuple[str, int | None]:
    command = curl_base(proxy) + [
        "-fsSIL",
        "--retry",
        "5",
        "--retry-all-errors",
        "--write-out",
        "\n__ALINGO_EFFECTIVE_URL__%{url_effective}\n",
        url,
    ]
    headers = subprocess.check_output(command, text=True)
    effective = re.search(r"^__ALINGO_EFFECTIVE_URL__(.+)$", headers, re.M)
    linked_sizes = re.findall(r"^x-linked-size:\s*(\d+)\s*$", headers, re.I | re.M)
    content_sizes = re.findall(r"^content-length:\s*(\d+)\s*$", headers, re.I | re.M)
    sizes = linked_sizes or content_sizes
    return (
        effective.group(1).strip() if effective else url,
        int(sizes[-1]) if sizes else None,
    )


def download_file(
    url: str,
    target: Path,
    proxy: str | None,
    workers: int,
    segment_count: int,
) -> None:
    resolved, size = remote_file_info(url, proxy)
    if not size or size < 8 * 1024 * 1024:
        partial = target.with_name(target.name + ".part")
        command = curl_base(proxy) + [
            "-fL",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
            "-C",
            "-",
            url,
            "-o",
            str(partial),
        ]
        subprocess.run(command, check=True)
        if size and partial.stat().st_size != size:
            raise RuntimeError(f"Size mismatch for {target.name}")
        partial.replace(target)
        return

    segment_count = min(
        segment_count,
        max(1, (size + 8 * 1024 * 1024 - 1) // (8 * 1024 * 1024)),
    )
    segment_dir = target.parent / f".{target.name}.segments"
    segment_dir.mkdir(exist_ok=True)
    ranges: list[tuple[int, int, Path]] = []
    segment_size = (size + segment_count - 1) // segment_count
    for index in range(segment_count):
        start = index * segment_size
        end = min(size - 1, start + segment_size - 1)
        ranges.append((start, end, segment_dir / f"{index:03d}.part"))

    def fetch_segment(item: tuple[int, int, Path]) -> None:
        start, end, path = item
        expected = end - start + 1
        if path.is_file() and path.stat().st_size == expected:
            return
        existing = path.stat().st_size if path.is_file() else 0
        if existing > expected:
            path.unlink()
            existing = 0
        range_start = start + existing
        if range_start > end:
            return
        remainder = path.with_name(path.name + ".resume")
        remainder.unlink(missing_ok=True)
        command = curl_base(proxy) + [
            "-fsSL",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "30",
            "--range",
            f"{range_start}-{end}",
            resolved,
            "-o",
            str(remainder),
        ]
        subprocess.run(command, check=True)
        received = remainder.stat().st_size
        if received != end - range_start + 1:
            raise RuntimeError(
                f"Range size mismatch for {target.name}: {range_start}-{end}"
            )
        with path.open("ab") as destination, remainder.open("rb") as source:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        remainder.unlink()
        if path.stat().st_size != expected:
            raise RuntimeError(f"Range size mismatch for {target.name}: {start}-{end}")

    print(
        f"    {size / 1024 / 1024:.1f} MiB in {segment_count} segments "
        f"({workers} active connections)",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=min(workers, segment_count)) as executor:
        list(executor.map(fetch_segment, ranges))
    assembled = target.with_name(target.name + ".assembling")
    with assembled.open("wb") as output:
        for _start, _end, path in ranges:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    if assembled.stat().st_size != size:
        raise RuntimeError(f"Assembled size mismatch for {target.name}")
    assembled.replace(target)
    shutil.rmtree(segment_dir)


def download_repo(
    endpoint: str,
    root: Path,
    repo_id: str,
    proxy: str | None,
    workers: int,
    segment_count: int,
) -> None:
    api = f"{endpoint}/api/models/{repo_id}"
    raw_metadata = subprocess.check_output(
        curl_base(proxy) + ["-fsSL", "--retry", "5", "--retry-all-errors", api]
    )
    metadata = json.loads(raw_metadata)
    patterns = MODEL_FILES[repo_id]
    filenames = [
        item["rfilename"]
        for item in metadata.get("siblings", [])
        if included(item.get("rfilename", ""), patterns)
        and not item.get("rfilename", "").startswith("models--")
    ]
    if not filenames:
        raise RuntimeError(f"No matching files found for {repo_id}")
    destination = repo_directory(root, repo_id)
    print(f"\n[{repo_id}] {len(filenames)} files -> {destination}", flush=True)
    for filename in filenames:
        target = destination / filename
        if target.is_file() and target.stat().st_size > 0:
            print(f"  ready {filename}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = "/".join(urllib.parse.quote(part) for part in filename.split("/"))
        url = f"{endpoint}/{repo_id}/resolve/main/{encoded}?download=true"
        print(f"  fetch {filename}", flush=True)
        download_file(url, target, proxy, workers, segment_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Alingo's pinned local models")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--segments", type=int, default=16)
    parser.add_argument("models", nargs="*", metavar="MODEL_ID")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    proxy = args.proxy or detect_system_proxy()
    if proxy:
        print(f"Using HTTPS proxy {proxy}", flush=True)
    selected = args.models or list(MODEL_FILES)
    for repo_id in selected:
        if repo_id not in MODEL_FILES:
            parser.error(f"unsupported model: {repo_id}")
        download_repo(
            args.endpoint.rstrip("/"),
            args.root,
            repo_id,
            proxy,
            args.workers,
            args.segments,
        )


if __name__ == "__main__":
    main()
