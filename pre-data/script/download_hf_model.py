"""Download a public Hugging Face model snapshot with HTTP resume support.

This is intentionally independent from huggingface_hub's HEAD/ETag contract so
that standards-compatible mirrors can be used in restricted demo environments.
Files are accepted only after their repository-declared byte size matches.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import quote

import requests


MODEL_FILE_SUFFIXES = {
    ".json",
    ".model",
    ".safetensors",
    ".txt",
    ".jinja",
}


def repository_files(endpoint: str, repo_id: str) -> list[dict]:
    url = f"{endpoint.rstrip('/')}/api/models/{repo_id}?blobs=true"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    siblings = response.json().get("siblings", [])
    return [
        item
        for item in siblings
        if Path(str(item.get("rfilename", ""))).suffix in MODEL_FILE_SUFFIXES
    ]


def download_file(
    *,
    endpoint: str,
    repo_id: str,
    filename: str,
    expected_size: int,
    output_dir: Path,
) -> None:
    target = output_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == expected_size:
        print(f"[skip] {filename} ({expected_size} bytes)")
        return

    partial = target.with_suffix(target.suffix + ".part")
    downloaded = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
    url = (
        f"{endpoint.rstrip('/')}/{repo_id}/resolve/main/"
        f"{quote(filename, safe='/')}?download=true"
    )
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        append = downloaded > 0 and response.status_code == 206
        if not append:
            downloaded = 0
        mode = "ab" if append else "wb"
        next_report = downloaded + 64 * 1024 * 1024
        with partial.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report or downloaded == expected_size:
                    percent = downloaded / expected_size * 100 if expected_size else 0
                    print(
                        f"[download] {filename}: "
                        f"{downloaded / 1024**2:.1f} MiB / "
                        f"{expected_size / 1024**2:.1f} MiB ({percent:.1f}%)",
                        flush=True,
                    )
                    next_report = downloaded + 64 * 1024 * 1024

    actual_size = partial.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"{filename} size mismatch: expected {expected_size}, got {actual_size}"
        )
    partial.replace(target)
    print(f"[complete] {filename}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = repository_files(args.endpoint, args.repo_id)
    if not files:
        raise RuntimeError(f"No model files found for {args.repo_id}")
    print(f"Downloading {len(files)} files for {args.repo_id} -> {args.output_dir}")
    for item in files:
        download_file(
            endpoint=args.endpoint,
            repo_id=args.repo_id,
            filename=str(item["rfilename"]),
            expected_size=int(item.get("size") or 0),
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
