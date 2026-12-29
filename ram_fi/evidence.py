"""Integrity checks for a self-contained forensic report directory.

Keep the returned digest separate from the bundle. Hashes alone cannot establish
who created a report or whether a classifier's conclusion is correct.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path: Path) -> dict[str, Any]:
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ino,
    ):
        raise ValueError("File changed during hashing")
    return {"bytes": before.st_size, "sha256": digest}


def encode(data: Any) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def write_json(path: Path, data: Any) -> None:
    payload = encode(data)
    with path.open("xb") as stream:
        stream.write(payload)


def inventory(root: Path) -> dict[str, Any]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a real directory")
    files = {}

    def fail(error: OSError) -> None:
        raise error

    for directory, dirs, names in os.walk(root, onerror=fail):
        for name in dirs + names:
            item = Path(directory) / name
            if item.is_symlink():
                raise ValueError("Links are not allowed in evidence")
            if name in dirs:
                continue
            if not item.is_file():
                raise ValueError("Expected a regular file")
            relative = item.relative_to(root).as_posix()
            if relative != MANIFEST:
                files[relative] = describe(item)
    if not files:
        raise ValueError("Empty evidence bundle")
    return files


def seal(root: Path, source: dict[str, Any]) -> str:
    """Call once after all files have been closed. Never overwrite an old seal."""
    manifest = {"format": "RAM-FI/1", "source": source, "files": inventory(root)}
    path = root / MANIFEST
    write_json(path, manifest)
    return sha256(path)


def verify(root: Path, expected_digest: str, source: Path | None = None) -> None:
    if root.is_symlink() or (root / MANIFEST).is_symlink():
        raise ValueError("Links are not allowed in evidence")
    raw = (root / MANIFEST).read_bytes()
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), expected_digest):
        raise ValueError("Manifest digest mismatch")
    record = json.loads(raw)
    if record["format"] != "RAM-FI/1" or inventory(root) != record["files"]:
        raise ValueError("Evidence files differ from the sealed inventory")
    if source is not None and describe(source) != record["source"]:
        raise ValueError("Source media mismatch")
