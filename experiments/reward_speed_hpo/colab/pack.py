"""Pack the study tree on the Colab host: size breakdown, tarball, chunks, sums.

Nothing is dropped or curated: every file under the run root goes into the
tarball. The script first reports the total size and the per-category
breakdown, then writes ``artefacts.tar.gz``, splits it into fixed-size chunks
and writes both the per-chunk and the whole-archive sha256 so the download can
be verified end to end.

Usage (on the host):
    ``python colab/pack.py [run_root] [chunk_mb]``

Outputs, all under ``/content``:
    ``manifest.json``          counts and sizes (written before packing)
    ``artefacts.tar.gz``       the whole tree, uncompressed paths preserved
    ``artefacts.part-NN``      fixed-size chunks
    ``artefacts.sha256``       ``<sha>  artefacts.tar.gz`` and one line per part
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/content/runs/reward_speed_hpo")
OUT = Path("/content")


def _walk(root: Path) -> list[Path]:
    """Return every regular file under ``root``.

    Args:
        root: Directory to walk.

    Returns:
        Sorted file paths.
    """
    return sorted(p for p in root.rglob("*") if p.is_file())


def _category(path: Path) -> str:
    """Classify a file for the size breakdown.

    Args:
        path: File inside the run tree.

    Returns:
        One of ``telemetry_parquet``, ``checkpoint``, ``study_db``,
        ``eval_record``, ``events``, ``log``, ``telemetry_other``, ``other``.
    """
    name = path.name
    if name.endswith(".parquet"):
        return "telemetry_parquet"
    if name.startswith("model") and name.endswith(".pt"):
        return "checkpoint"
    if name == "study.db" or name.endswith(".db"):
        return "study_db"
    if name == "eval_record.json":
        return "eval_record"
    if "tfevents" in name:
        return "events"
    if name.endswith(".log") or name.endswith(".jsonl"):
        return "log"
    if path.parent.name == "telemetry":
        return "telemetry_other"
    return "other"


def manifest(root: Path) -> dict:
    """Summarise the run tree: counts, bytes and the per-category breakdown.

    Args:
        root: Study root to measure.

    Returns:
        A JSON-serialisable manifest.
    """
    files = _walk(root)
    by_cat: dict[str, dict[str, int]] = {}
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        cat = _category(path)
        entry = by_cat.setdefault(cat, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += size
    return {
        "root": str(root),
        "files": len(files),
        "bytes": total,
        "gb": round(total / 1e9, 2),
        "by_category": dict(sorted(by_cat.items())),
        "counts": {
            "eval_record.json": sum(1 for p in files if p.name == "eval_record.json"),
            "parquet": sum(1 for p in files if p.suffix == ".parquet"),
            "model_pt": sum(1 for p in files if p.name.startswith("model")
                            and p.suffix == ".pt"),
            "study_db": sum(1 for p in files if p.name == "study.db"),
        },
    }


def _sha256(path: Path, chunk: int = 8 << 20) -> str:
    """Return the hex sha256 of a file, read in blocks.

    Args:
        path: File to hash.
        chunk: Read size in bytes.

    Returns:
        Hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Write the manifest, the tarball, its chunks and the checksums.

    Args:
        argv: ``[run_root] [chunk_mb]``.

    Returns:
        0 on success.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]) if argv else DEFAULT_ROOT
    chunk_mb = int(argv[1]) if len(argv) > 1 else 1024
    info = manifest(root)
    (OUT / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))

    tar = OUT / "artefacts.tar.gz"
    subprocess.run(["tar", "-czf", str(tar), "-C", str(root.parent), root.name],
                   check=True)
    print(f"tar {tar} {tar.stat().st_size / 1e9:.2f} GB")
    for old in OUT.glob("artefacts.part-*"):
        old.unlink()
    subprocess.run(["split", "-b", f"{chunk_mb}M", "-d", "-a", "2",
                    str(tar), str(OUT / "artefacts.part-")], check=True)
    parts = sorted(OUT.glob("artefacts.part-*"))
    lines = [f"{_sha256(tar)}  artefacts.tar.gz"]
    for part in parts:
        lines.append(f"{_sha256(part)}  {part.name}")
    (OUT / "artefacts.sha256").write_text("\n".join(lines) + "\n")
    print(f"parts: {len(parts)} x <= {chunk_mb} MB")
    print(f"tar bytes: {tar.stat().st_size}")
    for part in parts:
        print(f"  {part.name} {part.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
