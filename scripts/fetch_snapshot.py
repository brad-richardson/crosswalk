"""Download a pinned data snapshot from the public bucket and check every file's hash.

Usage: uv run python scripts/fetch_snapshot.py S2 [--dest data/snapshots/S2] [--base URL]

The file list and hashes come from the snapshot's manifest in git (labels/snapshots/<id>.json).
S2 is the public subset of S1. It uses the same files and a separate manifest and destination.
Historical snapshots include withheld city files. The script reports missing files and exits
with status 2. Snapshot verification, migration and backfill require the full manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://pub-1960acc8b68148ac82da2fd033be804f.r2.dev/snapshots"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> str:
    """Stream url to dest and return its sha256. Leaves no partial file behind."""
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "crosswalk-fetch-snapshot"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=600) as response, tmp.open("wb") as out:
            for block in iter(lambda: response.read(1 << 20), b""):
                digest.update(block)
                out.write(block)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return digest.hexdigest()


def main(root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshot", help="Snapshot id, e.g. S2")
    parser.add_argument("--dest", type=Path, help="Default: data/snapshots/<id>")
    parser.add_argument("--base", default=BASE, help="Bucket URL holding <id>/<file> (S2 uses S1/)")
    args = parser.parse_args()

    manifest_path = root / "labels" / "snapshots" / f"{args.snapshot}.json"
    if not manifest_path.exists():
        known = sorted(p.stem for p in manifest_path.parent.glob("*.json"))
        print(f"No manifest for {args.snapshot}; known snapshots: {', '.join(known)}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    # Only the storage prefix is shared. S2 never reads the historical manifest.
    prefix = "S1" if args.snapshot == "S2" else args.snapshot
    dest = args.dest or root / "data" / "snapshots" / args.snapshot
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(manifest_path.read_text())

    missing, bad = [], []
    for name, info in sorted(manifest["files"].items()):
        target = dest / name
        if target.exists() and _sha256(target) == info["sha256"]:
            continue
        try:
            got = _download(f"{args.base}/{prefix}/{name}", target)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            if target.exists():
                bad.append(f"{prefix}/{name} missing from bucket and local hash incorrect")
            else:
                missing.append(f"{prefix}/{name}")
            continue
        if got != info["sha256"]:
            bad.append(f"{name} (downloaded copy deleted)")
            target.unlink()
        else:
            print(f"ok  {name}")

    if bad:
        print(f"\nHash mismatch ({len(bad)}):")
        print("\n".join(f"  {name}" for name in bad))
    if missing:
        print(f"\nMissing from bucket ({len(missing)}):")
        print("\n".join(f"  {name}" for name in missing))
        print(
            "\nAn incomplete snapshot cannot be used. `snapshot verify`, "
            "`snapshot migrate` and `backfill --snapshot` check every file in the manifest."
        )
    if bad:
        return 1
    return 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
