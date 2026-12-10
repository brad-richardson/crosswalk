"""Download a pinned data snapshot from the public bucket and check every file's hash.

Usage: uv run python scripts/fetch_snapshot.py S1 [--dest data/snapshots/S1] [--base URL]

The file list and hashes come from the snapshot's manifest in git (labels/snapshots/<id>.json).
Some city files are withheld from the bucket until their licences are reviewed; they are
reported as missing, and `crosswalk backfill --snapshot` needs them put back by hand (from
the source, at the version the manifest's sha256 names) before it can use those datasets.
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


def _download(url: str, dest: Path) -> str:
    """Stream url to dest and return its sha256."""
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "crosswalk-fetch-snapshot"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=600) as response, tmp.open("wb") as out:
        for block in iter(lambda: response.read(1 << 20), b""):
            digest.update(block)
            out.write(block)
    tmp.replace(dest)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshot", help="Snapshot id, e.g. S1")
    parser.add_argument("--dest", type=Path, help="Default: data/snapshots/<id>")
    parser.add_argument("--base", default=BASE, help="Bucket URL holding <id>/<file>")
    args = parser.parse_args()

    manifest_path = ROOT / "labels" / "snapshots" / f"{args.snapshot}.json"
    manifest = json.loads(manifest_path.read_text())
    dest = args.dest or ROOT / "data" / "snapshots" / args.snapshot
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(manifest_path.read_text())

    missing, bad = [], []
    for name, info in sorted(manifest["files"].items()):
        target = dest / name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == info["sha256"]:
            continue
        try:
            got = _download(f"{args.base}/{args.snapshot}/{name}", target)
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                missing.append(name)
                continue
            raise
        if got != info["sha256"]:
            bad.append(name)
            target.unlink()
        else:
            print(f"ok  {name}")

    if missing:
        print(f"\nNot in the bucket ({len(missing)}), withheld pending licence review:")
        print("\n".join(f"  {name}" for name in missing))
    if bad:
        print(f"\nHash mismatch, deleted ({len(bad)}):")
        print("\n".join(f"  {name}" for name in bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
