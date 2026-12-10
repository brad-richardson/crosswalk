"""Download a pinned data snapshot from the public bucket and check every file's hash.

Usage: uv run python scripts/fetch_snapshot.py S1 [--dest data/snapshots/S1] [--base URL]

The file list and hashes come from the snapshot's manifest in git (labels/snapshots/<id>.json).
Some city files are withheld from the bucket because their licences don't allow publishing. The script
reports them and exits with status 2: `crosswalk snapshot verify`, `snapshot migrate` and
`backfill --snapshot` check every file in the manifest, so they refuse the snapshot until each
withheld file is put back by hand, at the version the manifest's sha256 names.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshot", help="Snapshot id, e.g. S1")
    parser.add_argument("--dest", type=Path, help="Default: data/snapshots/<id>")
    parser.add_argument("--base", default=BASE, help="Bucket URL holding <id>/<file>")
    args = parser.parse_args()

    manifest_path = ROOT / "labels" / "snapshots" / f"{args.snapshot}.json"
    if not manifest_path.exists():
        known = sorted(p.stem for p in manifest_path.parent.glob("*.json"))
        print(f"No manifest for {args.snapshot}; known snapshots: {', '.join(known)}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    dest = args.dest or ROOT / "data" / "snapshots" / args.snapshot
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(manifest_path.read_text())

    missing, bad = [], []
    for name, info in sorted(manifest["files"].items()):
        target = dest / name
        if target.exists() and _sha256(target) == info["sha256"]:
            continue
        try:
            got = _download(f"{args.base}/{args.snapshot}/{name}", target)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            if target.exists():
                bad.append(f"{name} (withheld from the bucket; the local copy has the wrong hash)")
            else:
                missing.append(name)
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
        print(f"\nNot in the bucket ({len(missing)}), withheld for licence reasons:")
        print("\n".join(f"  {name}" for name in missing))
        print(
            "\nThe snapshot can't be used until these are put back: `snapshot verify`, "
            "`snapshot migrate` and `backfill --snapshot` check every file in the manifest."
        )
    if bad:
        return 1
    return 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
