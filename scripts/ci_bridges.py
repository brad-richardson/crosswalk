"""Helpers for the bridge-building workflow (.github/workflows/bridges.yml).

The workflow builds one dataset's bridge table per job on a GitHub runner, as a dry run:
it fetches the target, clips Overture from its public S3 release, runs the factory and
stages the outputs, then uploads them as a workflow artifact. Nothing goes to the bucket.

    plan      Check the requested datasets and resolve the Overture release, once per run.
    snapshot  Download a dataset's normalized target snapshot from the public bucket.
    overture  Clip Overture segments and connectors for the dataset's bbox, plus a buffer.
    stage     Run one command under /usr/bin/time -v and record its wall time and memory.
    collect   Gather the public files into the artifact (geometry only when approved).
    summary   Write the job summary (rows, links, timings, memory, release).

Usage: uv run python scripts/ci_bridges.py <command> --help
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

BUCKET = "https://pub-1960acc8b68148ac82da2fd033be804f.r2.dev"
TARGETS_INDEX = f"{BUCKET}/targets/index.json"

#: Never built here, whatever its YAML says: the held-out region for link-level tests,
#: whose bridge is on hold (see RESERVED_HOLDOUT_DATASETS and its quality_hold).
NEVER_BUILD = frozenset({"nz_christchurch_streets"})

#: Runner images a build may use: GitHub's standard 4-vCPU, 16 GB Linux runners.
RUNNERS = ("ubuntu-latest", "ubuntu-24.04-arm")

_NAME = re.compile(r"^[a-z0-9_]+$")
_RELEASE = re.compile(r"^\d{4}-\d{2}-\d{2}\.\d+$")


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
def refusal(
    name: str, datasets_dir: Path | None = None, licenses: Path | None = None
) -> str | None:
    """Why ``name`` must not be built here, or None when it may be.

    Refuses the reserved datasets, any ``quality_hold`` (whatever its scope: a bridge-only
    hold still holds the bridge), and anything without an approved bridge licence.
    """
    from crosswalk.evaluation.holdout import RESERVED_HOLDOUT_DATASETS
    from crosswalk.factory.licenses import LicenseRegistry
    from crosswalk.factory.publish import _load_dataset_yaml, dataset_quality_hold

    if not _NAME.match(name):
        return "not a dataset name"
    if name in NEVER_BUILD or name in RESERVED_HOLDOUT_DATASETS:
        return "reserved held-out dataset; its bridge is never built"
    if not _load_dataset_yaml(name, datasets_dir):
        return "no datasets/<name>.yaml"
    hold = dataset_quality_hold(name, datasets_dir)
    if hold:
        return f"quality hold: {hold['reason']}"
    decision = LicenseRegistry.load(licenses).decision(name)
    if not decision.approved:
        return f"licence not approved ({decision.reason})"
    return None


#: Factory outputs that carry the target's own geometry or attributes. They go in the public
#: artifact only when the dataset's geometry is approved for redistribution, the same gate
#: the targets/ snapshot passes (publish_targets.py). unmatched.parquet holds target lines
#: with their geometry and names; groups.json holds each target's physical attributes.
GEOMETRY_BEARING = ("unmatched.parquet", "groups.json")
#: Factory outputs with no source data: provenance, counts and the build log.
ALWAYS_COLLECTED = ("manifest.json", "run.log")


def collect(
    name: str,
    release: str,
    factory_root: Path,
    staging_dir: Path,
    timings: Path,
    artifact_dir: Path,
    licenses: Path | None = None,
) -> list[str]:
    """Copy what may be public into ``artifact_dir``; return the files withheld.

    The staging tree is the publisher's own (ID bridge, manifest, indexes); timings are ours.
    """
    from crosswalk.factory.licenses import LicenseRegistry

    artifact_dir.mkdir(parents=True, exist_ok=True)
    if staging_dir.is_dir():
        shutil.copytree(staging_dir, artifact_dir / "staging", dirs_exist_ok=True)
    if timings.is_dir():
        shutil.copytree(timings, artifact_dir / "timings", dirs_exist_ok=True)
    out = factory_root / f"release={release}" / f"dataset={name}"
    (artifact_dir / "factory").mkdir(exist_ok=True)
    geometry_ok = LicenseRegistry.load(licenses).decision(name).geometry_approved
    withheld = []
    for filename in ALWAYS_COLLECTED + GEOMETRY_BEARING:
        source = out / filename
        if not source.is_file():
            continue
        if filename in GEOMETRY_BEARING and not geometry_ok:
            withheld.append(filename)
            continue
        shutil.copy2(source, artifact_dir / "factory" / filename)
    if withheld:
        (artifact_dir / "factory" / "WITHHELD.txt").write_text(
            f"Not in this artifact: {', '.join(withheld)}. They carry {name}'s own geometry or "
            "attributes, and its geometry_status in datasets/licenses.toml is not approved.\n"
        )
    return withheld


def cmd_collect(args: argparse.Namespace) -> int:
    withheld = collect(
        args.dataset,
        args.release,
        args.factory_root,
        args.staging_dir,
        args.timings,
        args.artifact_dir,
    )
    if withheld:
        print(f"::notice::{args.dataset}: geometry not approved; withheld {', '.join(withheld)}")
    return 0


def _targets_index() -> dict:
    with urllib.request.urlopen(_request(TARGETS_INDEX), timeout=60) as response:
        return json.load(response)["datasets"]


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": "crosswalk-ci-bridges"})


def resolve_release(requested: str) -> str:
    requested = requested.strip()
    if requested in ("", "latest"):
        from overturemaps.core import get_latest_release

        requested = get_latest_release()
    if not _RELEASE.match(requested):
        raise SystemExit(f"::error::Overture release {requested!r} is not YYYY-MM-DD.N")
    return requested


def cmd_plan(args: argparse.Namespace) -> int:
    requested = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not requested:
        print("::error::No datasets given")
        return 1
    snapshots = _targets_index() if args.target_source == "snapshot" else None

    chosen: list[str] = []
    refused: list[str] = []
    if requested == ["all"]:
        # Every approved, unheld dataset with a snapshot in the bucket; skips are notices.
        for name in sorted(snapshots if snapshots is not None else _targets_index()):
            reason = refusal(name)
            if reason:
                print(f"::notice::Skipping {name}: {reason}")
            else:
                chosen.append(name)
    else:
        for name in dict.fromkeys(requested):
            reason = refusal(name)
            if reason is None and snapshots is not None and name not in snapshots:
                reason = "no target snapshot in the bucket (use target_source=fetch)"
            if reason:
                refused.append(f"{name}: {reason}")
            else:
                chosen.append(name)
    for line in refused:
        print(f"::error::Refusing {line}")
    if refused or not chosen:
        return 1

    release = resolve_release(args.release)
    print(f"Overture release {release}; datasets: {', '.join(chosen)}")
    if args.github_output:
        with open(args.github_output, "a") as out:
            out.write(f"datasets={json.dumps(chosen)}\n")
            out.write(f"release={release}\n")
            out.write(f"target_source={args.target_source}\n")
            out.write(f"runner={args.runner}\n")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    reason = refusal(args.dataset)
    if reason:
        print(f"::error::Refusing {args.dataset}: {reason}")
        return 1
    print(f"{args.dataset}: cleared to build")
    return 0


# --------------------------------------------------------------------------
# snapshot / overture
# --------------------------------------------------------------------------
def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(_request(url), timeout=600) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def cmd_snapshot(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    import yaml

    from crosswalk.config import DATA_VERSION

    name = args.dataset
    with urllib.request.urlopen(
        _request(f"{BUCKET}/targets/dataset={name}/latest.json"), timeout=60
    ) as response:
        latest = json.load(response)
    path = latest["path"]  # targets/dataset=<name>/snapshot=<date>/data.parquet
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    dest = args.raw_dir / f"{name}_{DATA_VERSION}.parquet"
    _download(f"{BUCKET}/{path}", dest)
    meta_url = f"{BUCKET}/{path.rsplit('/', 1)[0]}/meta.yaml"
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    _download(meta_url, args.meta_out)

    meta = yaml.safe_load(args.meta_out.read_text()) or {}
    rows = pq.ParquetFile(dest).metadata.num_rows
    expected = meta.get("feature_count")
    print(f"{name}: snapshot {latest['latest_snapshot']}, {rows} rows")
    if expected is not None and int(expected) != rows:
        print(f"::error::{name}: snapshot has {rows} rows, its meta.yaml says {expected}")
        return 1
    return 0


def cmd_overture(args: argparse.Namespace) -> int:
    """The same clip as ``crosswalk data fetch overture``, pinned to one release."""
    from crosswalk.datasets.schema import get_dataset_config
    from crosswalk.fetch.overture import (
        DEFAULT_OVERTURE_BUFFER_M,
        BoundingBox,
        fetch_overture_connectors,
        fetch_overture_segments,
        get_buffered_bbox,
    )
    from crosswalk.filenames import overture_connectors_filename, overture_segments_filename

    config = get_dataset_config(args.dataset)
    if config is None or config.fetch is None or config.fetch.bbox is None:
        print(f"::error::{args.dataset} has no fetch.bbox in its YAML")
        return 1
    xmin, ymin, xmax, ymax = config.fetch.bbox
    original = BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
    bbox, buffer_m = get_buffered_bbox(original, args.buffer_m, DEFAULT_OVERTURE_BUFFER_M)
    print(f"{args.dataset}: Overture {args.release}, bbox {original.to_tuple()} + {buffer_m} m")
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    for fetch, filename in (
        (fetch_overture_segments, overture_segments_filename),
        (fetch_overture_connectors, overture_connectors_filename),
    ):
        fetch(
            bbox=bbox,
            output_path=args.raw_dir / filename(args.dataset),
            release=args.release,
            original_bbox=original,
            buffer_m=buffer_m,
        )
    return 0


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------
def _used_mb() -> tuple[float, float] | None:
    """System memory and swap in use, in MB; None off Linux.

    Memory is MemTotal - MemAvailable; swap is SwapTotal - SwapFree.
    """
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    except OSError:
        return None
    kb = {key: int(value.split()[0]) for key, value in fields.items()}
    return (
        (kb["MemTotal"] - kb["MemAvailable"]) / 1024,
        (kb.get("SwapTotal", 0) - kb.get("SwapFree", 0)) / 1024,
    )


def cmd_stage(args: argparse.Namespace) -> int:
    command = args.command
    if not command:
        print("::error::stage needs a command after --")
        return 2
    args.timings.mkdir(parents=True, exist_ok=True)
    time_file = args.timings / f"{args.name}.time.txt"
    gnu_time = Path("/usr/bin/time")
    argv = [str(gnu_time), "-v", "-o", str(time_file), *command] if gnu_time.exists() else command

    baseline = _used_mb()
    peak = list(baseline or (0.0, 0.0))
    done = threading.Event()

    def sample() -> None:
        # A runner that runs out of memory is shut down without a word, so log the
        # memory in use every 30 s: the last line before the cut shows how close it got.
        ticks = 0
        while not done.wait(1.0):
            used = _used_mb()
            if used is None:
                continue
            peak[0], peak[1] = max(peak[0], used[0]), max(peak[1], used[1])
            ticks += 1
            if ticks % 30 == 0:
                print(
                    f"[{args.name}] memory in use {used[0] / 1024:.2f} GB, "
                    f"swap {used[1] / 1024:.2f} GB",
                    flush=True,
                )

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    started = time.monotonic()
    returncode = subprocess.call(argv)
    wall = time.monotonic() - started
    done.set()
    sampler.join()

    max_rss_mb = None
    if time_file.exists():
        match = re.search(r"Maximum resident set size \(kbytes\): (\d+)", time_file.read_text())
        if match:
            max_rss_mb = int(match.group(1)) / 1024
    record = {
        "stage": args.name,
        "wall_s": round(wall, 1),
        "exit_code": returncode,
        "max_rss_mb": round(max_rss_mb, 1) if max_rss_mb is not None else None,
        "system_peak_used_mb": round(peak[0], 1) if baseline is not None else None,
        "system_peak_swap_mb": round(peak[1], 1) if baseline is not None else None,
        "system_baseline_used_mb": round(baseline[0], 1) if baseline is not None else None,
    }
    (args.timings / f"{args.name}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return returncode


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
STAGES = ("target", "overture", "build", "stage")


def _fmt_s(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{seconds:.1f}s"


def _fmt_mb(mb: float | None) -> str:
    return "–" if mb is None else f"{mb / 1024:.2f} GB"


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _input_fingerprints(raw_dir: Path, out_dir: Path) -> dict:
    """sha256 and row count of each input parquet; copies their .meta.yaml sidecars."""
    import hashlib

    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for path in sorted(raw_dir.glob("*.parquet")):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        inputs[path.name] = {
            "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
            "rows": pq.ParquetFile(path).metadata.num_rows,
        }
    for meta in sorted(raw_dir.glob("*.meta.yaml")):
        shutil.copy2(meta, out_dir / meta.name)
    (out_dir / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    return inputs


def cmd_summary(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    name, release = args.dataset, args.release
    dataset_dir = args.factory_root / f"release={release}" / f"dataset={name}"
    staged = args.staging_dir / "bridges" / f"release={release}" / f"dataset={name}"
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    bridge = staged / "bridge.parquet"
    bridge_rows = links = matched_local = None
    if bridge.exists():
        table = pq.read_table(bridge, columns=["local_id", "match_decision"]).to_pandas()
        bridge_rows = len(table)
        is_match = table["match_decision"] == "match"
        links = int(is_match.sum())
        matched_local = int(table.loc[is_match, "local_id"].nunique())

    timings = {}
    for stage in STAGES:
        path = args.timings / f"{stage}.json"
        if path.exists():
            timings[stage] = json.loads(path.read_text())

    summary = {
        "dataset": name,
        "overture_release": release,
        "target_source": args.target_source,
        "runner": args.runner,
        "staged": bridge.exists(),
        "n_target": manifest.get("n_target"),
        "n_reference": manifest.get("n_reference"),
        "n_candidates": manifest.get("n_candidates"),
        "n_matched": manifest.get("n_matched"),
        "n_review": manifest.get("n_review"),
        "bridge_rows": bridge_rows,
        "links": links,
        "matched_local_ids": matched_local,
        "score_wall_s": manifest.get("score_wall_s"),
        "optimize_wall_s": manifest.get("optimize_wall_s"),
        "timings": timings,
        "feature_version": manifest.get("feature_version"),
        "model_sha256": (manifest.get("model") or {}).get("sha256"),
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_dir is not None and args.raw_dir.exists():
        summary["inputs"] = _input_fingerprints(args.raw_dir, args.artifact_dir / "inputs")
    summary["artifact_bytes"] = _dir_bytes(args.artifact_dir)
    (args.artifact_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def cell(value) -> str:
        return "–" if value is None else f"{value:,}"

    lines = [
        f"## Bridge dry run: `{name}`",
        "",
        f"- **Overture release:** {release}",
        f"- **Target source:** {args.target_source}",
        f"- **Runner:** {args.runner}",
        f"- **Model sha256:** `{summary['model_sha256'] or 'unknown'}`",
        f"- **Staged:** {'yes' if bridge.exists() else '**no**'} (dry run: nothing uploaded)",
        "",
        "| target lines | Overture segments | candidates | matched lines | review lines "
        "| bridge rows | links (`match`) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        "| "
        + " | ".join(
            cell(summary[k])
            for k in (
                "n_target",
                "n_reference",
                "n_candidates",
                "n_matched",
                "n_review",
                "bridge_rows",
                "links",
            )
        )
        + " |",
        "",
        "| stage | wall time | peak RSS (largest process) | peak memory in use (system) "
        "| peak swap in use |",
        "|---|---:|---:|---:|---:|",
    ]
    for stage in STAGES:
        t = timings.get(stage)
        if t is None:
            lines.append(f"| {stage} | not run | | | |")
            continue
        status = "" if t["exit_code"] == 0 else f" (exit {t['exit_code']})"
        lines.append(
            f"| {stage}{status} | {_fmt_s(t['wall_s'])} | {_fmt_mb(t['max_rss_mb'])} "
            f"| {_fmt_mb(t['system_peak_used_mb'])} | {_fmt_mb(t.get('system_peak_swap_mb'))} |"
        )
        if stage == "build" and manifest:
            lines.append(f"| ↳ score | {_fmt_s(manifest.get('score_wall_s'))} | | | |")
            lines.append(f"| ↳ pick links | {_fmt_s(manifest.get('optimize_wall_s'))} | | | |")
    lines += ["", f"Artifact contents: {summary['artifact_bytes'] / 1e6:.1f} MB uncompressed.", ""]
    text = "\n".join(lines)
    print(text)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as out:
            out.write(text + "\n")
    return 0


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("plan", help="check datasets, resolve the release")
    p.add_argument("--datasets", required=True, help="comma list, or 'all'")
    p.add_argument("--release", default="latest")
    p.add_argument("--target-source", choices=("snapshot", "fetch"), default="snapshot")
    p.add_argument("--runner", choices=RUNNERS, default=RUNNERS[0])
    p.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("check", help="refuse one dataset if it must not be built")
    p.add_argument("dataset")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("snapshot", help="download the dataset's target snapshot")
    p.add_argument("dataset")
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--meta-out", type=Path, required=True)
    p.set_defaults(func=cmd_snapshot)

    p = sub.add_parser("overture", help="clip Overture for the dataset's bbox")
    p.add_argument("dataset")
    p.add_argument("--release", required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--buffer-m", type=float, default=None, help="default: 1000")
    p.set_defaults(func=cmd_overture)

    p = sub.add_parser("stage", help="time one command")
    p.add_argument("name")
    p.add_argument("--timings", type=Path, required=True)
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("collect", help="gather the public files into the artifact")
    p.add_argument("dataset")
    p.add_argument("--release", required=True)
    p.add_argument("--factory-root", type=Path, required=True)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--timings", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("summary", help="write the job summary")
    p.add_argument("dataset")
    p.add_argument("--release", required=True)
    p.add_argument("--target-source", required=True)
    p.add_argument("--runner", default=os.environ.get("RUNNER_ARCH", ""))
    p.add_argument("--factory-root", type=Path, required=True)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--timings", type=Path, required=True)
    p.add_argument("--artifact-dir", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, help="inputs to fingerprint into the artifact")
    p.set_defaults(func=cmd_summary)

    # `stage NAME --timings DIR -- CMD...`: everything after the first `--` is the command.
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[argv.index("--") + 1 :] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    args = parser.parse_args(argv)
    args.command = command
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
