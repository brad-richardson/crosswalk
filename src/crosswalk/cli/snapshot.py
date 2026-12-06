"""Pinned data snapshots for snapshot-pure backfill (docs/FEATURE_STUDY.md)."""

from pathlib import Path

import typer

from .utils import console

snapshot_app = typer.Typer(
    name="snapshot",
    help="Build and verify pinned data snapshots for label features",
    no_args_is_help=True,
)


@snapshot_app.command("build")
def snapshot_build(
    snapshot_id: str = typer.Argument(..., help="Snapshot id, e.g. S1"),
    overture_dir: Path = typer.Option(
        ..., "--overture-dir", help="Directory with <region>_overture_segments files"
    ),
    target_dir: Path = typer.Option(
        Path("data/raw"), "--target-dir", help="Directory with target files"
    ),
    labels_dir: Path = typer.Option(Path("labels"), "--labels", "-l"),
    out_dir: Path | None = typer.Option(
        None, "--out", help="Output directory (default data/snapshots/<id>)"
    ),
    radius_m: float | None = typer.Option(
        None,
        "--radius-m",
        help="Clip to this buffer around labelled pairs (default: copy files whole, "
        "which is the only mode guaranteed to match inference)",
    ),
    hops: int = typer.Option(3, "--hops", help="Connector / endpoint closure rounds"),
    datasets: list[str] = typer.Option(None, "--dataset", "-D", help="Only these datasets"),
):
    """Copy (or clip), hash and freeze the data the labelled pairs' features need."""
    from ..labeling.snapshot import SnapshotError, build_snapshot

    out = out_dir or Path("data/snapshots") / snapshot_id
    try:
        manifest = build_snapshot(
            snapshot_id,
            overture_dir,
            target_dir,
            labels_dir,
            out,
            radius_m=radius_m,
            hops=hops,
            datasets=datasets or None,
            log=console.print,
        )
    except SnapshotError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1) from e
    releases = sorted({r or "unknown" for r in manifest.overture_releases.values()})
    console.print(
        f"[green]Snapshot {snapshot_id}: {len(manifest.datasets)} datasets, "
        f"{len(manifest.files)} files, Overture release(s) {', '.join(releases)} -> {out}[/green]"
    )


@snapshot_app.command("verify")
def snapshot_verify(snapshot_dir: Path = typer.Argument(...)):
    """Check every file in a snapshot against its manifest hash."""
    from ..labeling.snapshot import SnapshotError, load_snapshot

    try:
        m = load_snapshot(snapshot_dir)
    except SnapshotError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e
    console.print(f"[green]{m.snapshot_id}: {len(m.files)} files OK[/green]")
