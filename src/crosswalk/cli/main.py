"""Top-level CLI commands."""

import csv
import hashlib
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

import typer

from .utils import console


def _auto_fetch_overture(dataset: str, data_dir: Path) -> Path | None:
    """Auto-fetch Overture segments when missing, using dataset config bbox.

    Delegates to the existing fetch reference implementation to avoid
    duplicating the fetch logic.

    Returns the path to the fetched file, or None if no config found.
    """
    from ..datasets.schema import get_dataset_config
    from ..filenames import find_overture_segments
    from .data import _fetch_reference_impl
    from .utils import console

    config = get_dataset_config(dataset)
    if config is None or config.fetch is None or config.fetch.bbox is None:
        return None

    console.print(f"  [blue]Auto-fetching Overture data for {dataset}...[/blue]")
    _fetch_reference_impl(
        dataset_name=dataset,
        output_dir=data_dir,
        sources={"overture"},
    )

    return find_overture_segments(data_dir, dataset)


def _explicit_options(ctx: typer.Context, names: list[str]) -> str:
    """Comma-separated --flags among ``names`` that were set on the command line."""
    given = [
        n
        for n in names
        if getattr(ctx.get_parameter_source(n), "name", None) not in ("DEFAULT", None)
    ]
    return ", ".join("--" + n.replace("_", "-") for n in given)


def _harness_eval(
    *,
    labels_dir: Path,
    scheme: str,
    feature_set: str,
    seeds: int,
    k: int,
    freeze: bool,
    output_dir: Path,
    skip_save: bool,
    include_holdout: bool = False,
    first_seed: int = 0,
) -> None:
    """``crosswalk eval --scheme``: grouped out-of-fold evaluation (roadmap 0.3)."""
    from rich.table import Table

    from ..evaluation import SCHEMES, ManifestConflictError
    from ..evaluation.report import freeze_manifest, run_scheme_eval, write_result

    if scheme not in SCHEMES:
        console.print(f"[red]Unknown scheme {scheme!r}; choose from {', '.join(SCHEMES)}[/red]")
        raise typer.Exit(1)
    if seeds < 1:
        console.print("[red]--seeds must be at least 1[/red]")
        raise typer.Exit(1)
    _print_holdout_policy(include_holdout)
    if freeze:
        try:
            path, manifest = freeze_manifest(
                labels_dir, scheme, k=k, include_holdout=include_holdout
            )
        except (ValueError, KeyError) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        console.print(
            f"[green]Froze {path}: version {manifest['version']}, "
            f"{manifest['n_pairs']} pairs[/green]"
        )
    try:
        result = run_scheme_eval(
            labels_dir,
            scheme,
            feature_set=feature_set,
            n_seeds=seeds,
            first_seed=first_seed,
            k=k,
            include_holdout=include_holdout,
        )
    except (ValueError, KeyError) as exc:
        if isinstance(exc, ManifestConflictError):
            console.print("[red]The frozen manifest no longer fits the labels.[/red]")
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    s = result.summary
    _print_holdout_record(result.holdout)
    if result.k is not None:
        cov = result.manifest_coverage
        if cov is None:
            console.print(
                f"[yellow]No frozen manifest at eval/manifests/{scheme}-k{k}.json (relative to "
                "the current directory): folds come from the component hash.[/yellow]"
            )
        else:
            note = (
                f"Manifest {result.manifest_file}: {cov['pairs_in_manifest']:.1%} of pairs "
                f"frozen, {cov['manifest_pairs_present']:.1%} of frozen pairs still labelled"
            )
            low = min(cov["pairs_in_manifest"], cov["manifest_pairs_present"]) < 0.9
            console.print(f"[yellow]{note}: consider re-freezing[/yellow]" if low else note)
    title = (
        f"{scheme} / {feature_set} ({result.params_name}): {result.n_folds} folds, {seeds} seed(s)"
        + (f" from {first_seed}" if first_seed else "")
        + (f", manifest v{result.manifest_version}" if result.manifest_version else "")
        + f" | labels {result.labels_sha256[:12]}"
    )
    table = Table(title=title)
    table.add_column("metric")
    for col in (
        "pooled",
        f"90% CI ({s['n_regions']} regions)",
        f"90% CI ({s['n_datasets']} datasets)",
        "macro by dataset",
        "macro by region",
    ):
        table.add_column(col, justify="right")
    ci_r, ci_d = s["pooled_ci90_region_bootstrap"], s["pooled_ci90_dataset_bootstrap"]

    def band(ci: dict, m: str) -> str:
        return f"[{ci[m][0]:.3f}, {ci[m][1]:.3f}]" if m in ci else ""

    for m in ("f1", "f1_no_match", "mcc", "auc", "pr_auc", "logloss", "brier", "ece"):
        table.add_row(
            m,
            f"{s['pooled'][m]:.4f}",
            band(ci_r, m),
            band(ci_d, m),
            f"{s['macro_by_dataset'][m]:.4f}",
            f"{s['macro_by_region'][m]:.4f}",
        )
    console.print(table)
    short = {m: n for m, n in s["macro_groups_by_dataset"].items() if n < s["n_datasets"]}
    if short:
        console.print(f"[yellow]Macro-by-dataset skips single-class datasets: {short}[/yellow]")
    worst = s["by_dataset"].sort_values("f1").head(5)
    console.print("Lowest per-dataset F1 (vs trivial all-match floor):")
    for _, row in worst.iterrows():
        console.print(
            f"  {row['dataset']}: F1 {row['f1']:.3f} (floor {row['trivial_f1']:.3f}, "
            f"n={int(row['n'])})"
        )
    if s["n_unscored"]:
        console.print(
            f"[yellow]{s['n_unscored']} rows unscored (single-class training fold)[/yellow]"
        )
    if not skip_save:
        out = write_result(result, output_dir)
        console.print(f"[green]Wrote {out}[/green]")


def _print_holdout_policy(include_holdout: bool) -> None:
    """Warn before a run that uses the current holdout; with none, refuse the flag."""
    if include_holdout:
        from ..evaluation.holdout import holdout_warning

        try:
            warning = holdout_warning()
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        console.print(f"[bold red]WARNING: {warning}[/bold red]")


def _print_holdout_record(record: dict) -> None:
    """One line on what the run did with the current holdout (test tiles and datasets)."""
    from ..evaluation.holdout import CURRENT_TEST_SPLIT

    tiles = CURRENT_TEST_SPLIT.version if CURRENT_TEST_SPLIT is not None else None
    if record.get("holdout_included"):
        held = len(record.get("holdout_datasets_present", []))
        console.print(
            "[bold red]Current holdout INCLUDED: "
            + (f"the test tiles (split {tiles})" if tiles else "no test tiles")
            + (f" and {held} held-out dataset(s)" if held else "")
            + " in this run (holdout_included: true).[/bold red]"
        )
    elif not record.get("holdout_datasets") and not tiles:
        console.print("No current holdout; datasets reserved for a later one are left out.")
    else:
        n_ds = len(record.get("holdout_datasets_excluded", []))
        console.print(
            "Left out the current holdout: "
            + (f"the test tiles (split {tiles})" if tiles else "")
            + (" and " if tiles and n_ds else "")
            + (f"{n_ds} dataset(s)" if n_ds else "")
            + " (--include-holdout to use them)."
        )


def _stitch_eval(
    *,
    dataset: str,
    labels_dir: Path,
    picker: str,
    workers: int,
    save_run: Path | None,
    include_holdout: bool,
) -> None:
    """``crosswalk eval --stitch``: score picked links against the stitching labels.

    ``engine`` (the default) runs the engine path that ships and applies the gate
    floors in ``crosswalk/evaluation/stitch_gate.toml``; a blocking result exits 1.
    ``lab`` runs ``crosswalk stitch`` (83-feature model and grouping optimizer) and
    only reports its metrics, for comparison: the floors were measured on the engine.
    """
    from ..evaluation.holdout import (
        HOLDOUT_DATASETS,
        RESERVED_HOLDOUT_DATASETS,
        refuse_holdout_city_overlap,
    )
    from ..evaluation.stitch_gate import (
        evaluate_gate,
        load_engine_settings,
        load_gate_config,
        read_gate_config,
    )
    from ..evaluation.stitch_metrics import (
        evaluate_stitch_groups,
        load_stitch_labels,
        validated_groups_sidecar,
    )

    if dataset in RESERVED_HOLDOUT_DATASETS:
        console.print(f"[red]{dataset} is reserved for the next holdout and is never scored.[/red]")
        raise typer.Exit(1)
    if include_holdout and not HOLDOUT_DATASETS:
        # Stitching labels are group labels with no stored geometry, so the test tiles
        # don't apply to them: only held-out datasets would change this run.
        console.print(
            "[red]--include-holdout: the stitch gate has no test tiles, and no dataset is "
            "held out whole, so the flag would change nothing.[/red]"
        )
        raise typer.Exit(1)
    if dataset in HOLDOUT_DATASETS and not include_holdout:
        console.print(
            f"[red]{dataset} belongs to the current holdout; pass --include-holdout "
            "to score it.[/red]"
        )
        raise typer.Exit(1)
    if not include_holdout:
        try:
            refuse_holdout_city_overlap([dataset])
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
    _print_holdout_policy(include_holdout and dataset in HOLDOUT_DATASETS)

    labels = load_stitch_labels(labels_dir / "stitching", dataset, include_holdout=include_holdout)
    if labels is None:
        console.print(f"[red]No stitching labels for {dataset} under {labels_dir}/stitching[/red]")
        raise typer.Exit(1)
    try:
        config = read_gate_config()
        engine = load_engine_settings(config)
        floors = load_gate_config(config, strict=True).get(dataset)
    except (OSError, ValueError) as exc:  # GateConfigError and TOMLDecodeError too
        console.print(f"[red]Stitch gate config error: {exc}[/red]")
        raise typer.Exit(1) from exc

    if picker == "engine":
        from ..evaluation.engine_stitch import run_engine, save_run_files, to_groups

        console.print(
            f"Engine path on {dataset}: pairs within {engine.radius_m:g} m, "
            f"pick_links(min_probability={engine.min_probability:g})"
        )
        try:
            run = run_engine(dataset, engine.radius_m, engine.min_probability, workers)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        bridge, groups = to_groups(run)
        groups = validated_groups_sidecar({"groups": groups}) if groups else None
        if save_run is not None:
            save_run_files(bridge, groups or [], save_run)
            console.print(f"Wrote the links and groups to {save_run}")
    else:
        import tempfile

        from ..datasets.loader import DatasetLoader
        from ..evaluation.stitch_metrics import read_lab_output
        from ..pipeline import run_pipeline

        loader = DatasetLoader()
        ref, tgt = loader.find_reference_path(dataset), loader.find_target_path(dataset)
        if ref is None or tgt is None:
            console.print(f"[red]No target or Overture file for {dataset!r} in data/raw[/red]")
            raise typer.Exit(1)
        with tempfile.TemporaryDirectory() as tmp:
            out = save_run or Path(tmp)
            out.mkdir(parents=True, exist_ok=True)
            bridge_path = out / "bridge.parquet"
            # Same buffer as `crosswalk stitch`; the dataset name engages its prune.
            run_pipeline(
                reference_path=ref,
                target_path=tgt,
                output_path=bridge_path,
                buffer_distance_m=50.0,
                n_jobs=workers,
                prune_dataset_key=dataset,
            )
            bridge, groups = read_lab_output(bridge_path)

    result = evaluate_stitch_groups(bridge, labels, groups=groups)
    console.print(
        f"\n[bold]{dataset} ({picker})[/bold]: {result.groups_evaluated} pair labels mapped "
        f"of {result.pair_labels_total} (rate {result.pair_label_mapping_rate:.4f}; "
        f"clean {result.pair_labels_mapped_clean}, partial {result.pair_labels_mapped_partial}, "
        f"split {result.pair_labels_mapped_split}, lost {result.pair_labels_lost})"
    )
    console.print(
        f"  edge P/R/F1 {result.precision:.4f} / {result.recall:.4f} / {result.f1:.4f}, "
        f"exact {result.exact_match_rate:.4f}"
    )
    console.print(
        f"  sliver-filtered P/R/F1 {result.precision_filtered:.4f} / "
        f"{result.recall_filtered:.4f} / {result.f1_filtered:.4f}, "
        f"exact {result.exact_match_rate_filtered:.4f} "
        f"({result.groups_sliver_affected} sliver-affected)"
    )
    console.print(
        f"  set labels: {result.set_groups_evaluated} of {result.set_labels_total} mapped, "
        f"membership exact {result.set_membership_exact_rate:.4f}, "
        f"boundary {result.set_boundary_precision:.4f}, coverage {result.set_coverage:.4f}"
    )
    for labeler, metrics in result.metrics_by_labeler.items():
        console.print(
            f"  {labeler}: n={metrics['n']} F1={metrics['f1']:.4f} "
            f"exact={metrics['exact_match_rate']:.4f}"
        )

    if picker != "engine":
        console.print(
            "[yellow]Lab path: metrics only. The floors are for the engine path.[/yellow]"
        )
        return
    outcome = evaluate_gate(dataset, result, floors)
    colour = {"pass": "green", "fail": "red", "skip_unarmed": "yellow"}.get(outcome.status, "dim")
    console.print(f"[{colour}]Stitch gate {outcome.status.upper()}[/{colour}]: {outcome.message}")
    if outcome.blocking:
        raise typer.Exit(1)


def _model_training_sha256(metadata: dict | None) -> str | None:
    """Fingerprint of the rows the artifact's booster was fit on (the refit's, if refit)."""
    metadata = metadata or {}
    refit = metadata.get("refit") or {}
    return refit.get("training_data_sha256") or (metadata.get("fingerprints") or {}).get(
        "training_data_sha256"
    )


def _reject_options_with_ship(ctx: typer.Context, names: list[str]) -> None:
    """--ship builds the bundled model: refuse options that would change what it is."""
    flags = _explicit_options(ctx, names)
    if flags:
        raise typer.BadParameter(f"--ship cannot be combined with {flags}")


def _require_clean_tree_for_ship(labels_dir: Path) -> None:
    """Refuse to ship unless the checkout (and the labels it trains on) is reproducible.

    The artifact's source_commit must identify both the code and the labels:
    no tracked changes anywhere, labels inside the checkout, and no untracked
    files under them (a new uncommitted dataset partition would train in).
    """
    import subprocess

    from ..provenance import source_commit_provenance

    def refuse(reason: str) -> None:
        console.print(
            f"[red]Refusing to ship: {reason}. Commit or stash first, so the "
            "artifact's source_commit identifies the code and labels that built it.[/red]"
        )
        raise typer.Exit(1)

    prov = source_commit_provenance()
    if prov.get("tracked_dirty") is None:
        refuse(
            "the tree can't be verified "
            f"({prov.get('error') or prov.get('reason') or 'git state unavailable'})"
        )
    if prov.get("tracked_dirty"):
        refuse(f"{prov.get('tracked_change_count')} tracked change(s)")
    root = Path(__file__).resolve().parents[3]
    labels = labels_dir.resolve()
    if not labels.is_relative_to(root):
        refuse(f"--labels {labels_dir} is outside the checkout {root}")
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", str(labels)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if untracked.returncode != 0:
        refuse(f"git ls-files failed: {untracked.stderr.strip()}")
    files = [line for line in untracked.stdout.splitlines() if line]
    if files:
        refuse(f"{len(files)} untracked file(s) under {labels_dir}, e.g. {files[0]}")


def _eval_existing_model(
    model: Path,
    labels_dir: Path,
    by_dataset: bool,
    dataset: list[str],
    seed: int,
    output_dir: Path,
    skip_save: bool,
    include_holdout: bool = False,
) -> None:
    """Evaluate an existing trained model on its own training-time holdout.

    The model's split is rebuilt on the labels train() used (the split fingerprint needs
    that frame): with the current holdout for a shipped or ``--include-holdout``
    model, without it for a default ``crosswalk train`` model. Then any holdout rows are
    dropped unless ``include_holdout``, so none of them is scored. There is no current
    holdout since 2026-12-11 (``crosswalk.evaluation.holdout``).
    """
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    from ..config import METRIC_AVERAGE, settings
    from ..evaluation.holdout import (
        HOLDOUT_DATASETS,
        RESERVED_HOLDOUT_DATASETS,
        check_no_holdout_city_overlap,
    )
    from ..matching.ml import (
        MLMatcher,
        model_holdout,
        unverified_split_hint,
    )

    if not model.exists():
        console.print(f"[red]Model not found: {model}[/red]")
        raise typer.Exit(1)

    if not labels_dir.exists():
        console.print(f"[red]Labels directory not found: {labels_dir}[/red]")
        raise typer.Exit(1)

    run_date = datetime.now(UTC)

    requested_reserved = sorted(set(dataset) & RESERVED_HOLDOUT_DATASETS)
    if requested_reserved:
        console.print(
            f"[red]{requested_reserved} are reserved for the next holdout and are never "
            "scored (crosswalk.evaluation.holdout).[/red]"
        )
        raise typer.Exit(1)
    requested_holdout = sorted(set(dataset) & HOLDOUT_DATASETS)
    if requested_holdout and not include_holdout:
        console.print(
            f"[red]{requested_holdout} belong to the current holdout; pass "
            "--include-holdout to score them.[/red]"
        )
        raise typer.Exit(1)
    if not include_holdout:
        try:
            check_no_holdout_city_overlap(labels_dir)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
    _print_holdout_policy(include_holdout)

    if dataset:
        console.print(f"[blue]Filtering to datasets: {', '.join(dataset)}[/blue]")

    console.print(f"[blue]Evaluating {model.name} on its training-time holdout...[/blue]")

    # Load model. Evaluating an existing (possibly older) model is the point of
    # this flow, so a feature_version mismatch warns rather than blocking.
    matcher = MLMatcher()
    matcher.load_model(str(model), allow_version_mismatch=True)
    model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    model_training_sha256 = _model_training_sha256(matcher.training_metadata)

    # Reconstruct the model's own holdout on the full label set, THEN filter to
    # --dataset. Splitting an already-filtered frame gives a different partition
    # whose "test" rows are mostly the model's training rows.
    console.print("[blue]Loading labels...[/blue]")
    try:
        holdout = model_holdout(
            matcher,
            labels_dir,
            datasets=dataset or None,
            default_seed=seed,
            include_holdout=include_holdout,
        )
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        recorded = (matcher.training_metadata or {}).get("holdout_metrics")
        if recorded and (matcher.training_metadata or {}).get("refit"):
            console.print("[yellow]Recorded holdout metrics (reporting model):[/yellow]")
            for key, value in recorded.items():
                console.print(f"  {key}: {value}")
        raise typer.Exit(1) from exc
    test_df = holdout.test_df
    # Test-tile metrics mean something only for a model that left the test tiles out of
    # training and records which split it left out; any other model trained on them.
    left_out_tiles = bool(
        ((matcher.training_metadata or {}).get("training_options") or {}).get("test_split")
    )
    if include_holdout:
        in_study_holdout = test_df["dataset"].isin(HOLDOUT_DATASETS)
        study_holdout_datasets = sorted(set(test_df.loc[in_study_holdout, "dataset"]))
        _print_holdout_record(
            {"holdout_included": True, "holdout_datasets_present": study_holdout_datasets}
        )
        if holdout.test_tile_rows and left_out_tiles:
            console.print(
                f"  Test-tile rows scored: {holdout.test_tile_rows} "
                "(metrics for them alone follow the overall ones)."
            )
        elif not left_out_tiles:
            console.print(
                "  This model records no test split, so it trained on the test tiles: no "
                "test-tile metrics."
            )
        study_holdout_note = "current holdout included"
    else:
        # model_holdout already dropped them: the test tiles' rows, and any held-out
        # datasets' rows.
        console.print(
            "Left out the current holdout: the model's test rows in the test tiles"
            + (
                f" and in {len(set(holdout.holdout_datasets_dropped) & HOLDOUT_DATASETS)} "
                "held-out dataset(s)"
                if HOLDOUT_DATASETS
                else ""
            )
            + " (--include-holdout to score them)."
        )
        study_holdout_note = "current holdout excluded"
    if (matcher.training_metadata or {}).get("split") and seed != holdout.seed:
        console.print(
            f"  [yellow]--seed {seed} ignored: using the artifact's recorded split seed "
            f"{holdout.seed}.[/yellow]"
        )
    seed = holdout.seed
    console.print(f"  Valid labels (match/no_match): {holdout.n_labels}")
    console.print(
        f"  Holdout: {holdout.test_size:.0%} split, seed={holdout.seed}"
        + (f", filtered to {dataset}" if dataset else "")
        + f": {len(test_df)} samples"
    )
    if holdout.verified is True:
        console.print("  [green]Holdout verified against the model's split fingerprint.[/green]")
    elif holdout.verified is False:
        hint = ""
        if holdout.expected_n_labels is not None:
            hint = f" (labels now {holdout.n_labels}, at training {holdout.expected_n_labels})"
        console.print(
            "  [yellow]Holdout NOT verified: labels, features or split code differ from "
            f"training{hint}, so some test rows may be training rows and metrics may be "
            "optimistic.[/yellow]"
        )
        cause = unverified_split_hint(matcher)
        if cause:
            console.print(f"  [yellow]{cause}[/yellow]")
    else:
        console.print(
            "  [yellow]Holdout unverifiable: the model records no split fingerprint.[/yellow]"
        )
    if holdout.excluded_datasets:
        console.print(
            f"  Datasets excluded from training, scored on all rows: "
            f"{list(holdout.excluded_datasets)}"
        )
    for ds in dataset:
        if not (test_df["dataset"] == ds).any():
            console.print(f"  [yellow]{ds}: no rows in the holdout.[/yellow]")
    if len(test_df) == 0:
        console.print(
            "[red]No holdout rows" + (" for the requested datasets." if dataset else ".") + "[/red]"
        )
        raise typer.Exit(1)
    verification_note = {True: "holdout verified", False: "holdout UNVERIFIED"}.get(
        holdout.verified, "holdout unverifiable"
    )

    # Evaluate
    X_test, y_test = matcher._extract_features_and_labels(test_df, binary=True)
    X_test = matcher._cap_infinities(X_test)
    y_pred = matcher.model.predict(X_test)
    production_probs = matcher.predict(
        test_df.reindex(columns=matcher.feature_names).to_dict("records")
    )
    y_pred_production = (production_probs >= settings.scoring_match_threshold).astype(int)

    # Overall metrics
    overall_acc = accuracy_score(y_test, y_pred)
    overall_f1 = f1_score(y_test, y_pred, average=METRIC_AVERAGE, zero_division=0)
    overall_precision = precision_score(y_test, y_pred, average=METRIC_AVERAGE, zero_division=0)
    overall_recall = recall_score(y_test, y_pred, average=METRIC_AVERAGE, zero_division=0)
    production_acc = accuracy_score(y_test, y_pred_production)
    production_f1 = f1_score(y_test, y_pred_production, average=METRIC_AVERAGE, zero_division=0)
    production_precision = precision_score(
        y_test, y_pred_production, average=METRIC_AVERAGE, zero_division=0
    )
    production_recall = recall_score(
        y_test, y_pred_production, average=METRIC_AVERAGE, zero_division=0
    )

    console.print(f"\n{'=' * 60}")
    console.print(
        f"[bold]EVALUATION ON {holdout.test_size:.0%} HOLDOUT ({len(test_df)} samples)[/bold]"
    )
    console.print("=" * 60)
    console.print(
        f"\nProduction path (threshold={settings.scoring_match_threshold:.3f}, "
        f"calibrated={matcher.calibration_active}):"
    )
    console.print(f"  Accuracy:  {production_acc:.3f}")
    console.print(f"  F1:        {production_f1:.3f}")
    console.print(f"  Precision: {production_precision:.3f}")
    console.print(f"  Recall:    {production_recall:.3f}")
    console.print("\nRaw XGBoost diagnostic:")
    console.print(f"  Accuracy:  {overall_acc:.3f}")
    console.print(f"  F1:        {overall_f1:.3f}")
    console.print(f"  Precision: {overall_precision:.3f}")
    console.print(f"  Recall:    {overall_recall:.3f}")
    # Test-tile results are read pooled and by region, never by dataset (Brad, 2026-12-12):
    # most datasets have too few test pairs to say anything alone.
    reads_test_tiles = bool(include_holdout and left_out_tiles and holdout.test_tile_rows)
    if reads_test_tiles:
        import numpy as np

        from ..evaluation.regions import load_regions

        tile_rows = test_df["test_tile"].astype(bool).to_numpy()
        regions = load_regions()
        tile_region = np.array(
            [regions.get(d, {}).get("region", "?") for d in test_df["dataset"]], dtype=object
        )

        def _tile_line(mask: np.ndarray) -> str:
            yt, pt = y_test[mask], y_pred_production[mask]
            return (
                f"F1 {f1_score(yt, pt, average=METRIC_AVERAGE, zero_division=0):.3f}, "
                f"precision {precision_score(yt, pt, average=METRIC_AVERAGE, zero_division=0):.3f}, "
                f"recall {recall_score(yt, pt, average=METRIC_AVERAGE, zero_division=0):.3f}, "
                f"wrong matches {int(((pt == 1) & (yt == 0)).sum())}, "
                f"missed matches {int(((pt == 0) & (yt == 1)).sum())}"
            )

        console.print(
            f"\nTest tiles only ({int(tile_rows.sum())} rows; production path; pooled and by "
            f"region, never by dataset): {_tile_line(tile_rows)}"
        )
        for region in sorted(set(tile_region[tile_rows])):
            mask = tile_rows & (tile_region == region)
            console.print(f"  {region} ({int(mask.sum())} rows): {_tile_line(mask)}")

    # Feature importances (if available)
    top_features = []
    if hasattr(matcher.model, "feature_importances_"):
        feature_importances = dict(zip(matcher.feature_names, matcher.model.feature_importances_))
        top_features = sorted(feature_importances.items(), key=lambda x: -x[1])[:10]
        console.print("\nTop 10 features by importance:")
        for feat, imp in top_features:
            console.print(f"  {feat}: {imp:.3f}")

    # Per-dataset metrics
    results = {}
    if by_dataset:
        dataset_rows = test_df
        if reads_test_tiles:
            dataset_rows = test_df[~test_df["test_tile"].astype(bool)]
            console.print(
                "\nPer-dataset results (the model's own split only: test-tile rows are read "
                "pooled and by region, above):"
            )
        else:
            console.print("\nPer-dataset results:")
        for ds in sorted(dataset_rows["dataset"].unique()):
            ds_test = dataset_rows[dataset_rows["dataset"] == ds]
            X_ds, y_ds = matcher._extract_features_and_labels(ds_test, binary=True)
            X_ds = matcher._cap_infinities(X_ds)
            y_ds_pred = matcher.model.predict(X_ds)
            ds_production_probs = matcher.predict(
                ds_test.reindex(columns=matcher.feature_names).to_dict("records")
            )
            y_ds_production = (ds_production_probs >= settings.scoring_match_threshold).astype(int)

            ds_acc = accuracy_score(y_ds, y_ds_pred)
            ds_f1 = f1_score(y_ds, y_ds_pred, average=METRIC_AVERAGE)
            ds_precision = precision_score(y_ds, y_ds_pred, average=METRIC_AVERAGE, zero_division=0)
            ds_recall = recall_score(y_ds, y_ds_pred, average=METRIC_AVERAGE, zero_division=0)
            ds_production_acc = accuracy_score(y_ds, y_ds_production)
            ds_production_f1 = f1_score(
                y_ds, y_ds_production, average=METRIC_AVERAGE, zero_division=0
            )
            ds_production_precision = precision_score(
                y_ds, y_ds_production, average=METRIC_AVERAGE, zero_division=0
            )
            ds_production_recall = recall_score(
                y_ds, y_ds_production, average=METRIC_AVERAGE, zero_division=0
            )
            n_match = int((y_ds == 1).sum())
            n_no_match = int((y_ds == 0).sum())

            console.print(
                f"  {ds}: production acc={ds_production_acc:.3f}, "
                f"f1={ds_production_f1:.3f}; raw f1={ds_f1:.3f} "
                f"(n={len(ds_test)}, match={n_match}, no_match={n_no_match})"
            )

            results[ds] = {
                "n_samples": len(ds_test),
                "n_match": n_match,
                "n_no_match": n_no_match,
                "accuracy": ds_acc,
                "f1": ds_f1,
                "precision": ds_precision,
                "recall": ds_recall,
                "production_accuracy": ds_production_acc,
                "production_f1": ds_production_f1,
                "production_precision": ds_production_precision,
                "production_recall": ds_production_recall,
            }
    else:
        results["overall"] = {
            "n_samples": len(test_df),
            "n_match": int((y_test == 1).sum()),
            "n_no_match": int((y_test == 0).sum()),
            "accuracy": overall_acc,
            "f1": overall_f1,
            "precision": overall_precision,
            "recall": overall_recall,
            "production_accuracy": production_acc,
            "production_f1": production_f1,
            "production_precision": production_precision,
            "production_recall": production_recall,
        }

    # Save results to CSV
    if not skip_save:
        output_dir.mkdir(parents=True, exist_ok=True)
        # v1 is a tracked historical table with a narrower schema. Writing the
        # production-path and artifact-identity columns into that file would
        # silently misalign appended rows with its existing header.
        results_file = output_dir / "ml_eval_results_v2.csv"

        fieldnames = [
            "run_date",
            "data_pull_date",
            "dataset",
            "n_train",
            "n_test",
            "train_size",
            "n_samples",
            "n_match",
            "n_no_match",
            "accuracy",
            "f1",
            "precision",
            "recall",
            "production_accuracy",
            "production_f1",
            "production_precision",
            "production_recall",
            "production_scoring_match_threshold",
            "production_calibrated",
            "split_seed",
            "model_name",
            "model_sha256",
            "model_training_data_sha256",
            "model_feature_version",
            "top1_feature",
            "top1_importance",
            "top2_feature",
            "top2_importance",
            "top3_feature",
            "top3_importance",
            "top4_feature",
            "top4_importance",
            "top5_feature",
            "top5_importance",
            "top6_feature",
            "top6_importance",
            "top7_feature",
            "top7_importance",
            "top8_feature",
            "top8_importance",
            "top9_feature",
            "top9_importance",
            "top10_feature",
            "top10_importance",
        ]

        write_header = not results_file.exists() or results_file.stat().st_size == 0
        if not write_header:
            with open(results_file, newline="") as existing_file:
                existing_header = next(csv.reader(existing_file), [])
            if existing_header != fieldnames:
                console.print(
                    f"[red]Evaluation CSV schema mismatch in {results_file}; "
                    "move the incompatible file aside before appending.[/red]"
                )
                raise typer.Exit(1)

        with open(results_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            if write_header:
                writer.writeheader()

            for dataset_name, metrics in results.items():
                row = {
                    "run_date": run_date.isoformat(),
                    "data_pull_date": run_date.isoformat(),
                    "dataset": dataset_name,
                    "n_train": (f"N/A (existing model; {verification_note}; {study_holdout_note})"),
                    "n_test": len(test_df),
                    "train_size": 1.0 - holdout.test_size,
                    "n_samples": metrics.get("n_samples", 0),
                    "n_match": metrics.get("n_match", 0),
                    "n_no_match": metrics.get("n_no_match", 0),
                    "accuracy": f"{metrics.get('accuracy', 0):.4f}",
                    "f1": f"{metrics.get('f1', 0):.4f}",
                    "precision": f"{metrics.get('precision', 0):.4f}",
                    "recall": f"{metrics.get('recall', 0):.4f}",
                    "production_accuracy": f"{metrics.get('production_accuracy', 0):.4f}",
                    "production_f1": f"{metrics.get('production_f1', 0):.4f}",
                    "production_precision": f"{metrics.get('production_precision', 0):.4f}",
                    "production_recall": f"{metrics.get('production_recall', 0):.4f}",
                    "production_scoring_match_threshold": (settings.scoring_match_threshold),
                    "production_calibrated": matcher.calibration_active,
                    "split_seed": seed,
                    "model_name": model.name,
                    "model_sha256": model_sha256,
                    "model_training_data_sha256": model_training_sha256 or "",
                    "model_feature_version": matcher.feature_version or "",
                    **{
                        f"top{i + 1}_feature": top_features[i][0] if len(top_features) > i else ""
                        for i in range(10)
                    },
                    **{
                        f"top{i + 1}_importance": f"{top_features[i][1]:.4f}"
                        if len(top_features) > i
                        else ""
                        for i in range(10)
                    },
                }
                writer.writerow(row)

        console.print(f"\n[green]Results saved to {results_file}[/green]")

    console.print("[green]Evaluation complete[/green]")


def register_commands(app: typer.Typer) -> None:
    """Register top-level commands on the given app."""

    @app.command()
    def stitch(
        dataset: str | None = typer.Argument(
            None,
            help="Dataset name (e.g. us_boston_streets)",
        ),
        all_datasets: bool = typer.Option(
            False,
            "--all",
            "-a",
            help="Process all available datasets",
        ),
        reference: Path | None = typer.Option(
            None,
            "--reference",
            "-r",
            help="Path to reference (Overture) parquet file. "
            "Overrides DatasetLoader lookup when provided with --target.",
        ),
        target: Path | None = typer.Option(
            None,
            "--target",
            "-t",
            help="Path to target (local) parquet file. "
            "Overrides DatasetLoader lookup when provided with --reference.",
        ),
        output: Path | None = typer.Option(
            None,
            "--output",
            "-o",
            help="Output bridge file path. Default with -r/-t and no dataset name: "
            "<target stem>_bridge.parquet in the current directory; otherwise "
            "data/output/{dataset}_bridge.parquet in the project.",
        ),
        buffer_distance_m: float = typer.Option(
            50.0,
            "--buffer-m",
            "-b",
            help="Candidate search radius in meters",
        ),
        workers: int = typer.Option(
            -1,
            "--workers",
            "-w",
            help="Number of parallel workers (-1 for auto). Reduce for large datasets to save memory.",
        ),
        stitch_profile: str | None = typer.Option(
            None,
            "--stitch-profile",
            "-p",
            help="Stitch profile: recall (no filtering, high recall), "
            "balanced (default, bridge_min_confidence=0.5), "
            "precision (bridge_min_confidence=0.7). "
            "Overrides bridge_min_confidence setting.",
        ),
        profile: bool = typer.Option(
            False,
            "--profile",
            help="Enable per-feature timing breakdown (sets MATCHER_PROFILE=1)",
        ),
        model_path: Path | None = typer.Option(
            None,
            "--model-path",
            help="Explicit ML model artifact. Defaults to the bundled model; "
            "MATCHER_MODEL_PATH provides the process-wide override.",
        ),
        allow_version_mismatch: bool = typer.Option(
            False,
            "--allow-version-mismatch",
            help="Load a model whose feature_version differs from the current "
            "FEATURE_VERSION (normally a hard error). Scores may be degraded.",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            help="Show DEBUG log messages (the default is INFO and above).",
        ),
    ):
        """Run the stitch pipeline (pair matching + M:N optimization).

        Examples:
            crosswalk stitch us_boston_streets
            crosswalk stitch --all
            crosswalk stitch us_boston_streets -p recall
            crosswalk stitch -r ref.parquet -t target.parquet -o bridge.parquet
            crosswalk stitch us_boston_streets -r ref.parquet -t target.parquet
            crosswalk stitch us_boston_streets --model-path data/models/my_model.joblib
        """
        from rich.markup import escape

        from ..config import STITCH_PROFILES, settings
        from ..datasets.loader import DatasetLoader
        from ..filenames import PROJECT_ROOT, bridge_filename
        from ..pipeline import run_pipeline
        from ..pipeline.runner import PipelineError, _resolve_model_path
        from .log_setup import configure_logging

        if verbose:
            configure_logging(verbose=True)

        if stitch_profile is not None:
            if stitch_profile not in STITCH_PROFILES:
                console.print(
                    f"[red]Unknown stitch profile '{stitch_profile}'. "
                    f"Available: {', '.join(STITCH_PROFILES)}[/red]"
                )
                raise typer.Exit(1)
            settings.bridge_min_confidence = STITCH_PROFILES[stitch_profile]

        if profile:
            os.environ["MATCHER_PROFILE"] = "1"

        try:
            active_model_path = _resolve_model_path(model_path)
        except (FileNotFoundError, OSError) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc

        output_dir = PROJECT_ROOT / "data" / "output"
        loader = DatasetLoader()

        # Build list of (display_name, ref_path, target_path, output_path,
        # dataset_identity). dataset_identity is the TRUE dataset name (the
        # dataset argument / DatasetLoader key) used to resolve the resolver-prune
        # allowlist — never derived from file paths or the output filename (#348).
        # None = raw path mode without a dataset name = no identity = prune off.
        jobs: list[tuple[str, Path, Path, Path, str | None]] = []

        # Validate --reference and --target are provided together
        if (reference is not None) != (target is not None):
            console.print("[red]--reference and --target must be provided together[/red]")
            raise typer.Exit(1)

        if all_datasets:
            available = loader.list_available()
            if not available:
                console.print("[yellow]No datasets found in data/raw/[/yellow]")
                raise typer.Exit(0)
            console.print(f"[blue]Found {len(available)} datasets[/blue]")
            for ds in available:
                ref = loader.find_reference_path(ds)
                tgt = loader.find_target_path(ds)
                if ref and tgt:
                    out = output_dir / bridge_filename(ds)
                    jobs.append((ds, ref, tgt, out, ds))
                else:
                    console.print(f"  [yellow]Skipping {ds}: missing files[/yellow]")
        elif reference is not None and target is not None:
            # Explicit file paths provided. The target stem is only a DISPLAY
            # name fallback — it is a filename, not a dataset identity, so it
            # must not key the prune allowlist (only an explicit dataset
            # argument carries identity here).
            if dataset:
                # Project mode with explicit files: keep the project output dir.
                ds_name = dataset
                default_out = output_dir / bridge_filename(dataset)
            else:
                # Path-only mode: the user's own files, maybe from an installed
                # package, so write next to where they run the command.
                ds_name = target.stem
                default_out = Path.cwd() / bridge_filename(target.stem)
            out = output or default_out
            jobs.append((ds_name, reference, target, out, dataset))
        elif dataset:
            ref = loader.find_reference_path(dataset)
            tgt = loader.find_target_path(dataset)
            if not ref:
                console.print(
                    f"[red]Could not find reference (Overture) file for '{dataset}'[/red]"
                )
                raise typer.Exit(1)
            if not tgt:
                console.print(f"[red]Could not find target file for '{dataset}'[/red]")
                raise typer.Exit(1)
            out = output or (output_dir / bridge_filename(dataset))
            jobs.append((dataset, ref, tgt, out, dataset))
        else:
            console.print("[red]Provide a dataset name or --all or --reference/--target[/red]")
            raise typer.Exit(1)

        for ds_name, ref_path, tgt_path, out_path, ds_identity in jobs:
            console.print(f"\n[bold blue]Stitching {ds_name}...[/bold blue]")
            console.print(f"  Reference: {ref_path}")
            console.print(f"  Target: {tgt_path}")
            console.print(f"  Model: {active_model_path}")
            console.print(f"  Buffer: {buffer_distance_m}m")
            br_conf = settings.bridge_min_confidence
            if stitch_profile is not None:
                profile_label = stitch_profile
            else:
                # Reverse-lookup profile name from current bridge_min_confidence
                profile_label = next(
                    (name for name, val in STITCH_PROFILES.items() if val == br_conf),
                    None,
                )
            if profile_label is not None:
                console.print(f"  Profile: {profile_label} (bridge_min_confidence={br_conf})")
            else:
                console.print(f"  bridge_min_confidence={br_conf}")
            if workers != -1:
                console.print(f"  [yellow]Workers: {workers}[/yellow]")

            out_path.parent.mkdir(parents=True, exist_ok=True)

            # Plain status line instead of a rich spinner: rich's live display
            # runs a background refresher thread, and the parallel feature
            # phase only takes the fork/COW fast path from a single-threaded
            # process (features/pipeline.py::_should_use_fork) — the spinner
            # thread would silently force the slow pickle-per-worker path.
            # Pipeline logs already stream progress.
            console.print("Stitching...")

            try:
                result = run_pipeline(
                    reference_path=ref_path,
                    target_path=tgt_path,
                    output_path=out_path,
                    buffer_distance_m=buffer_distance_m,
                    n_jobs=workers,
                    model_path=active_model_path,
                    allow_version_mismatch=allow_version_mismatch,
                    prune_dataset_key=ds_identity,
                )
            except PipelineError as exc:
                console.print(f"[red]Error: {escape(str(exc))}[/red]", soft_wrap=True)
                raise typer.Exit(1) from exc

            console.print(f"[green]Matched {result.n_matched} / {result.n_target} features[/green]")
            console.print(f"[green]Bridge file: {out_path}[/green]")
            if result.unmatched_file is not None:
                console.print(f"[green]Unmatched report: {result.unmatched_file}[/green]")

    @app.command("fetch-overture")
    def fetch_overture(
        bbox: str | None = typer.Option(
            None,
            "--bbox",
            help="Bounding box as 'xmin,ymin,xmax,ymax' in WGS84 (lon/lat) degrees",
        ),
        clip_target: Path | None = typer.Option(
            None,
            "--clip-target",
            help="Derive the bbox automatically from the extent of your road file "
            "(GeoParquet, or a shapefile/GeoPackage/GeoJSON; alternative to --bbox). "
            "The file is checked for the columns stitch needs.",
        ),
        output: Path = typer.Option(
            Path("overture_segments.parquet"),
            "--output",
            "-o",
            help="Output GeoParquet path for the Overture road segments",
        ),
        release: str | None = typer.Option(
            None,
            "--release",
            help="Overture Maps release to pin (e.g. 2026-06-18.0). "
            "Default: settings.overture_release, else the latest release. "
            "The release used is recorded in the .meta.yaml sidecar.",
        ),
        buffer_m: float | None = typer.Option(
            None,
            "--buffer-m",
            help="Expand the bbox by this many meters to capture edge topology "
            "(default: 1000; pass 0 to disable)",
        ),
        connectors: bool = typer.Option(
            False,
            "--connectors",
            help="Also fetch Overture connectors to a sibling *_connectors.parquet. "
            "Not needed for 'crosswalk stitch' (topology comes from the segments' "
            "connectors column).",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            help="Show DEBUG log messages (the default is INFO and above).",
        ),
    ):
        """Fetch Overture road segments for a bbox — no dataset YAML needed.

        The YAML-free path to the reference half of a match: supply either an
        explicit --bbox or --clip-target (your local parquet, whose extent is
        used), and stitch the result directly.

        Examples:
            crosswalk fetch-overture --bbox -71.06,42.35,-71.03,42.37 -o ref.parquet
            crosswalk fetch-overture --clip-target my_roads.parquet -o ref.parquet
            crosswalk stitch -r ref.parquet -t my_roads.parquet -o bridge.parquet
        """
        from ..config import settings
        from ..fetch.overture import (
            DEFAULT_OVERTURE_BUFFER_M,
            BoundingBox,
            fetch_overture_connectors,
            fetch_overture_segments,
            get_buffered_bbox,
        )
        from .log_setup import configure_logging

        if verbose:
            configure_logging(verbose=True)

        if (bbox is None) == (clip_target is None):
            console.print("[red]Provide exactly one of --bbox or --clip-target[/red]")
            raise typer.Exit(1)

        if bbox is not None:
            try:
                parts = [float(p) for p in bbox.split(",")]
            except ValueError:
                parts = []
            if len(parts) != 4:
                console.print(
                    "[red]--bbox must be 'xmin,ymin,xmax,ymax' (4 comma-separated numbers)[/red]"
                )
                raise typer.Exit(1)
            xmin, ymin, xmax, ymax = parts
        else:
            from rich.markup import escape

            from ..pipeline.inputs import InputFileError, check_target_columns, read_vector_file

            if not clip_target.exists():
                console.print(f"[red]Target file not found: {clip_target}[/red]")
                raise typer.Exit(1)
            console.print(f"[blue]Deriving bbox from {clip_target}...[/blue]")
            try:
                target_gdf = read_vector_file(clip_target)
                # The same checks stitch runs, so a file stitch will reject
                # fails here, before the download.
                check_target_columns(target_gdf, clip_target)
            except InputFileError as exc:
                console.print(f"[red]Error: {escape(str(exc))}[/red]", soft_wrap=True)
                raise typer.Exit(1) from exc
            if len(target_gdf) == 0:
                console.print(f"[red]Target file is empty: {clip_target}[/red]")
                raise typer.Exit(1)
            if target_gdf.crs is None:
                console.print(
                    "[yellow]Target file has no CRS; assuming EPSG:4326 (WGS84). "
                    "If the data is in a projected CRS the derived bbox will be "
                    "wrong — set a CRS on the file. 'crosswalk stitch' needs "
                    "one.[/yellow]"
                )
            elif target_gdf.crs.to_epsg() != 4326:
                target_gdf = target_gdf.to_crs("EPSG:4326")
            xmin, ymin, xmax, ymax = (float(v) for v in target_gdf.total_bounds)

        valid_bbox = (
            xmin < xmax
            and ymin < ymax
            and xmin >= -180
            and xmax <= 180
            and ymin >= -90
            and ymax <= 90
        )
        if not valid_bbox:
            console.print(
                f"[red]Invalid WGS84 bbox: {xmin},{ymin},{xmax},{ymax} "
                "(expected xmin<xmax, ymin<ymax, lon in [-180,180], lat in [-90,90])[/red]"
            )
            raise typer.Exit(1)

        original_bbox = BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)
        fetch_bbox, effective_buffer = get_buffered_bbox(
            original_bbox, buffer_m, DEFAULT_OVERTURE_BUFFER_M
        )
        effective_release = release or settings.overture_release

        console.print(
            f"[blue]Fetching Overture segments for bbox "
            f"({xmin:.4f},{ymin:.4f},{xmax:.4f},{ymax:.4f})"
            + (f" +{effective_buffer:.0f}m buffer" if effective_buffer else "")
            + (f", release {effective_release}" if effective_release else ", latest release")
            + "...[/blue]"
        )

        seg_path = fetch_overture_segments(
            bbox=fetch_bbox,
            output_path=output,
            release=effective_release,
            original_bbox=original_bbox,
            buffer_m=effective_buffer,
        )
        console.print(f"[green]Saved Overture segments to {seg_path}[/green]")

        if connectors:
            conn_path = output.with_name(output.stem + "_connectors.parquet")
            conn_path = fetch_overture_connectors(
                bbox=fetch_bbox,
                output_path=conn_path,
                release=effective_release,
                original_bbox=original_bbox,
                buffer_m=effective_buffer,
            )
            console.print(f"[green]Saved Overture connectors to {conn_path}[/green]")

        local = clip_target if clip_target is not None else "<your_roads.parquet>"
        console.print(
            f"\nNext: [bold]crosswalk stitch -r {output} -t {local} -o bridge.parquet[/bold]"
        )

    @app.command()
    def train(
        ctx: typer.Context,
        labels_dir: Path = typer.Option(
            Path("labels"),
            "--labels",
            "-l",
            help="Labels directory (Hive-partitioned CSV format)",
        ),
        output: Path = typer.Option(
            Path("data/models/matcher_model_combined.joblib"),
            "--output",
            "-o",
            help="Output path for trained model",
        ),
        exclude_semantic: bool = typer.Option(
            False,
            "--exclude-semantic",
            help="Exclude semantic features (name_*, class_similarity) for geometry-only model",
        ),
        exclude_dataset: list[str] = typer.Option(
            [],
            "--exclude-dataset",
            "-x",
            help="Dataset(s) to exclude from training (for leave-one-out evaluation). Can be repeated.",
        ),
        exclude_features: list[str] = typer.Option(
            [],
            "--exclude-features",
            "-e",
            help="Feature(s) to exclude from training (for feature importance analysis). Can be repeated.",
        ),
        agent_weight: float = typer.Option(
            0.0,
            "--agent-weight",
            help="Weight for agent labels (0.0=ignore, 1.0=equal to human). Enables weak supervision.",
        ),
        min_agent_confidence: float = typer.Option(
            0.0,
            "--min-agent-confidence",
            help="Minimum confidence for including agent labels (0.0-1.0).",
        ),
        seed: int = typer.Option(
            42,
            "--seed",
            help="Shared seed for the grouped holdout split and XGBoost training.",
        ),
        refit_full: bool = typer.Option(
            False,
            "--refit-full",
            help="After measuring the holdout, refit on ALL the run's labels (holdout "
            "metrics are recorded in the artifact's training_metadata).",
        ),
        ship: bool = typer.Option(
            False,
            "--ship",
            help="Build the bundled model: implies --refit-full, writes "
            "src/crosswalk/_model/matcher_model_combined.joblib, and refuses a tree "
            "with tracked changes.",
        ),
        osm_examples: bool = typer.Option(
            True,
            "--osm-examples/--no-osm-examples",
            help="Also train on the automatic OSM-drift examples in labels/auto/osm_drift "
            "(training rows only; never in the holdout). The shipped model uses them.",
        ),
        include_holdout: bool = typer.Option(
            False,
            "--include-holdout",
            help="Also use the current holdout (crosswalk.evaluation.holdout): the test "
            "tiles, which are left out of training, the test split and the CV by default. "
            "The run warns and the artifact records holdout_included: true. It never brings "
            "back datasets reserved for a later holdout. --ship always trains on every "
            "label but the reserved datasets and refuses it.",
        ),
    ):
        """Train an ML model on labeled data.

        Loads labels from normalized format:
        - labels/human/dataset=*/data.csv (metadata)
        - labels/features/dataset=*/data.parquet (computed features)

        Leaves out the current holdout (crosswalk.evaluation.holdout; none since
        2026-12-11) and the reserved datasets. --ship builds the bundled model, which
        trains on every label but the reserved datasets (any current holdout included)
        after measuring its split; this default doesn't touch it.

        Examples:
            crosswalk train
            crosswalk train --labels labels -o data/models/my_model.joblib

            # Train geometry-only model (no name/class features)
            crosswalk train --exclude-semantic -o data/models/geom_only.joblib

            # Leave-one-out: train without Boston labels to test generalization
            crosswalk train -x us_boston_streets -o data/models/no_boston.joblib

            # Train with weak supervision from agent labels
            crosswalk train --agent-weight 0.5 --min-agent-confidence 0.7
        """
        from ..labeling.label_store import LabelStore
        from ..matching.ml import MLMatcher

        if not labels_dir.exists():
            console.print(f"[red]Labels directory not found: {labels_dir}[/red]")
            raise typer.Exit(1)

        # Check for normalized format (human labels + features)
        human_dir = labels_dir / "human"
        features_dir = labels_dir / "features"
        if not human_dir.exists() or not features_dir.exists():
            console.print(f"[red]Normalized label format not found in {labels_dir}[/red]")
            console.print(
                "[yellow]Expected normalized label format (labels/human/ + labels/features/).[/yellow]"
            )
            raise typer.Exit(1)

        # --ship trains on every label except the reserved datasets, holdout included,
        # exactly as before the holdout default existed; only development runs leave
        # the holdout out.
        from ..evaluation.holdout import check_no_holdout_city_overlap, holdout_record

        exclude_holdout = not (ship or include_holdout)
        if ship:
            _reject_options_with_ship(ctx, ["include_holdout"])
        else:
            if exclude_holdout:
                try:
                    check_no_holdout_city_overlap(labels_dir)
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                    raise typer.Exit(1) from exc
            _print_holdout_policy(include_holdout)

        console.print(f"[blue]Loading labels from {labels_dir}...[/blue]")
        if ship:
            df = LabelStore.load_all(labels_dir, skip_errors=False, purpose="ship")
        else:
            df = LabelStore.load_all(
                labels_dir,
                skip_errors=False,
                exclude_datasets=sorted(exclude_dataset) or None,
                include_holdout=include_holdout,
            )
        console.print(f"  Found {len(df)} labels from {df['dataset'].nunique()} datasets")

        if exclude_dataset:
            console.print(f"[yellow]Excluding datasets: {', '.join(exclude_dataset)}[/yellow]")

        if exclude_features:
            console.print(f"[yellow]Excluding features: {', '.join(exclude_features)}[/yellow]")

        if agent_weight > 0:
            console.print(
                f"[yellow]Including agent labels with weight={agent_weight}, "
                f"min_confidence={min_agent_confidence}[/yellow]"
            )

        # Train model
        model_type = "geometry-only" if exclude_semantic else "full"
        console.print(f"[blue]Training {model_type} model...[/blue]")
        if ship:
            _reject_options_with_ship(
                ctx,
                [
                    "output",
                    "exclude_semantic",
                    "exclude_dataset",
                    "exclude_features",
                    "agent_weight",
                    "min_agent_confidence",
                    "osm_examples",
                ],
            )
            _require_clean_tree_for_ship(labels_dir)
            from ..config import bundled_model_path

            output = bundled_model_path()
            refit_full = True
            console.print(f"[blue]Shipping: refit on all labels, writing {output}[/blue]")
        from ..labeling.osm_drift import osm_drift_path

        if osm_examples and not osm_drift_path(labels_dir).is_file():
            if ship:
                console.print(f"[red]--ship needs {osm_drift_path(labels_dir)}[/red]")
                raise typer.Exit(1)
            console.print(
                f"[yellow]No {osm_drift_path(labels_dir)}: training on human labels only[/yellow]"
            )
            osm_examples = False
        matcher = MLMatcher()
        metrics = matcher.train(
            labels_dir=labels_dir,
            test_size=0.2,
            binary=True,
            refit_full=refit_full,
            exclude_semantic=exclude_semantic,
            exclude_datasets=list(exclude_dataset) if exclude_dataset else None,
            exclude_features=list(exclude_features) if exclude_features else None,
            agent_weight=agent_weight,
            min_agent_confidence=min_agent_confidence,
            seed=seed,
            osm_examples=osm_examples,
            exclude_holdout=exclude_holdout,
        )
        if not ship:
            record = holdout_record(labels_dir, include_holdout)
            matcher.training_metadata["feature_study_holdout"] = record
            _print_holdout_record(record)

        # Save model
        output.parent.mkdir(parents=True, exist_ok=True)
        matcher.save_model(str(output))

        console.print(f"\n[green]Model saved to {output}[/green]")
        console.print(f"[green]Holdout accuracy: {metrics['test_accuracy']:.1%}[/green]")
        console.print(
            "[green]Training fingerprint: "
            f"{_model_training_sha256(metrics['training_metadata'])}"
            + (" (refit on all labels)" if metrics["training_metadata"].get("refit") else "")
            + "[/green]"
        )

    @app.command("export-spark-model")
    def export_spark_model(
        ctx: typer.Context,
        labels_dir: Path = typer.Option(
            Path("labels"),
            "--labels",
            "-l",
            help="Labels directory",
        ),
        output_dir: Path = typer.Option(
            Path("data/models/export"),
            "--output",
            "-o",
            help="Output directory for model.json + manifest.json",
        ),
        seed: int = typer.Option(
            42,
            "--seed",
            help="Shared seed for the grouped holdout split and XGBoost training.",
        ),
        ship: bool = typer.Option(
            False,
            "--ship",
            help="Build the bundled Spark model: refit on ALL labels (not the reserved "
            "datasets), write "
            "engine/crosswalk_engine/_model/spark_model.json + spark_manifest.json, regenerate "
            "the metrics block of docs/SPARK_MODEL_CARD.md, and refuse a tree with "
            "tracked changes.",
        ),
        include_holdout: bool = typer.Option(
            False,
            "--include-holdout",
            help="Without --ship: also train and measure on the current holdout "
            "(crosswalk.evaluation.holdout: the test tiles). Off by default, as for "
            "`train`; --ship always uses it, after measuring. The reserved datasets are "
            "never used.",
        ),
    ):
        """Train and export the engine's (Spark-portable) XGBoost model.

        Trains on config.ENGINE_MODEL_FEATURES: the 34 pair-local features of the 83
        (config.SPARK_PORTABLE_FEATURES) and the engine's 4 physical deltas. Training rows
        are the human labels and the engine's automatic OSM rows (labels/auto/osm_drift and
        labels/auto/osm_physical: weighted to total the human rows' weight, with physical
        values hidden on half of them). Exports XGBoost-native JSON for crosswalk_engine.

        Those 34 are a value-selected subset of the ~45 features computable from
        aligned geometry pairs alone; being omitted does not mean a feature is
        infeasible in Spark. See research/spark_feature_expansion_2026-08-07.md.

        Produces:
        - model.json: XGBoost native model
        - manifest.json: Feature list, hyperparameters, and metadata

        Examples:
            crosswalk export-spark-model
            crosswalk export-spark-model --labels labels -o data/models/export/
        """
        import json
        import os

        import numpy as np
        import xgboost as xgb

        from ..config import (
            ENGINE_MODEL_FEATURES,
            FEATURE_COLUMNS,
            SPARK_PORTABLE_FEATURES,
            SPARK_PORTABLE_XGB_PARAMS,
        )
        from ..matching.ml import MLMatcher
        from ..model_export import build_spark_model_manifest

        if not labels_dir.exists():
            console.print(f"[red]Labels directory not found: {labels_dir}[/red]")
            raise typer.Exit(1)

        # Determine features to exclude (everything not in SPARK_PORTABLE_FEATURES)
        exclude_features = [f for f in FEATURE_COLUMNS if f not in SPARK_PORTABLE_FEATURES]

        console.print(
            f"[blue]Training the engine model ({len(ENGINE_MODEL_FEATURES)} features)...[/blue]"
        )
        console.print(
            f"[dim]Excluding {len(exclude_features)} features requiring topology/graph/spatial-index[/dim]"
        )

        from ..evaluation.holdout import check_no_holdout_city_overlap, holdout_record

        # As for `train`: a development export leaves the current holdout out of
        # training and of the measured split; --ship refits on it after measuring.
        exclude_holdout = not (ship or include_holdout)
        if not ship:
            if exclude_holdout:
                try:
                    check_no_holdout_city_overlap(labels_dir)
                except ValueError as exc:
                    console.print(f"[red]{exc}[/red]")
                    raise typer.Exit(1) from exc
            _print_holdout_policy(include_holdout)

        card = Path(__file__).resolve().parents[3] / "docs" / "SPARK_MODEL_CARD.md"
        if ship:
            _reject_options_with_ship(ctx, ["output_dir", "include_holdout"])
            _require_clean_tree_for_ship(labels_dir)
            if not card.is_file():
                console.print(f"[red]--ship needs the model card at {card}[/red]")
                raise typer.Exit(1)

        from ..labeling.osm_physical import engine_osm_examples_present

        osm_examples = engine_osm_examples_present(labels_dir)
        if not osm_examples:
            if ship:
                console.print(
                    f"[red]--ship needs the engine's OSM examples under {labels_dir}/auto "
                    "(osm_drift and osm_physical)[/red]"
                )
                raise typer.Exit(1)
            console.print(
                f"[yellow]No engine OSM examples under {labels_dir}/auto: "
                "training on human labels only[/yellow]"
            )

        # Train with Spark-portable hyperparams (tuned for the 34-feature subset)
        matcher = MLMatcher()
        metrics = matcher.train(
            labels_dir=labels_dir,
            test_size=0.2,
            binary=True,
            exclude_features=exclude_features,
            seed=seed,
            refit_full=ship,
            osm_examples=osm_examples,
            engine_physical=True,
            exclude_holdout=exclude_holdout,
            **SPARK_PORTABLE_XGB_PARAMS,
        )
        if not ship:
            record = holdout_record(labels_dir, include_holdout)
            matcher.training_metadata["feature_study_holdout"] = record
            _print_holdout_record(record)

        # Export
        if ship:
            from ..config import bundled_spark_manifest_path, bundled_spark_model_path

            model_out = bundled_spark_model_path()
            manifest_out = bundled_spark_manifest_path()
        else:
            output_dir.mkdir(parents=True, exist_ok=True)
            model_out = output_dir / "model.json"
            manifest_out = output_dir / "manifest.json"
        # Isotonic calibration knots make the artifact calibration-ready. The
        # consumer still owns applying them and fitting calibrated thresholds.
        manifest = build_spark_model_manifest(matcher)
        card_text = None
        if ship:
            # Render the card before writing any artifact, so a broken card can't
            # leave _model/ half-updated.
            from ..model_export import render_model_card

            try:
                card_text = render_model_card(card.read_text(encoding="utf-8"), manifest)
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(1) from exc

        matcher.model.get_booster().save_model(str(model_out))
        model_size_kb = os.path.getsize(model_out) / 1024
        # The manifest's digest is of the booster's JSON; it must be this file's.
        from crosswalk_engine.model import MODEL_DIGEST_KEY, model_digest

        if manifest[MODEL_DIGEST_KEY] != model_digest(model_out.read_bytes()):
            console.print(f"[red]{model_out} isn't the booster the manifest describes[/red]")
            raise typer.Exit(1)
        with open(manifest_out, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
            f.write("\n")
        if card_text is not None:
            card.write_text(card_text, encoding="utf-8")
            console.print(f"  regenerated the metrics block of {card}")

        # Verify the exported model loads and predicts
        console.print("[blue]Verifying exported model...[/blue]")
        booster = xgb.Booster()
        booster.load_model(str(model_out))
        test_data = xgb.DMatrix(
            np.zeros((1, len(matcher.feature_names)), dtype=np.float32),
            feature_names=matcher.feature_names,
        )
        pred = booster.predict(test_data)
        if len(pred) != 1:
            console.print(
                "[red]Model verification failed: prediction returned unexpected shape[/red]"
            )
            raise typer.Exit(1)

        console.print(f"\n[green]Exported to {model_out.parent}/[/green]")
        console.print(f"  {model_out.name}: {model_size_kb:.0f} KB")
        console.print(f"  {manifest_out.name}: {len(matcher.feature_names)} features")
        suffix = " (reporting model)" if ship else ""
        console.print(
            f"  CV F1{suffix}: {metrics['cv_f1_mean']:.4f} ± {metrics.get('cv_f1_std', 0):.4f}"
        )
        console.print(f"  Holdout accuracy{suffix}: {metrics['test_accuracy']:.1%}")

    @app.command("eval")
    def eval_model(
        ctx: typer.Context,
        model: Path = typer.Option(
            None,
            "--model",
            "-m",
            help="Path to an existing trained model to score on its own training-time holdout",
        ),
        labels_dir: Path = typer.Option(
            Path("labels"),
            "--labels",
            "-l",
            help="Labels directory (Hive-partitioned CSV format)",
        ),
        output_dir: Path = typer.Option(
            Path("benchmarks"),
            "--output",
            "-o",
            help="Output directory for benchmark results",
        ),
        folds: int = typer.Option(
            5,
            "--folds",
            "-k",
            help="With --scheme seg|spatial: number of folds",
        ),
        seed: int = typer.Option(
            42,
            "--seed",
            "-s",
            help="With --model: holdout split seed, used only if the artifact records no "
            "split (default 42). With --scheme: the first seed, from which --seeds count up; "
            "--scheme without --seed starts at 0, not 42.",
            show_default=False,
        ),
        skip_save: bool = typer.Option(
            False,
            "--skip-save",
            help="Skip saving results to CSV (just print)",
        ),
        by_dataset: bool = typer.Option(
            True,
            "--by-dataset/--overall",
            help="With --model: show metrics broken down by dataset",
        ),
        dataset: list[str] = typer.Option(
            [],
            "--dataset",
            "-d",
            help="With --model: only evaluate on specific dataset(s). Can be repeated.",
        ),
        scheme: str | None = typer.Option(
            None,
            "--scheme",
            help="Grouped evaluation harness: seg, spatial, lodo, locity, locountry or loro "
            "(leave-one-region-out, the headline). Out-of-fold scores with pooled, "
            "per-dataset and per-region metrics and region-bootstrap CIs.",
        ),
        feature_set: str = typer.Option(
            "full",
            "--feature-set",
            help="With --scheme: full (the 83, with DEFAULT_XGB_PARAMS) or spark (the engine's 38 and its "
            "automatic OSM training rows under lodo/locity/locountry/loro, with SPARK_PORTABLE_XGB_PARAMS, as the shipped Spark model is fitted).",
        ),
        seeds: int = typer.Option(
            1, "--seeds", help="With --scheme: average out-of-fold scores over this many seeds."
        ),
        freeze_manifest: bool = typer.Option(
            False,
            "--freeze-manifest",
            help="With --scheme seg|spatial: write eval/manifests/<scheme>-k<folds>.json from the "
            "current labels (version bumps when assignments change).",
        ),
        stitch: str | None = typer.Option(
            None,
            "--stitch",
            help="Stitch gate: run the engine path that ships (score_pairs, then pick_links) "
            "on this dataset, score its links against labels/stitching and apply the floors "
            "in crosswalk/evaluation/stitch_gate.toml. Exits 1 on a regression. Needs the "
            "dataset under data/raw.",
        ),
        picker: str = typer.Option(
            "engine",
            "--picker",
            help="With --stitch: engine (the default, gated) or lab (crosswalk stitch with "
            "the grouping optimizer; metrics only, for comparison).",
        ),
        workers: int = typer.Option(
            8, "--workers", "-w", help="With --stitch: processes for scoring."
        ),
        save_run: Path | None = typer.Option(
            None,
            "--save-run",
            help="With --stitch: also write the links (bridge.parquet) and groups to this "
            "directory.",
        ),
        include_holdout: bool = typer.Option(
            False,
            "--include-holdout",
            help="Also use the current holdout (crosswalk.evaluation.holdout): the test "
            "tiles, left out by default. The run warns and records holdout_included: true. "
            "With --model, a model that trained without the test tiles is also scored on "
            "every test-tile row, reported on its own. It never brings back datasets "
            "reserved for a later holdout. --stitch refuses it: stitching labels have no "
            "test tiles.",
        ),
    ):
        """Evaluate ML model performance with the grouped harness or on a model's holdout.

        --scheme runs the grouped out-of-fold harness (roadmap 0.3); loro
        (leave one region out) is the headline. --model scores an existing
        trained model on its own training-time holdout. --stitch runs the stitch
        gate on one dataset. One of the three is required.

        All three leave out any datasets reserved for a later holdout, and the
        current holdout (crosswalk.evaluation.holdout: the test tiles since 2026-12-12)
        unless --include-holdout is passed.

        Examples:
            # Grouped evaluation harness (roadmap 0.3)
            crosswalk eval --scheme loro
            crosswalk eval --scheme lodo --feature-set spark --seeds 3
            crosswalk eval --scheme seg -k 10
            crosswalk eval --scheme seg --freeze-manifest

            # Evaluate an existing model (single holdout)
            crosswalk eval --model data/models/matcher_model.joblib
            crosswalk eval -m data/models/combined.joblib -d us_boston_streets

            # Stitch gate (engine path; exits 1 on a regression)
            crosswalk eval --stitch us_boston_streets
            crosswalk eval --stitch us_boston_streets --picker lab
        """
        stitch_only = _explicit_options(ctx, ["picker", "workers", "save_run"])
        if stitch is not None:
            others = _explicit_options(
                ctx,
                [
                    "model",
                    "scheme",
                    "dataset",
                    "folds",
                    "seed",
                    "seeds",
                    "feature_set",
                    "freeze_manifest",
                    "by_dataset",
                    "output_dir",
                    "skip_save",
                ],
            )
            if others:
                console.print(f"[red]--stitch can't be combined with {others}[/red]")
                raise typer.Exit(1)
            if picker not in ("engine", "lab"):
                console.print("[red]--picker must be engine or lab[/red]")
                raise typer.Exit(1)
            _stitch_eval(
                dataset=stitch,
                labels_dir=labels_dir,
                picker=picker,
                workers=workers,
                save_run=save_run,
                include_holdout=include_holdout,
            )
            return
        if stitch_only:
            console.print(f"[red]These options need --stitch: {stitch_only}[/red]")
            raise typer.Exit(1)
        if scheme is not None:
            if model is not None or dataset:
                console.print("[red]--scheme can't be combined with --model or --dataset[/red]")
                raise typer.Exit(1)
            ignored = _explicit_options(ctx, ["by_dataset"])
            if ignored:
                console.print(f"[red]--scheme doesn't use {ignored}[/red]")
                raise typer.Exit(1)
            if scheme not in ("seg", "spatial") and _explicit_options(ctx, ["folds"]):
                console.print("[red]--folds only applies to --scheme seg or spatial[/red]")
                raise typer.Exit(1)
            _harness_eval(
                labels_dir=labels_dir,
                scheme=scheme,
                feature_set=feature_set,
                seeds=seeds,
                # The harness's first seed is 0 unless --seed is given explicitly (its
                # default, 42, is the --model split seed).
                first_seed=seed if _explicit_options(ctx, ["seed"]) else 0,
                k=folds,
                freeze=freeze_manifest,
                output_dir=output_dir,
                skip_save=skip_save,
                include_holdout=include_holdout,
            )
            return
        harness_only = _explicit_options(ctx, ["feature_set", "seeds", "freeze_manifest", "folds"])
        if harness_only:
            console.print(f"[red]These options need --scheme: {harness_only}[/red]")
            raise typer.Exit(1)
        if model is None:
            console.print(
                "[red]Pass --scheme (e.g. --scheme loro, the headline), --model or --stitch. "
                "The old default segment CV and --loo were removed; --scheme replaces them.[/red]"
            )
            raise typer.Exit(1)
        _eval_existing_model(
            model=model,
            labels_dir=labels_dir,
            by_dataset=by_dataset,
            dataset=dataset,
            seed=seed,
            output_dir=output_dir,
            skip_save=skip_save,
            include_holdout=include_holdout,
        )

    @app.command()
    def backfill(
        labels_dir: Path = typer.Option(
            Path("labels"),
            "--labels",
            "-l",
            help="Directory containing labels",
        ),
        data_dir: Path = typer.Option(
            Path("data/raw"),
            "--data-dir",
            "-d",
            help="Directory containing source data files",
        ),
        dry_run: bool = typer.Option(
            False,
            "--dry-run",
            help="Show what would be done without making changes",
        ),
        skip_missing: bool = typer.Option(
            True,
            "--skip-missing/--fail-missing",
            help="Skip pairs with missing source data",
        ),
        include_agent: bool = typer.Option(
            False,
            "--include-agent",
            help="Also backfill agent labels (by default only human labels are processed)",
        ),
        agent_only: bool = typer.Option(
            False,
            "--agent-only",
            help="Only backfill agent labels (skip human)",
        ),
        missing_only: bool = typer.Option(
            False,
            "--missing-only",
            help="Only compute features for labels without any features (skip existing)",
        ),
        unmark_snapshot: bool = typer.Option(
            False,
            "--unmark-snapshot",
            help="Allow a live backfill to replace snapshot features (removes their "
            "snapshot.json markers). Without it, a live backfill refuses snapshot partitions.",
        ),
        require_stored_data: bool = typer.Option(
            False,
            "--require-stored-data",
            help="Reject pairs without stored geometries (no fallback to raw data)",
        ),
        only_datasets: list[str] = typer.Option(
            None,
            "--dataset",
            "-D",
            help="Only backfill these datasets (repeatable).",
        ),
        snapshot: Path | None = typer.Option(
            None,
            "--snapshot",
            help="Compute features only from this pinned snapshot directory "
            "(see `crosswalk snapshot build`). Verifies the manifest hashes, never "
            "fetches, ignores stored topology unless --stored-topology, and does not "
            "write back to labels/data.",
        ),
        auto_fetch: bool = typer.Option(
            False,
            "--auto-fetch/--no-auto-fetch",
            help="Fetch the current Overture release when a dataset's file is missing "
            "from --data-dir. Off by default: features would silently come from "
            "a different release than the rest of the store.",
        ),
        stored_topology: bool | None = typer.Option(
            None,
            "--stored-topology/--no-stored-topology",
            help="Override computed topology with values stored in labels/data. "
            "Default: on without --snapshot, off with it.",
        ),
    ):
        """Recompute features for human labels using current feature computation code.

        By default, this recomputes ALL features for all human labels to ensure
        consistency when feature computation logic changes or new features are added.

        Use --include-agent to also process agent labels.
        Use --missing-only to only compute features for labels that don't have any.

        Use this after:
        - Adding new features to the ML pipeline
        - Changing feature computation logic
        - Adding new labels via the UI (with --missing-only)

        Examples:
            crosswalk backfill --dry-run       # Preview what would be recomputed
            crosswalk backfill                 # Recompute all human label features
            crosswalk backfill --include-agent # Also include agent labels
            crosswalk backfill --missing-only  # Only compute for labels without features
            crosswalk backfill -D us_boston_streets -D us_seattle_sidewalks
            crosswalk backfill --snapshot data/snapshots/S1 --include-agent
        """
        from ..labeling.snapshot import SnapshotError, load_snapshot

        snapshot_manifest = None
        if snapshot is not None:
            if auto_fetch:
                raise typer.BadParameter("--auto-fetch cannot be used with --snapshot")
            if missing_only:
                raise typer.BadParameter(
                    "--missing-only cannot be used with --snapshot: a partition must come "
                    "from one snapshot"
                )
            if unmark_snapshot:
                raise typer.BadParameter("--unmark-snapshot cannot be used with --snapshot")
            if Path(data_dir) != Path("data/raw"):
                raise typer.BadParameter("--data-dir cannot be used with --snapshot")
            try:
                snapshot_manifest = load_snapshot(snapshot)
            except SnapshotError as e:
                console.print(f"[red]Error: {e}[/red]")
                raise typer.Exit(1) from e
            if snapshot_manifest.params.get("radius_m") is not None:
                from ..labeling.snapshot import labels_data_sha256

                stale = [
                    ds
                    for ds, digest in snapshot_manifest.labels_data_sha256.items()
                    if labels_data_sha256(Path(labels_dir) / "data", ds) != digest
                ]
                if stale:
                    console.print(
                        "[red]Error: labels/data changed since this clipped snapshot was "
                        f"built ({', '.join(stale[:5])}); new pairs may fall outside the "
                        "clip. Rebuild the snapshot.[/red]"
                    )
                    raise typer.Exit(1)
            data_dir = Path(snapshot)
            console.print(
                f"[blue]Snapshot {snapshot_manifest.snapshot_id}: "
                f"{len(snapshot_manifest.datasets)} datasets, files verified[/blue]"
            )
        if stored_topology is None:
            stored_topology = snapshot is None
        write_back = snapshot is None

        # Label migration onto this snapshot (labels/migrations/<id>.parquet, from
        # `crosswalk snapshot migrate`): parked pairs get no features, carried and
        # re-id'd pairs are computed purely from the snapshot's own features.
        migration_lookup: dict[tuple[str, str, str], tuple[str, str] | None] | None = None
        migration_sha256 = None
        migration_pairs_sha256: dict[str, str | None] = {}
        if snapshot_manifest is not None:
            from ..labeling.migration import PARK, load_migration, migration_path
            from ..labeling.snapshot import MANIFEST_NAME, sha256_file

            try:
                mig = load_migration(
                    Path(labels_dir),
                    snapshot_manifest.snapshot_id,
                    sha256_file(Path(snapshot) / MANIFEST_NAME),
                )
            except ValueError as e:
                console.print(f"[red]Error: {e}[/red]")
                raise typer.Exit(1) from e
            if mig is not None:
                if stored_topology:
                    raise typer.BadParameter(
                        "--stored-topology cannot be used with a label migration: migrated "
                        "pairs are computed from the snapshot only"
                    )
                migration_sha256 = sha256_file(
                    migration_path(Path(labels_dir), snapshot_manifest.snapshot_id)
                )
                migration_pairs_sha256 = mig.attrs["summary"].get("pairs_sha256", {})
                migration_lookup = {
                    (r.dataset, str(r.gers_id), str(r.target_id)): (
                        None if r.status == PARK else (str(r.s1_gers_id), str(r.s1_target_id))
                    )
                    for r in mig.itertuples(index=False)
                }
                n_park = sum(v is None for v in migration_lookup.values())
                console.print(
                    f"[blue]Label migration: {len(migration_lookup)} pairs, {n_park} parked[/blue]"
                )

        from ..labeling.feature_store import FeatureStore
        from ..labeling.label_store import LabelStore

        labels_dir = Path(labels_dir)
        human_dir = labels_dir / "human"
        agent_dir = labels_dir / "agent"
        features_dir = labels_dir / "features"

        # Determine what to process based on flags
        process_human = not agent_only
        process_agent = include_agent or agent_only

        # Collect all labels to process
        all_label_keys = set()
        label_sources = {}  # Track which source each key came from

        if process_human:
            if human_dir.exists():
                console.print("[blue]Loading human labels...[/blue]")
                human_labels = LabelStore.load_human_labels(human_dir, purpose="backfill")
                if len(human_labels) > 0:
                    human_keys = set(
                        zip(
                            human_labels["gers_id"],
                            human_labels["target_id"],
                            human_labels["dataset"],
                        )
                    )
                    console.print(
                        f"  Found {len(human_labels)} human labels across {human_labels['dataset'].nunique()} datasets"
                    )
                    all_label_keys.update(human_keys)
                    for k in human_keys:
                        label_sources[k] = "human"
                else:
                    console.print("  [yellow]No human labels found[/yellow]")
            else:
                console.print(f"  [yellow]Human labels directory not found: {human_dir}[/yellow]")

        if process_agent:
            if agent_dir.exists():
                console.print("[blue]Loading agent labels...[/blue]")
                agent_labels = LabelStore.load_agent_labels(agent_dir, purpose="backfill")
                if len(agent_labels) > 0:
                    agent_keys = set(
                        zip(
                            agent_labels["gers_id"],
                            agent_labels["target_id"],
                            agent_labels["dataset"],
                        )
                    )
                    console.print(
                        f"  Found {len(agent_labels)} agent labels across {agent_labels['dataset'].nunique()} datasets"
                    )
                    all_label_keys.update(agent_keys)
                    for k in agent_keys:
                        if k not in label_sources:  # Don't overwrite human
                            label_sources[k] = "agent"
                else:
                    console.print("  [yellow]No agent labels found[/yellow]")
            else:
                console.print(f"  [yellow]Agent labels directory not found: {agent_dir}[/yellow]")

        if len(all_label_keys) == 0:
            console.print("[yellow]No labels found to process.[/yellow]")
            raise typer.Exit(0)

        if only_datasets:
            wanted = set(only_datasets)
            available = {d for _, _, d in all_label_keys}
            unknown = wanted - available
            if unknown:
                console.print(
                    f"  [yellow]No labels found for: {', '.join(sorted(unknown))}[/yellow]"
                )
            all_label_keys = {k for k in all_label_keys if k[2] in wanted}
            console.print(
                f"  Filtered to {len(all_label_keys)} labels in {len(wanted & available)} datasets"
            )

        # Determine which labels to process
        if missing_only:
            # Only compute for labels without any features
            console.print("[blue]Loading existing features...[/blue]")
            existing_features = FeatureStore.load_all(features_dir, purpose="backfill")

            if len(existing_features) > 0:
                existing_keys = set(
                    zip(
                        existing_features["gers_id"],
                        existing_features["target_id"],
                        existing_features["dataset"],
                    )
                )
                console.print(f"  Found {len(existing_keys)} existing feature records")
            else:
                existing_keys = set()
                console.print("  No existing features found")

            keys_to_process = all_label_keys - existing_keys
            action_verb = "missing"
        else:
            # Recompute all features (default)
            keys_to_process = all_label_keys
            action_verb = "total"

        if snapshot_manifest is None and not unmark_snapshot:
            from ..labeling.feature_store import SNAPSHOT_MARKER, SNAPSHOT_WORKFLOW

            marked = sorted(
                {d for _g, _t, d in keys_to_process}
                & {
                    p.parent.name.split("=", 1)[1]
                    for p in Path(features_dir).glob(f"dataset=*/{SNAPSHOT_MARKER}")
                }
            )
            if marked:
                console.print(
                    f"[red]Error: {len(marked)} feature partitions hold snapshot features "
                    f"(e.g. {marked[:3]}); a live backfill would replace them and give "
                    f"parked labels live features. {SNAPSHOT_WORKFLOW}[/red]"
                )
                raise typer.Exit(1)

        # Count by source
        human_count = sum(1 for k in keys_to_process if label_sources.get(k) == "human")
        agent_count = sum(1 for k in keys_to_process if label_sources.get(k) == "agent")
        console.print(
            f"  {len(keys_to_process)} {action_verb} labels to process ({human_count} human, {agent_count} agent)"
        )

        if len(keys_to_process) == 0:
            if missing_only:
                console.print("[green]All labels already have features.[/green]")
            else:
                console.print("[yellow]No labels to process.[/yellow]")
            raise typer.Exit(0)

        if dry_run:
            console.print("\n[yellow][DRY RUN] Would compute features for:[/yellow]")
            # Group by dataset for summary
            by_dataset_summary = {}
            for _gers_id, _target_id, ds in keys_to_process:
                by_dataset_summary[ds] = by_dataset_summary.get(ds, 0) + 1

            for ds, count in sorted(by_dataset_summary.items()):
                console.print(f"  {ds}: {count} pairs")
            console.print("\n[yellow]Run without --dry-run to compute features.[/yellow]")
            raise typer.Exit(0)

        # Import heavy dependencies only when needed
        import geopandas as gpd
        import pandas as pd

        from ..blocking.spatial_index import CandidatePair
        from ..features.compute import precompute_graphlet_features
        from ..features.pipeline import prepare_worker_data
        from ..filenames import find_overture_segments, find_target_file
        from ..matching.ml import _compute_feature_chunk, _init_worker
        from ..utils.geometry import filter_to_linestrings, flatten_to_linestring

        # Process by dataset - get unique datasets from keys to process
        datasets = sorted(set(d for _, _, d in keys_to_process))
        total_computed = 0
        total_skipped = 0
        total_errored = 0

        if snapshot_manifest is not None:
            outside = [ds for ds in datasets if ds not in snapshot_manifest.datasets]
            if outside:
                console.print(
                    f"[red]Error: snapshot {snapshot_manifest.snapshot_id} does not cover: "
                    f"{', '.join(outside)}. Rebuild it, or pass -D for covered datasets.[/red]"
                )
                raise typer.Exit(1)

        for ds in datasets:
            # Sorted: keys_to_process is a set, and with stored topology, pairs that
            # share a target segment overwrite one slot in order, so set (hash)
            # order made native target degree vary between runs.
            dataset_keys = sorted((g, t) for g, t, d in keys_to_process if d == ds)
            if not dataset_keys:
                continue

            console.print(f"\n[blue]Processing {ds} ({len(dataset_keys)} pairs)...[/blue]")

            # Load source data. A snapshot names its files in the manifest (and has
            # verified their hashes); never resolve by globbing the directory.
            if snapshot_manifest is not None:
                entry = snapshot_manifest.datasets[ds]
                overture_path = data_dir / entry["overture"]
                target_path = data_dir / entry["target"] if entry.get("target") else None
            else:
                overture_path = find_overture_segments(data_dir, ds)
                target_path = find_target_file(data_dir, ds)

            if overture_path is None:
                if not auto_fetch:
                    console.print(
                        f"  [red]Error: no Overture segments for {ds} in {data_dir}. "
                        "Fetch them explicitly (`crosswalk fetch reference`) or pass "
                        "--auto-fetch.[/red]"
                    )
                    raise typer.Exit(1)
                overture_path = _auto_fetch_overture(ds, data_dir)
                if overture_path is None:
                    console.print(
                        f"  [red]Error: Overture data not found and auto-fetch failed "
                        f"(no dataset config for '{ds}')[/red]"
                    )
                    raise typer.Exit(1)

            if target_path is None and not skip_missing:
                console.print("  [red]Error: Target data not found[/red]")
                raise typer.Exit(1)

            # Load and prepare data
            console.print(f"  Loading Overture from {overture_path.name}...")
            ref_gdf = gpd.read_parquet(overture_path)
            ref_gdf = filter_to_linestrings(ref_gdf, source_name="reference")
            ref_gdf["id"] = ref_gdf["id"].astype(str)
            ref_lookup = ref_gdf.set_index("id")

            # Project reference to UTM. A snapshot pins the zone its full source
            # selects, so a clipped snapshot projects exactly like the original.
            pinned_epsg = (
                snapshot_manifest.utm_epsg.get(overture_path.name)
                if snapshot_manifest is not None
                else None
            )
            if pinned_epsg is not None:
                from pyproj import CRS

                utm_crs = CRS.from_epsg(pinned_epsg)
                ref_gdf_proj = ref_gdf.to_crs(utm_crs)
            elif ref_gdf.crs is not None and ref_gdf.crs.is_geographic:
                utm_crs = ref_gdf.estimate_utm_crs()
                ref_gdf_proj = ref_gdf.to_crs(utm_crs)
            else:
                utm_crs = ref_gdf.crs
                ref_gdf_proj = ref_gdf

            # Load target raw data if available (not required when stored geometries exist)
            if target_path is not None:
                console.print(f"  Loading target from {target_path.name}...")
                target_gdf = gpd.read_parquet(target_path)
                target_gdf = filter_to_linestrings(target_gdf, source_name="target")
                target_gdf["id"] = target_gdf["id"].astype(str)
                target_lookup = target_gdf.set_index("id")
                target_gdf_proj = (
                    target_gdf.to_crs(utm_crs) if utm_crs != target_gdf.crs else target_gdf
                )
            else:
                console.print(
                    "  [yellow]Target data not found - using stored geometries only[/yellow]"
                )
                target_gdf = None
                target_gdf_proj = None
                target_lookup = None

            # Initialize feature store and data store for this dataset. A snapshot
            # backfill rebuilds the partition so every row comes from the snapshot.
            feature_store = FeatureStore(ds, features_dir=features_dir)
            if snapshot_manifest is not None:
                feature_store.clear()

            # Load stored pair data (geometries captured at labeling time)
            # This is critical because target IDs are not stable across data refreshes
            from ..labeling.data_store import DataStore

            data_store = DataStore(ds, data_dir=labels_dir / "data")
            has_stored_data = len(data_store.gdf) > 0
            if has_stored_data:
                console.print(
                    f"  Using stored geometries from labels/data ({len(data_store.gdf)} pairs)"
                )
            else:
                console.print("  [yellow]No stored geometries - using raw data lookup[/yellow]")

            computed = 0
            skipped = 0
            errored = 0
            used_stored = 0
            used_lookup = 0
            no_stored_rejected = 0
            n_parked = 0
            n_unmapped = 0
            if migration_lookup is not None:
                from ..labeling.migration import pairs_digest

                if pairs_digest(labels_dir / "data", ds) != migration_pairs_sha256.get(ds):
                    console.print(
                        f"[red]Error: {ds}: stored pairs (labels/data keys or geometry) changed "
                        "since `crosswalk snapshot migrate`; re-run it[/red]"
                    )
                    raise typer.Exit(1)
            # snapshot key -> label key, for pairs a migration re-ids
            label_key_of: dict[tuple[str, str], tuple[str, str]] = {}

            # --- Phase 1: Resolve geometries for all labeled pairs ---
            # Collect stored target geometries for building the augmented target GDF
            resolved_pairs = []  # list of (gers_id, target_id, pair_data)
            stored_target_overrides = {}  # target_id -> WGS84 geometry
            stored_target_attrs = {}  # target_id -> attribute dict (for segments not in raw data)
            stored_ref_overrides = {}  # gers_id -> WGS84 geometry (refs gone from current release)
            stored_ref_attrs = {}  # gers_id -> attribute dict for those refs

            for gers_id, target_id in dataset_keys:
                if migration_lookup is not None:
                    key = (ds, str(gers_id), str(target_id))
                    if key not in migration_lookup:
                        n_unmapped += 1
                        skipped += 1
                        continue
                    mapped = migration_lookup[key]
                    if mapped is None:
                        n_parked += 1
                        skipped += 1
                        continue
                    s_gid, s_tid = mapped
                    if (
                        s_gid not in ref_lookup.index
                        or target_lookup is None
                        or s_tid not in target_lookup.index
                    ):
                        console.print(
                            f"[red]Error: migration maps {ds} {gers_id}/{target_id} to "
                            f"{s_gid}/{s_tid}, which the snapshot lacks[/red]"
                        )
                        raise typer.Exit(1)
                    label_key_of[(s_gid, s_tid)] = (str(gers_id), str(target_id))
                    used_lookup += 1
                    resolved_pairs.append((s_gid, s_tid, None))
                    continue

                pair_data = None
                used_stored_for_pair = False

                if has_stored_data:
                    pair_data = data_store.get_pair(gers_id, target_id)
                    if pair_data is not None:
                        stored_ref = pair_data.get("ref_geometry")
                        stored_target = pair_data.get("target_geometry")
                        if stored_ref is not None and stored_target is not None:
                            used_stored_for_pair = True

                if not used_stored_for_pair:
                    if require_stored_data:
                        no_stored_rejected += 1
                        skipped += 1
                        continue
                    if (
                        gers_id not in ref_lookup.index
                        or target_lookup is None
                        or target_id not in target_lookup.index
                    ):
                        skipped += 1
                        continue
                    used_lookup += 1
                    logger.debug(
                        "Backfill fallback lookup: gers_id=%s target_id=%s", gers_id, target_id
                    )
                else:
                    used_stored += 1
                    # Normalize stored geometries the same way the load boundary
                    # (filter_to_linestrings) does: a stored MultiLineString would
                    # otherwise reach the sibling search unflattened and error-NaN
                    # the pair (there are 0 today, but this closes the gap the raw
                    # data.parquet override path would otherwise leave open).
                    stored_target_overrides[target_id] = flatten_to_linestring(
                        pair_data["target_geometry"]
                    )
                    if target_lookup is None or target_id not in target_lookup.index:
                        target_names = pair_data.get("target_names")
                        stored_target_attrs[target_id] = {
                            "names": target_names,
                            "names_lr": pair_data.get("target_names_lr"),
                            "class": pair_data.get("target_class"),
                            "subclass": pair_data.get("target_subclass"),
                        }
                    # GERS ids churn across Overture releases: a labeled gers_id may
                    # no longer exist in the current release. Fall back to the stored
                    # reference geometry so the pair stays resolvable (mirrors the
                    # target-side augmentation below).
                    if str(gers_id) not in ref_lookup.index:
                        stored_ref_overrides[gers_id] = flatten_to_linestring(
                            pair_data["ref_geometry"]
                        )
                        stored_ref_attrs[gers_id] = {
                            "names": pair_data.get("ref_names"),
                            "names_lr": pair_data.get("ref_names_lr"),
                            "class": pair_data.get("ref_class"),
                            "subclass": pair_data.get("ref_subclass"),
                        }

                resolved_pairs.append((gers_id, target_id, pair_data))

            if not resolved_pairs:
                if migration_lookup is not None:
                    reason = f"{n_parked} parked, {n_unmapped} not in the migration"
                else:
                    reason = "IDs not in data"
                if no_stored_rejected > 0:
                    reason += f", {no_stored_rejected} rejected (no stored data)"
                console.print(f"  [yellow]Skipped all {skipped} pairs ({reason})[/yellow]")
                if snapshot_manifest is not None:
                    # Every partition must say which snapshot it is: a dataset
                    # with nothing to compute gets an empty, marked partition
                    # (never a stale live one that training would join).
                    from ..labeling.snapshot import feature_marker

                    feature_store.clear()
                    feature_store.save(
                        snapshot_marker=feature_marker(
                            snapshot,
                            snapshot_manifest,
                            ds,
                            labels_dir / "data",
                            n_rows=0,
                            n_skipped=skipped,
                            stored_topology=stored_topology,
                            migration_sha256=migration_sha256,
                            n_parked=n_parked,
                        )
                    )
                    console.print(f"  [yellow]{ds}: wrote an empty snapshot partition[/yellow]")
                total_skipped += skipped
                continue

            # --- Phase 2: Build augmented target GeoDataFrame ---
            # Start with full raw target (for sibling contexts, spatial index, topology),
            # then override/append stored geometries for labeled pairs
            if target_gdf_proj is not None:
                augmented_target = target_gdf_proj.copy()
            else:
                augmented_target = gpd.GeoDataFrame(
                    {"id": pd.Series(dtype=str)},
                    geometry=gpd.GeoSeries([], crs=utm_crs),
                )

            target_id_set = (
                set(augmented_target["id"].astype(str)) if len(augmented_target) > 0 else set()
            )

            # Override geometry for stored-data targets already in raw data
            override_ids = [tid for tid in stored_target_overrides if tid in target_id_set]
            if override_ids:
                override_geoms = gpd.GeoSeries(
                    [stored_target_overrides[tid] for tid in override_ids],
                    crs="EPSG:4326",
                ).to_crs(utm_crs)
                for tid, geom in zip(override_ids, override_geoms):
                    mask = augmented_target["id"].astype(str) == tid
                    augmented_target.loc[mask, "geometry"] = geom

            # Append new rows for stored-data targets not in raw data
            append_ids = [tid for tid in stored_target_attrs if tid not in target_id_set]
            if append_ids:
                append_geoms = gpd.GeoSeries(
                    [stored_target_overrides[tid] for tid in append_ids],
                    crs="EPSG:4326",
                ).to_crs(utm_crs)
                append_rows = []
                for tid, geom in zip(append_ids, append_geoms):
                    row = {"id": tid, "geometry": geom}
                    row.update(stored_target_attrs[tid])
                    append_rows.append(row)
                new_gdf = gpd.GeoDataFrame(append_rows, geometry="geometry", crs=utm_crs)
                augmented_target = pd.concat([augmented_target, new_gdf], ignore_index=True)

            # --- Phase 2b: Augment reference GDF with stored geometries for
            # gers_ids that vanished from the current Overture release ---
            # Append-only: refs still present in the release keep their live
            # geometry/attributes; only churned ids fall back to stored data.
            if stored_ref_overrides:
                ref_append_geoms = gpd.GeoSeries(
                    list(stored_ref_overrides.values()),
                    crs="EPSG:4326",
                ).to_crs(utm_crs)
                ref_append_rows = []
                for gid, geom in zip(stored_ref_overrides, ref_append_geoms):
                    row = {"id": str(gid), "geometry": geom}
                    row.update(stored_ref_attrs[gid])
                    if "connectors" in ref_gdf_proj.columns:
                        # Explicit None (not concat-NaN): downstream connector
                        # iteration handles None but not float NaN.
                        row["connectors"] = None
                    ref_append_rows.append(row)
                ref_new_gdf = gpd.GeoDataFrame(ref_append_rows, geometry="geometry", crs=utm_crs)
                ref_gdf_proj = pd.concat([ref_gdf_proj, ref_new_gdf], ignore_index=True)
                console.print(
                    f"  [yellow]{len(ref_append_rows)} gers_id(s) missing from current "
                    f"Overture release - using stored reference geometries[/yellow]"
                )

            # --- Phase 3: Create CandidatePair objects ---
            ref_id_to_idx = {str(rid): idx for idx, rid in enumerate(ref_gdf_proj["id"])}
            target_id_to_idx = {str(tid): idx for idx, tid in enumerate(augmented_target["id"])}

            candidates = []
            candidate_metadata = []  # parallel list tracking (gers_id, target_id, pair_data)

            for gers_id, target_id, pair_data in resolved_pairs:
                ref_idx = ref_id_to_idx.get(str(gers_id))
                target_idx = target_id_to_idx.get(str(target_id))

                if ref_idx is None or target_idx is None:
                    skipped += 1
                    continue

                ref_geom = ref_gdf_proj.geometry.iloc[ref_idx]
                target_geom = augmented_target.geometry.iloc[target_idx]
                if (
                    ref_geom is None
                    or ref_geom.is_empty
                    or target_geom is None
                    or target_geom.is_empty
                ):
                    skipped += 1
                    continue

                # Blocking stats are unused by the pipeline; placeholders required by dataclass
                candidates.append(
                    CandidatePair(
                        ref_id=gers_id,
                        ref_idx=ref_idx,
                        target_id=target_id,
                        target_idx=target_idx,
                        distance_estimate=0.0,
                        heading_diff=0.0,
                    )
                )
                candidate_metadata.append((gers_id, target_id, pair_data))

            if not candidates:
                reason = "no valid geometries"
                if no_stored_rejected > 0:
                    reason += f", {no_stored_rejected} rejected (no stored data)"
                console.print(f"  [yellow]Skipped all pairs ({reason})[/yellow]")
                if snapshot_manifest is not None:
                    # Every partition must say which snapshot it is: a dataset
                    # with nothing to compute gets an empty, marked partition
                    # (never a stale live one that training would join).
                    from ..labeling.snapshot import feature_marker

                    feature_store.clear()
                    feature_store.save(
                        snapshot_marker=feature_marker(
                            snapshot,
                            snapshot_manifest,
                            ds,
                            labels_dir / "data",
                            n_rows=0,
                            n_skipped=skipped,
                            stored_topology=stored_topology,
                            migration_sha256=migration_sha256,
                            n_parked=n_parked,
                        )
                    )
                    console.print(f"  [yellow]{ds}: wrote an empty snapshot partition[/yellow]")
                total_skipped += skipped
                continue

            # --- Phase 4: Prepare worker data through shared pipeline ---
            # One call replaces manual spatial index, graphlet, sibling context,
            # topology, alignment, and endpoint feature computation
            console.print("  Running shared feature pipeline...")
            pipeline_result = prepare_worker_data(
                candidates=candidates,
                reference=ref_gdf_proj,
                target=augmented_target,
                n_jobs=1,  # small dataset, no need for parallel alignment
                filter_physical_overlap=False,  # backfill: keep all labeled pairs
            )
            worker_data = pipeline_result.worker_data
            candidates = pipeline_result.candidates

            # --- Phase 4b: Ensure ref graphlet data uses full-network computation ---
            # The shared pipeline now builds graphlet graphs on the FULL ref/target
            # networks (not candidate-only subsets), so worker_data["ref_graphlet_data"]
            # is already full-network. We recompute it here explicitly so that Phase 4c
            # can rebuild the Overture connector anchoring using the FULL ref geometry
            # set (backfill has few candidate pairs, so anchoring to candidate-only ref
            # connectors would be impoverished).
            ref_has_connectors = "connectors" in ref_gdf_proj.columns
            worker_data["ref_graphlet_data"] = precompute_graphlet_features(
                ref_gdf_proj,
                connectors_column="connectors" if ref_has_connectors else None,
            )

            # --- Phase 4c: Rebuild derived indices from overridden graphlet data ---
            # The node IDs in the full-network graphlet differ from the candidate-only
            # graphlet that prepare_worker_data() used to build
            # target_overture_connectors. Rebuild it.
            from crosswalk.features.pipeline import rebuild_connector_indices

            unique_target_idxs = {c.target_idx for c in candidates}
            target_ids_arr = worker_data["target_ids"]
            geoms_by_ref_id = {
                str(ref_gdf_proj["id"].iloc[i]): ref_gdf_proj.geometry.iloc[i]
                for i in range(len(ref_gdf_proj))
                if ref_gdf_proj.geometry.iloc[i] is not None
                and not ref_gdf_proj.geometry.iloc[i].is_empty
            }
            geoms_by_target_id = {
                str(target_ids_arr[idx]): augmented_target.geometry.iloc[idx]
                for idx in unique_target_idxs
            }
            rebuild_connector_indices(worker_data, geoms_by_ref_id, geoms_by_target_id)

            # --- Phase 5: Override topology with stored values ---
            # 3-tier fallback: stored topology > computed by pipeline > NaN defaults
            # Also override synthetic connectors from stored sampled topology
            from crosswalk.labeling.data_store import reconstruct_topo_connectors_from_sampled

            for cand, (_gid, _tid, pair_data) in zip(candidates, candidate_metadata):
                if stored_topology and pair_data is not None:
                    stored_ref_topo = pair_data.get("ref_topology")
                    stored_target_topo = pair_data.get("target_topology")
                    if stored_ref_topo:
                        worker_data["ref_topology_full"][cand.ref_idx] = stored_ref_topo
                    if stored_target_topo:
                        worker_data["target_topology_full"][cand.target_idx] = stored_target_topo

                    # Override synthetic connectors from stored sampled topology
                    stored_sampled = pair_data.get("target_topo_sampled")
                    if stored_sampled:
                        seg_id = str(worker_data["target_ids"][cand.target_idx])
                        connectors, node_feats = reconstruct_topo_connectors_from_sampled(
                            stored_sampled
                        )
                        worker_data["target_topo_connectors"][seg_id] = connectors
                        worker_data["target_topo_node_features"].update(node_feats)

            # --- Phase 6: Compute features through shared code path ---
            # Uses the exact same _compute_feature_chunk() that inference uses,
            # including batch geometric computation and LR attribute extraction
            console.print("  Computing features...")
            _init_worker(worker_data)
            work_items = [(cand.ref_idx, cand.target_idx) for cand in candidates]
            results, _errors = _compute_feature_chunk(work_items)

            # --- Phase 7: Process results and persist ---
            for i, (result, (gers_id, target_id, pair_data)) in enumerate(
                zip(results, candidate_metadata)
            ):
                if result is None:
                    skipped += 1
                    continue

                if result.get("_error"):
                    errored += 1

                # Backfill topology into data store if not already stored
                if (
                    write_back
                    and has_stored_data
                    and pair_data is not None
                    and pair_data.get("ref_topology") is None
                ):
                    ref_topo = worker_data["ref_topology_full"].get(candidates[i].ref_idx)
                    target_topo = worker_data["target_topology_full"].get(candidates[i].target_idx)
                    if ref_topo is not None and target_topo is not None:
                        data_store.update_topology(
                            gers_id,
                            target_id,
                            ref_topology=ref_topo,
                            target_topology=target_topo,
                        )

                # Backfill sampled target topology connectors into data store
                if (
                    write_back
                    and has_stored_data
                    and pair_data is not None
                    and pair_data.get("target_topo_sampled") is None
                ):
                    seg_id = str(worker_data["target_ids"][candidates[i].target_idx])
                    sampled_connectors = worker_data.get("target_topo_connectors", {}).get(seg_id)
                    sampled_node_feats = worker_data.get("target_topo_node_features", {})
                    if sampled_connectors:
                        # Convert from (frac, node_id) to (frac, degree) for storage
                        sampled_for_storage = [
                            (frac, sampled_node_feats.get(nid, 1))
                            for frac, nid in sampled_connectors
                        ]
                        data_store.update_topo_sampled(
                            gers_id,
                            target_id,
                            target_topo_sampled=sampled_for_storage,
                        )

                # Backfill raw names structs into data store
                if write_back and has_stored_data and pair_data is not None:
                    ref_names_struct = (
                        worker_data["ref_names"][candidates[i].ref_idx]
                        if "ref_names" in worker_data
                        else None
                    )
                    target_names_struct = (
                        worker_data["target_names"][candidates[i].target_idx]
                        if "target_names" in worker_data
                        else None
                    )
                    if ref_names_struct is not None or target_names_struct is not None:
                        # Only write dicts (not flat strings)
                        ref_dict = ref_names_struct if isinstance(ref_names_struct, dict) else None
                        target_dict = (
                            target_names_struct if isinstance(target_names_struct, dict) else None
                        )
                        if ref_dict is not None or target_dict is not None:
                            data_store.update_names_raw(
                                gers_id,
                                target_id,
                                ref_names=ref_dict,
                                target_names=target_dict,
                            )

                label_gid, label_tid = label_key_of.get(
                    (str(gers_id), str(target_id)), (gers_id, target_id)
                )
                feature_store.add(gers_id=label_gid, target_id=label_tid, features=result)
                computed += 1

            # Save feature store and data store (topology backfill)
            if computed > 0:
                marker = None
                if snapshot_manifest is not None:
                    from ..labeling.snapshot import feature_marker

                    marker = feature_marker(
                        snapshot,
                        snapshot_manifest,
                        ds,
                        labels_dir / "data",
                        n_rows=computed,
                        n_skipped=skipped,
                        stored_topology=stored_topology,
                        migration_sha256=migration_sha256,
                        n_parked=n_parked,
                    )
                feature_store.save(snapshot_marker=marker, allow_unmark=unmark_snapshot)
                if write_back and has_stored_data:
                    data_store.save()
                parts = [f"Computed {computed} features"]
                if used_stored > 0 or used_lookup > 0:
                    parts[0] += f" (stored={used_stored}, lookup={used_lookup})"
                if no_stored_rejected > 0:
                    parts.append(f"rejected={no_stored_rejected} (no stored data)")
                if n_parked or n_unmapped:
                    parts.append(f"parked={n_parked}, not in migration={n_unmapped}")
                if errored > 0:
                    error_rate = errored / computed
                    parts.append(f"[red]errored={errored} ({error_rate:.0%})[/red]")
                parts.append(f"skipped={skipped}")
                console.print("  " + ", ".join(parts))
            else:
                if migration_lookup is not None:
                    reason = f"{n_parked} parked, {n_unmapped} not in the migration"
                else:
                    reason = "IDs not in data"
                if no_stored_rejected > 0:
                    reason += f", {no_stored_rejected} rejected (no stored data)"
                console.print(f"  [yellow]Skipped all {skipped} pairs ({reason})[/yellow]")
                if snapshot_manifest is not None:
                    # Every partition must say which snapshot it is: a dataset
                    # with nothing to compute gets an empty, marked partition
                    # (never a stale live one that training would join).
                    from ..labeling.snapshot import feature_marker

                    feature_store.clear()
                    feature_store.save(
                        snapshot_marker=feature_marker(
                            snapshot,
                            snapshot_manifest,
                            ds,
                            labels_dir / "data",
                            n_rows=0,
                            n_skipped=skipped,
                            stored_topology=stored_topology,
                            migration_sha256=migration_sha256,
                            n_parked=n_parked,
                        )
                    )
                    console.print(f"  [yellow]{ds}: wrote an empty snapshot partition[/yellow]")

            total_computed += computed
            total_skipped += skipped
            total_errored += errored

        # Report results
        console.print(
            f"\nBackfill complete: {total_computed} features computed, {total_skipped} skipped"
        )
        if total_errored > 0:
            error_rate = total_errored / total_computed if total_computed > 0 else 0
            console.print(
                f"[red]WARNING: {total_errored} pairs ({error_rate:.1%}) fell back to error features. "
                f"This likely indicates a bug in feature computation or bad input data.[/red]"
            )
            if error_rate > 0.05:
                console.print(
                    "[red]ERROR: Error rate exceeds 5% threshold. "
                    "Features were saved but should NOT be committed until the issue is resolved.[/red]"
                )
                raise typer.Exit(1)

    @app.command()
    def ui(
        port: int = typer.Option(8505, "--port", "-p", help="Server port"),
        host: str = typer.Option("0.0.0.0", "--host", "-H", help="Server host"),
        reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development"),
    ):
        """Launch the web UI (Label Creation, Label Review, Integration QA)."""
        import uvicorn

        display_host = "localhost" if host == "0.0.0.0" else host
        console.print(f"[blue]Starting crosswalk web UI on port {port}...[/blue]")
        console.print(f"[green]Open http://{display_host}:{port} in your browser[/green]")

        reload_kwargs = {}
        if reload:
            # Only watch source code — not data/, labels/, or cache files
            from importlib.util import find_spec

            spec = find_spec("crosswalk")
            if spec and spec.submodule_search_locations:
                reload_kwargs["reload_dirs"] = list(spec.submodule_search_locations)

        uvicorn.run(
            "crosswalk.web.app:create_app",
            factory=True,
            host=host,
            port=port,
            reload=reload,
            **reload_kwargs,
        )

    @app.command("train-resolver")
    def train_resolver(
        data_root: Path = typer.Option(
            Path("."),
            "--data-root",
            help="Project root containing data/factory/... or data/output",
        ),
        dataset: list[str] = typer.Option(
            [],
            "--dataset",
            "-d",
            help="Only train on these datasets (repeatable). Default: all with labels.",
        ),
        labels_root: Path = typer.Option(
            Path("labels/stitching"),
            "--labels",
            help="Stitching labels root (expects dataset=*/data.csv underneath)",
        ),
        output: Path = typer.Option(
            Path("data/models/resolver_model.joblib"),
            "--output",
            "-o",
            help="Output path for the experimental resolver artifact",
        ),
        batches_root: Path = typer.Option(
            Path("labels/votes"),
            "--batches-root",
            help="Durable panel-vote root containing dataset=*/votes.csv + evidence.csv",
        ),
        with_votes: bool = typer.Option(
            False,
            "--with-votes/--no-votes",
            help="Opt in to panel soft votes as extra training groups (default: off).",
        ),
        with_extended: bool = typer.Option(
            True,
            "--with-extended/--no-extended",
            help="Use the extended resolver feature set (default: on).",
        ),
        pair_features: str = typer.Option(
            "none",
            "--pair-features",
            help="Candidate-parquet pair feature family: none|geometry|nonsemantic|all",
        ),
        selector: str = typer.Option(
            "ef1",
            "--selector",
            help="Per-group selection used in CV eval: threshold | ef1 | ef1_per_type",
        ),
        threshold: float = typer.Option(
            0.5,
            "--threshold",
            help="Edge threshold when --selector threshold",
        ),
        n_splits: int = typer.Option(
            5,
            "--n-splits",
            help="Grouped CV folds",
        ),
        include_split: bool = typer.Option(
            True,
            "--include-split/--no-split",
            help="Include split-provenance labels (noisy per gap analysis — try --no-split)",
        ),
        clean_only: bool = typer.Option(
            False,
            "--clean-only/--no-clean-only",
            help="Train+eval on provenance=clean only (robust to split-label noise)",
        ),
        float_soft: bool = typer.Option(
            False,
            "--float-soft/--binary-soft",
            help="Train soft votes as float BCE not binarized >=0.5",
        ),
        label_smoothing: float = typer.Option(
            0.0,
            "--label-smoothing",
            help="Label smoothing for hard labels: y_smooth = (1-a)*y + a*0.5",
        ),
        report_out: Path | None = typer.Option(
            None,
            "--report-out",
            help="Write markdown report to this path (default: research/learned_stitcher_round3.md)",
        ),
        seed: int = typer.Option(
            0,
            "--seed",
            help="Random seed for determinism (propagated to model)",
        ),
        verbose: bool = typer.Option(
            False,
            "--verbose",
            "-v",
            help="Verbose per-dataset stats",
        ),
    ):
        """Experimental: train the learned M:N stitch edge selector (all datasets).

        Research-only — not wired into production. Saves to
        data/models/resolver_model.joblib and writes
        research/learned_stitcher_round3.md.

        Default: all datasets, extended features, eF1, curated labels only.

        Noisy-label aware (gap analysis 2026-07-11): confidence is 95% of signal;
        split-provenance labels hurt clean; try --no-split or --clean-only.
        """
        VALID_SELECTORS = ("threshold", "ef1", "ef1_per_type")
        if selector not in VALID_SELECTORS:
            console.print(
                f"[red]Unknown --selector {selector!r}; expected {'|'.join(VALID_SELECTORS)}[/red]"
            )
            raise typer.Exit(1)
        if not 0.0 <= label_smoothing < 1.0:
            console.print("[red]--label-smoothing must be in [0, 1)[/red]")
            raise typer.Exit(1)
        if pair_features not in {"none", "geometry", "nonsemantic", "all"}:
            console.print(
                "[red]--pair-features must be one of: none, geometry, nonsemantic, all[/red]"
            )
            raise typer.Exit(1)

        import importlib

        resolver_train = importlib.import_module("crosswalk.resolver.train")
        resolver_features = importlib.import_module("crosswalk.resolver.features")
        resolver_round2 = importlib.import_module("crosswalk.resolver.round2")
        resolver_extract = importlib.import_module("crosswalk.resolver.extract")

        feature_cols = resolver_round2.resolver_feature_columns(
            extended=with_extended,
            pair_family=pair_features,
        )

        specs = resolver_train._discover_specs(
            data_root=data_root,
            stitching_root=labels_root,
            dataset_filter=list(dataset) if dataset else None,
        )
        if not specs:
            console.print(f"[yellow]No specs found under labels_root={labels_root}[/yellow]")
            raise typer.Exit(1)

        console.print(f"[blue]Discovered {len(specs)} dataset specs[/blue]")
        for ds, gp, lp in specs:
            status = "exists" if Path(gp).exists() else "MISSING"
            console.print(f"  - {ds}: {gp} [{status}]  labels={lp}")

        df, per_ds_stats, groups_by_ds = resolver_train._build_combined_table(
            specs,
            include_split=include_split,
            include_rejected=True,
            prefer_candidate_graph=True,
            filter_rule5=True,
            include_empty=True,
        )

        if df.empty:
            console.print("[yellow]Combined edge table empty — no labeled groups mapped[/yellow]")
            for s in per_ds_stats:
                console.print(f"  {s}")
            raise typer.Exit(1)

        # Preserve the per-dataset SOURCE build audit explicitly while
        # featurization and training filters reshape the frame. The effective
        # hard/soft counts are summarized only after those transformations.
        source_audit_attrs = {
            resolver_extract.COMBINED_AUDIT_ATTR: df.attrs.get(
                resolver_extract.COMBINED_AUDIT_ATTR, {}
            ),
            resolver_extract.COMBINED_STATS_ATTR: df.attrs.get(
                resolver_extract.COMBINED_STATS_ATTR, {}
            ),
        }

        featurize_base = resolver_features.featurize
        featurize_ext = resolver_round2.featurize_extended

        if with_extended:
            df = featurize_ext(df)
        else:
            df = featurize_base(df)
        df.attrs.update(source_audit_attrs)

        existing_gids = set(zip(df["dataset_id"].astype(str), df["group_id"].astype(str)))
        soft_df_raw = None
        soft_extra = None
        if with_votes:
            soft_df_raw = resolver_train._build_soft_extra(groups_by_ds, batches_root)
            if soft_df_raw is not None and len(soft_df_raw):
                console.print(
                    f"[blue]Loaded soft votes: {len(soft_df_raw)} rows over "
                    f"{soft_df_raw['group_id'].nunique()} groups[/blue]"
                )
                soft_extra = resolver_train._prepare_soft_for_train(
                    soft_df_raw,
                    groups_by_ds,
                    existing_gids,
                    feature_cols,
                    extended=with_extended,
                    use_float_label=float_soft,
                )
                if soft_extra is None:
                    console.print("[yellow]Soft extra featurized to empty — not used[/yellow]")
                else:
                    console.print(
                        f"[blue]Soft extra featurized: {len(soft_extra)} rows over "
                        f"{resolver_features.group_keys(soft_extra).nunique()} groups (train-only)[/blue]"
                    )
            else:
                console.print("[yellow]No soft votes found[/yellow]")

        if label_smoothing > 0:
            y_raw = df["keep"].to_numpy(dtype=float)
            train_label_column = resolver_round2.TRAIN_LABEL_COLUMN
            df[train_label_column] = (1.0 - float(label_smoothing)) * y_raw + float(
                label_smoothing
            ) * 0.5
            console.print(f"[blue]Applied label smoothing a={label_smoothing}[/blue]")

        if clean_only:
            n_before = len(df)
            df = df[df["provenance"] == "clean"].copy() if "provenance" in df.columns else df
            console.print(f"[blue]clean-only filter: {n_before} -> {len(df)} rows[/blue]")
            if df.empty:
                console.print("[red]clean-only filter emptied dataset[/red]")
                raise typer.Exit(1)
            df.attrs.update(source_audit_attrs)

        # Bind provenance to the ACTUAL training inputs, after clean-only and
        # soft-extra preparation. Source extraction counts remain separately
        # named inside the summary rather than masquerading as trained rows.
        training_data_audit = resolver_extract.summarize_build_audit(df, soft_extra=soft_extra)

        if verbose:
            console.print("[blue]Per-dataset build stats[/blue]")
            for s in per_ds_stats:
                console.print(f"  {s}")

        console.print(
            f"[blue]Training set: {len(df)} hard rows "
            f"({float(df['keep'].sum()):.1f} pos / {int((df['keep'] < 0.5).sum())} neg) "
            f"over {resolver_features.group_keys(df).nunique()} groups / {df['dataset_id'].nunique()} datasets; "
            f"features={len(feature_cols)}; selector={selector}"
            f"{f'; soft_extra={len(soft_extra)}' if soft_extra is not None else ''}"
            f" float_soft={float_soft} smoothing={label_smoothing}"
            f"[/blue]"
        )

        per_type = selector == "ef1_per_type"
        sel_for_cv = "ef1" if per_type else selector
        eval_result = resolver_train.evaluate_all(
            df,
            feature_cols=feature_cols,
            selector=sel_for_cv,
            n_splits=n_splits,
            threshold=threshold,
            soft_extra=soft_extra,
            seed=seed,
            use_float_soft=float_soft,
            per_type_ef1=per_type,
        )

        for k in ("model", "baseline_production", "baseline_conf_oracle"):
            v = eval_result.get(k)
            if v is not None and hasattr(v, "row"):
                console.print(f"  {k}: {v.row()}")

        model = resolver_train.train_model(df, feature_cols, soft_extra=soft_extra, seed=seed)

        training_stats = {
            "n_rows_hard": len(df),
            "n_pos_hard": int(df["keep"].sum()),
            "n_neg_hard": int((df["keep"] == 0).sum()),
            "n_groups_hard": int(resolver_features.group_keys(df).nunique()),
            "n_datasets_hard": int(df["dataset_id"].nunique()),
            "n_rows_soft": int(len(soft_extra)) if soft_extra is not None else 0,
            "n_groups_soft": int(resolver_features.group_keys(soft_extra).nunique())
            if soft_extra is not None
            else 0,
            "feature_columns": list(feature_cols),
            "selector": selector,
            "with_extended": with_extended,
            "with_votes": with_votes,
            "pair_features": pair_features,
            "include_split": include_split,
            "clean_only": clean_only,
            "float_soft": float_soft,
            "label_smoothing": label_smoothing,
            "n_splits": n_splits,
            "per_ds_stats": per_ds_stats,
            "seed": seed,
        }

        cv_summary = {}
        for k in ("model", "baseline_production", "baseline_conf_oracle"):
            v = eval_result.get(k)
            if v is not None and hasattr(v, "row"):
                cv_summary[k] = v.row()

        resolver_train.save_model(
            model,
            feature_cols,
            output,
            training_stats=training_stats,
            cv_summary=cv_summary,
            selector=selector,
            training_audit=training_data_audit,
        )
        console.print(f"[green]Saved resolver model to {output}[/green]")

        report_text = resolver_train.build_report_text(
            per_ds_stats=per_ds_stats,
            df=df,
            feature_cols=feature_cols,
            eval_result=eval_result,
            soft_extra=soft_extra,
            selector=selector,
            extended=with_extended,
            data_root=data_root,
        )

        out_report = report_out or Path("research/learned_stitcher_round3.md")
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(report_text)
        console.print(f"[green]Wrote report to {out_report}[/green]")

    @app.command()
    def version():
        """Show version information."""
        from .. import __version__

        console.print(f"crosswalk version {__version__}")
