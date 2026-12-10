"""Classification management commands."""

import json
from pathlib import Path

import pandas as pd
import typer

from .utils import console

# Create class group
class_app = typer.Typer(
    name="class",
    help="Classification management commands",
    no_args_is_help=True,
)


@class_app.command("discover")
def discover_classes(
    dataset: Path = typer.Argument(..., help="Target dataset parquet file"),
    reference: Path | None = typer.Option(
        None,
        "--reference",
        "-r",
        help="Reference data (Overture segments) for match-based analysis",
    ),
    bridge: Path | None = typer.Option(
        None,
        "--bridge",
        "-b",
        help="Existing bridge file for match-based analysis",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output YAML path (default: datasets/{name}.yaml). Merges with existing config if present.",
    ),
    print_only: bool = typer.Option(
        False,
        "--print-only",
        "-p",
        help="Only print report, don't save config",
    ),
):
    """Discover class mapping for a new dataset.

    Analyzes the dataset structure, detects classification columns,
    and generates a mapping configuration to Overture road classes.

    Examples:
        # Basic discovery
        crosswalk class discover data/raw/us_boston_streets.parquet

        # With match-based analysis (more accurate)
        crosswalk class discover data/raw/us_boston_streets.parquet \\
            --reference data/raw/us_boston_overture_segments.parquet \\
            --bridge data/output/us_boston_streets_bridge.parquet

        # Print report only (don't save config)
        crosswalk class discover data/raw/new_dataset.parquet --print-only
    """
    from ..datasets.discover import discover_dataset, print_discovery_report, save_dataset_config

    if not dataset.exists():
        console.print(f"[red]Error: Dataset not found: {dataset}[/red]")
        raise typer.Exit(1)

    if reference and not reference.exists():
        console.print(f"[red]Error: Reference not found: {reference}[/red]")
        raise typer.Exit(1)

    if bridge and not bridge.exists():
        console.print(f"[red]Error: Bridge file not found: {bridge}[/red]")
        raise typer.Exit(1)

    console.print(f"[blue]Analyzing dataset: {dataset.name}[/blue]")
    if reference:
        console.print(f"  Reference: {reference}")
    if bridge:
        console.print(f"  Bridge: {bridge}")
    console.print()

    report = discover_dataset(
        dataset_path=dataset,
        reference_path=reference,
        bridge_path=bridge,
    )

    print_discovery_report(report)

    if not print_only and report.suggested_config:
        from ..datasets.schema import (
            ClassificationConfig,
            get_dataset_config,
            get_datasets_dir,
        )
        from ..datasets.schema import (
            ClassMappingRule as NewClassMappingRule,
        )
        from ..datasets.schema import (
            SourceClassification as NewSourceClassification,
        )
        from ..datasets.schema import (
            save_dataset_config as save_new_config,
        )

        dataset_name = dataset.stem
        if output:
            saved_path = output
        else:
            saved_path = get_datasets_dir() / f"{dataset_name}.yaml"

        # Check if config already exists and merge
        existing_config = get_dataset_config(dataset_name)
        if existing_config:
            console.print(f"[blue]Merging with existing config: {dataset_name}.yaml[/blue]")

            # Build new classification from discovered rules
            old_config = report.suggested_config
            new_rules = []
            for rule in old_config.class_mapping_rules:
                new_rules.append(
                    NewClassMappingRule(
                        source_value=rule.source_value,
                        target_class=rule.target_class,
                        conditions=rule.conditions,
                        priority=rule.priority,
                    )
                )

            new_source_class = None
            if old_config.source_classification:
                new_source_class = NewSourceClassification(
                    column=old_config.source_classification.column,
                    description=old_config.source_classification.description,
                    values=old_config.source_classification.values,
                    documentation_url=old_config.source_classification.documentation_url,
                )

            existing_config.classification = ClassificationConfig(
                source_classification=new_source_class,
                class_mapping_rules=new_rules,
                default_class=old_config.default_class,
                confidence=old_config.confidence,
            )

            if old_config.notes:
                existing_config.notes = old_config.notes

            save_new_config(existing_config, saved_path)
        else:
            # No existing config - save using old format for now
            # TODO: Create new format config from scratch
            saved_path = save_dataset_config(report.suggested_config, output)

        console.print()
        console.print(f"[green]Configuration saved to: {saved_path}[/green]")
        console.print("[yellow]Review and adjust the mapping rules as needed.[/yellow]")


@class_app.command("update-mappings")
def update_class_mappings(
    datasets: list[str] = typer.Argument(
        None,
        help="Specific datasets to update (default: all with labels)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Don't save changes, just show what would change",
    ),
    min_confidence: float = typer.Option(
        0.5,
        "--min-confidence",
        help="Minimum confidence threshold for mappings",
    ),
    tier_change_min_confidence: float = typer.Option(
        0.7,
        "--tier-change-min-confidence",
        help="Higher confidence required for tier-changing mappings (vehicle<->pedestrian)",
    ),
    min_samples: int = typer.Option(
        3,
        "--min-samples",
        help="Minimum samples per class",
    ),
    labels_dir: Path = typer.Option(
        Path("labels/human"),
        "--labels-dir",
        help="Directory containing Hive-partitioned label CSVs",
    ),
    geometries_dir: Path = typer.Option(
        Path("labels/data"),
        "--geometries-dir",
        help="Directory containing geometry data (GeoParquet)",
    ),
):
    """Update dataset YAML configs with class mappings derived from labeled matches.

    Analyzes human-labeled matches to determine the best mapping from source
    classification to Overture classes. Applies safety checks for tier-changing
    mappings (vehicle <-> pedestrian).

    IMPORTANT: This command only works correctly for datasets WITHOUT existing
    class_mapping. The geometry store captures post-mapping class values, so
    datasets with existing mappings will produce incorrect results (mapping
    already-mapped values like "residential" instead of raw source values).

    Examples:
        # Dry run on all datasets with labels
        crosswalk class update-mappings --dry-run

        # Update specific datasets (only those without existing class_mapping)
        crosswalk class update-mappings us_montana_helena us_usfs_lolo

        # Apply changes (no dry run)
        crosswalk class update-mappings us_montana_helena
    """
    from glob import glob

    import geopandas as gpd

    from ..datasets.schema import (
        FetchConfig,
        get_dataset_config,
        get_datasets_dir,
        save_dataset_config,
    )
    from ..evaluation.holdout import label_partitions, partition_dataset, refuse_excluded
    from ..labeling.data_store import DataStore
    from ..labeling.label_store import LabelStore
    from .class_mapping import OVERTURE_TIERS, analyze_source_class_mapping

    labels_dir = labels_dir or Path("labels")
    data_dir = Path("labels/data")

    def get_tier(class_name: str) -> str:
        return OVERTURE_TIERS.get(class_name.lower(), "unknown")

    def is_tier_change(src_class: str, tgt_class: str) -> bool:
        src_tier = get_tier(src_class)
        tgt_tier = get_tier(tgt_class)
        risky_tiers = {"vehicle", "pedestrian"}
        if src_tier in risky_tiers and tgt_tier in risky_tiers:
            return src_tier != tgt_tier
        return False

    # Find datasets with labels. Class mappings are production config derived from
    # match labels, so the feature-study holdout and the reserved datasets are left out
    # (crosswalk.evaluation.holdout); naming one is an error.
    if datasets:
        try:
            refuse_excluded(datasets)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        dataset_list = datasets
    else:
        dataset_list = [partition_dataset(p) for p in label_partitions(labels_dir)]

    console.print(f"Analyzing {len(dataset_list)} datasets...")
    console.print(f"  Min confidence: {min_confidence}")
    console.print(f"  Tier-change min confidence: {tier_change_min_confidence}")
    console.print(f"  Min samples: {min_samples}")
    console.print(f"  Dry run: {dry_run}")

    results = {"updated": [], "no_data": [], "no_changes": []}
    all_warnings = []

    for dataset_id in sorted(dataset_list):
        console.print(f"\n[bold]Dataset: {dataset_id}[/bold]")

        # Load dataset config
        config = get_dataset_config(dataset_id)
        if not config:
            console.print("  [red]No dataset config found[/red]")
            results["no_data"].append(dataset_id)
            continue

        # Get the raw class column name from config
        class_column = config.fetch.class_column if config.fetch else None
        if not class_column:
            console.print("  [yellow]No class_column configured, using geometry store[/yellow]")

        labels_df = LabelStore.load_human_labels(labels_dir, required_datasets=[dataset_id])
        if labels_df.empty:
            console.print("  Not enough labeled data")
            results["no_data"].append(dataset_id)
            continue

        match_labels = labels_df[labels_df["label"] == "match"]

        if len(match_labels) < 10:
            console.print("  Not enough match labels")
            results["no_data"].append(dataset_id)
            continue

        # Load data store for ref class (Overture class is always correct)
        data_store = DataStore(dataset_id=dataset_id, data_dir=data_dir)

        # Try to load raw target data for source class
        target_files = glob(f"data/raw/{dataset_id}*.parquet")
        # Filter out overture and osm files, prefer exact dataset match
        target_files = [f for f in target_files if "overture" not in f.lower()]
        # Prefer exact match (dataset_id_v*.parquet) over variants (dataset_id_osm_*.parquet)
        exact_matches = [
            f for f in target_files if f"/{dataset_id}_v" in f or f"/{dataset_id}.parquet" in f
        ]
        if exact_matches:
            target_files = exact_matches

        raw_class_lookup = {}
        if target_files and class_column:
            try:
                target_gdf = gpd.read_parquet(target_files[0])
                # Build lookup from id -> raw class value from source_tags
                for _, row in target_gdf.iterrows():
                    target_id = row.get("id")
                    source_tags = row.get("source_tags", {})
                    if isinstance(source_tags, dict) and class_column in source_tags:
                        raw_class_lookup[target_id] = source_tags[class_column]
                console.print(
                    f"  Loaded {len(raw_class_lookup)} raw class values from source_tags.{class_column}"
                )
            except Exception as e:
                console.print(f"  [yellow]Could not load raw data: {e}[/yellow]")

        source_classes = []
        overture_classes = []

        for _, row in match_labels.iterrows():
            pair = data_store.get_pair(row["gers_id"], row["target_id"])
            if pair is None:
                continue

            # Get Overture class (ref class is always correct in geometry store)
            ref_class = pair.get("ref_class")

            # Get raw source class - prefer raw lookup, fallback to geometry store
            target_id = row["target_id"]
            if target_id in raw_class_lookup:
                src_class = raw_class_lookup[target_id]
            else:
                src_class = pair.get("target_class")

            if src_class and ref_class:
                source_classes.append(str(src_class).lower().strip())
                overture_classes.append(str(ref_class).lower().strip())

        if len(source_classes) < 10:
            console.print("  Not enough class data")
            results["no_data"].append(dataset_id)
            continue

        # Analyze mappings
        analysis = analyze_source_class_mapping(
            pd.Series(source_classes),
            pd.Series(overture_classes),
        )

        # Build mapping with safety checks
        mapping = {}
        warnings = []

        for src_class, suggested in analysis.get("suggested_mapping", {}).items():
            conf = analysis.get("mapping_confidence", {}).get(src_class, 0)
            dist = analysis.get("mapping_distribution", {}).get(src_class, {})
            total = sum(dist.values()) if dist else 0

            if total < min_samples:
                continue

            tier_change = is_tier_change(src_class, suggested)
            required_conf = tier_change_min_confidence if tier_change else min_confidence

            if conf >= required_conf:
                mapping[src_class] = suggested
                if tier_change:
                    warnings.append(
                        {
                            "type": "tier_change",
                            "source": src_class,
                            "target": suggested,
                            "confidence": conf,
                        }
                    )
            elif tier_change:
                warnings.append(
                    {
                        "type": "tier_change_skipped",
                        "source": src_class,
                        "target": suggested,
                        "confidence": conf,
                        "required": required_conf,
                    }
                )

        # Show warnings
        for w in warnings:
            if w["type"] == "tier_change":
                console.print(
                    f"  [yellow]⚠️ TIER CHANGE: {w['source']} -> {w['target']} (conf={w['confidence']:.0%})[/yellow]"
                )
            else:
                console.print(
                    f"  [red]⛔ SKIPPED: {w['source']} -> {w['target']} (conf={w['confidence']:.0%} < {w['required']:.0%})[/red]"
                )
            all_warnings.append({**w, "dataset": dataset_id})

        if not mapping:
            console.print("  No mappings passed confidence thresholds")
            results["no_data"].append(dataset_id)
            continue

        console.print(f"  Derived mapping ({len(mapping)} classes):")
        for src, tgt in sorted(mapping.items()):
            console.print(f"    {src:25} -> {tgt:15} ({get_tier(tgt)})")

        # Update YAML
        config = get_dataset_config(dataset_id)
        if config is None:
            console.print(f"  [red]No config found for {dataset_id}[/red]")
            results["no_changes"].append(dataset_id)
            continue

        if config.fetch is None:
            config.fetch = FetchConfig()

        # Normalize all keys to lowercase strings for consistency
        def normalize_key(k):
            return str(k).lower().strip()

        existing = config.fetch.class_mapping or {}
        # Normalize existing keys
        existing_normalized = {normalize_key(k): v for k, v in existing.items()}

        # Check for changes against normalized existing
        new_keys = set(mapping.keys()) - set(existing_normalized.keys())
        changed_keys = {
            k for k in mapping if k in existing_normalized and existing_normalized[k] != mapping[k]
        }

        if not new_keys and not changed_keys:
            # Still save if existing keys need normalization:
            # - Non-string keys (ints from YAML)
            # - Duplicate keys after normalization (both 4 and '4' exist)
            # - Case/whitespace differences
            needs_normalization = (
                len(existing) != len(existing_normalized)  # duplicates collapsed
                or any(not isinstance(k, str) or k != normalize_key(k) for k in existing)
            )
            if not needs_normalization:
                console.print("  No changes needed")
                results["no_changes"].append(dataset_id)
                continue
            console.print("  Normalizing existing keys to lowercase strings")

        if new_keys or changed_keys:
            console.print("  Changes:")
            for k in sorted(new_keys):
                console.print(f"    [green]+ {k} -> {mapping[k]}[/green]")
            for k in sorted(changed_keys):
                console.print(
                    f"    [yellow]~ {k}: {existing_normalized[k]} -> {mapping[k]}[/yellow]"
                )

        if dry_run:
            console.print("  [dim](dry run - not saving)[/dim]")
        else:
            # Merge and ensure all keys are normalized lowercase strings
            merged = {**existing_normalized, **mapping}
            config.fetch.class_mapping = merged
            config_path = get_datasets_dir() / f"{dataset_id}.yaml"
            save_dataset_config(config, config_path)
            console.print(f"  [green]Saved to {config_path}[/green]")

        results["updated"].append(dataset_id)

    # Summary
    console.print("\n[bold]Summary[/bold]")
    console.print(f"  Updated: {len(results['updated'])} datasets")
    console.print(f"  No data: {len(results['no_data'])} datasets")
    console.print(f"  No changes: {len(results['no_changes'])} datasets")

    skipped = [w for w in all_warnings if w["type"] == "tier_change_skipped"]
    if skipped:
        console.print(f"\n[red]⛔ {len(skipped)} tier-changing mappings SKIPPED[/red]")

    if dry_run and results["updated"]:
        console.print("\n[dim]Run without --dry-run to apply changes.[/dim]")


@class_app.command("suggest-mapping")
def suggest_class_mapping(
    target_file: Path = typer.Argument(
        ...,
        help="Target parquet file to analyze",
    ),
    class_column: str = typer.Option(
        "class",
        "--class-column",
        help="Column containing source classification",
    ),
    name_column: str = typer.Option(
        "names",
        "--name-column",
        help="Column containing road names",
    ),
    output: Path = typer.Option(
        None,
        "-o",
        "--output",
        help="Output JSON file for mapping suggestions",
    ),
):
    """Suggest initial class mappings for a new dataset using heuristics.

    Uses keyword matching and name patterns to suggest Overture class mappings
    for datasets without labels. These are initial suggestions that should be
    refined after labeling.

    Examples:
        # Analyze a new dataset
        crosswalk class suggest-mapping data/raw/new_city_roads.parquet

        # Specify different column names
        crosswalk class suggest-mapping data.parquet --class-column road_type

        # Save to JSON
        crosswalk class suggest-mapping data.parquet -o suggestions.json
    """
    import geopandas as gpd

    from .class_mapping import OVERTURE_TIERS, SOURCE_CLASS_KEYWORDS

    console.print(f"Analyzing {target_file}...")

    # Load target file
    gdf = gpd.read_parquet(target_file)
    console.print(f"  Loaded {len(gdf)} features")

    if class_column not in gdf.columns:
        console.print(f"[red]Error: Column '{class_column}' not found in {target_file}[/red]")
        console.print(f"Available columns: {list(gdf.columns)}")
        raise typer.Exit(1)

    # Get unique source classes
    source_classes = gdf[class_column].dropna().astype(str).str.lower().str.strip()
    unique_classes = source_classes.value_counts()

    console.print("\n[bold]Source class distribution:[/bold]")
    for cls, count in unique_classes.head(20).items():
        console.print(f"  {cls:30} {count:6} ({count / len(source_classes) * 100:.1f}%)")

    # Suggest mappings using keyword matching
    suggestions = {}
    confidence = {}

    for src_class in unique_classes.index:
        src_lower = src_class.lower()
        best_match = None
        best_score = 0

        for overture_class, keywords in SOURCE_CLASS_KEYWORDS.items():
            # Check for exact match first
            if src_lower == overture_class:
                best_match = overture_class
                best_score = 1.0
                break

            # Check for keyword matches
            for keyword in keywords:
                if keyword in src_lower or src_lower in keyword:
                    # Partial match - score based on length overlap
                    score = len(keyword) / max(len(src_lower), len(keyword))
                    if score > best_score:
                        best_match = overture_class
                        best_score = score

        if best_match and best_score >= 0.3:
            suggestions[src_class] = best_match
            confidence[src_class] = best_score

    console.print(f"\n[bold]Suggested mappings ({len(suggestions)} classes):[/bold]")

    # Sort by confidence
    sorted_suggestions = sorted(
        suggestions.items(), key=lambda x: confidence.get(x[0], 0), reverse=True
    )

    for src, tgt in sorted_suggestions:
        conf = confidence.get(src, 0)
        tier = OVERTURE_TIERS.get(tgt, "?")
        count = unique_classes.get(src, 0)
        conf_color = "green" if conf >= 0.8 else "yellow" if conf >= 0.5 else "red"
        console.print(
            f"  {src:25} -> {tgt:15} ({tier:10}) [{conf_color}]conf={conf:.0%}[/{conf_color}] (n={count})"
        )

    # Show unmapped classes
    unmapped = set(unique_classes.index) - set(suggestions.keys())
    if unmapped:
        console.print(f"\n[yellow]Unmapped classes ({len(unmapped)}):[/yellow]")
        for cls in sorted(unmapped)[:10]:
            count = unique_classes.get(cls, 0)
            console.print(f"  {cls:25} (n={count})")
        if len(unmapped) > 10:
            console.print(f"  ... and {len(unmapped) - 10} more")

    # Output to JSON if requested
    if output:
        result = {
            "source_file": str(target_file),
            "class_column": class_column,
            "total_features": len(gdf),
            "unique_classes": len(unique_classes),
            "suggestions": suggestions,
            "confidence": confidence,
            "unmapped": list(unmapped),
            "class_distribution": unique_classes.to_dict(),
        }
        with open(output, "w") as f:
            json.dump(result, f, indent=2)
        console.print(f"\n[green]Saved suggestions to {output}[/green]")

    # Show YAML snippet
    console.print("\n[bold]YAML snippet for dataset config:[/bold]")
    console.print("fetch:")
    console.print(f"  class_column: {class_column}")
    console.print("  class_mapping:")
    for src, tgt in sorted_suggestions[:10]:
        console.print(f"    {src}: {tgt}")
    if len(sorted_suggestions) > 10:
        console.print(f"    # ... and {len(sorted_suggestions) - 10} more")
