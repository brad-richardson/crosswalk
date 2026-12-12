"""Label persistence - Hive-partitioned CSV storage for labeled training data.

This module provides the LabelStore class which manages human labels in CSV format.
Labels are stored separately from features and raw data in a normalized architecture:

- labels/human/dataset={id}/data.csv - Human labels (metadata only)
- labels/agent/dataset={id}/data.csv - Agent labels (metadata only)
- labels/features/dataset={id}/data.parquet - Computed features
- labels/data/dataset={id}/data.parquet - Raw pair data (geometries + attributes)
"""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger
from shapely.geometry import LineString

from ..config import ALIGNMENT_FULL_TOLERANCE, FEATURE_COLUMNS, FEATURE_VERSION
from ..evaluation.holdout import LabelPurpose, drop_test_tile_rows, reader_exclusions
from ..utils.frames import set_cell


class LabelLoadError(Exception):
    """Raised when labels cannot be loaded and recovery fails.

    This exception is raised when:
    - The primary CSV file exists but is corrupted
    - The backup file (if any) is also corrupted or missing
    - Both files fail to parse

    The UI should catch this and display an actionable error message.
    """

    pass


def get_data_version(file_path: Path) -> str:
    """Get a version identifier for a data file.

    The version identifier is based on the file's modification time and size,
    which together provide a reasonably unique fingerprint. This is faster than
    computing a full content hash while still detecting when files have changed.

    Args:
        file_path: Path to the data file (parquet, etc.)

    Returns:
        Version string in format "{mtime_ns}_{size}" (e.g., "1706050800000000000_12345678")
        Returns "unknown" if file doesn't exist or can't be stat'd.
    """
    try:
        file_path = Path(file_path)
        stat = file_path.stat()
        return f"{stat.st_mtime_ns}_{stat.st_size}"
    except (OSError, FileNotFoundError):
        return "unknown"


def is_subsegment_selection(
    ref_start: float,
    ref_end: float,
    target_start: float,
    target_end: float,
    tolerance: float | None = None,
) -> bool:
    """Check if the selection represents a sub-segment (not whole segment).

    Args:
        ref_start: Reference start percentage
        ref_end: Reference end percentage
        target_start: Target start percentage
        target_end: Target end percentage
        tolerance: Tolerance for floating point comparison (defaults to ALIGNMENT_FULL_TOLERANCE)

    Returns:
        True if this is a sub-segment selection (not 0-100% for both)
    """
    if tolerance is None:
        tolerance = ALIGNMENT_FULL_TOLERANCE
    ref_is_full = abs(ref_start) < tolerance and abs(ref_end - 1.0) < tolerance
    target_is_full = abs(target_start) < tolerance and abs(target_end - 1.0) < tolerance
    return not (ref_is_full and target_is_full)


# Default paths - using new normalized structure
DEFAULT_LABELS_DIR = Path("labels")
DEFAULT_HUMAN_LABELS_DIR = Path("labels/human")
DEFAULT_AGENT_LABELS_DIR = Path("labels/agent")

# Metadata columns for human labels (not features)
HUMAN_LABEL_COLUMNS = [
    "gers_id",  # Overture reference segment ID (renamed from ref_id)
    "target_id",
    "label",  # "match", "no_match", "unsure"
    "labeler",
    "labeled_at",  # ISO timestamp string
    "session_id",
    "original_decision",
    "original_confidence",
    # Sub-segment linear referencing (0.0-1.0 percentages)
    "ref_start_pct",
    "ref_end_pct",
    "target_start_pct",
    "target_end_pct",
    "is_subsegment",
]

# Agent label columns
AGENT_LABEL_COLUMNS = [
    "gers_id",
    "target_id",
    "label",  # "match", "no_match", "unsure"
    "confidence",  # Agent confidence (0.0-1.0)
    "reasoning",  # Agent explanation
    "labeler",  # Agent identifier
    "labeled_at",  # ISO timestamp string
]

# Default values for sub-segment columns
SUBSEGMENT_DEFAULTS = {
    "ref_start_pct": 0.0,
    "ref_end_pct": 1.0,
    "target_start_pct": 0.0,
    "target_end_pct": 1.0,
    "is_subsegment": False,
}

# Default values for version columns (None = pre-versioning label)
# Note: feature_version belongs in FeatureStore, not human labels
VERSION_DEFAULTS = {
    "ref_data_version": None,
    "target_data_version": None,
}

# Canonical ordering for bulk-loaded model inputs.  The trailing metadata keys
# make repeated labels for the same pair deterministic as well; mergesort keeps
# genuinely identical rows in their on-disk order.
_BULK_SORT_COLUMNS = [
    "dataset",
    "gers_id",
    "target_id",
    "labeled_at",
    "labeler",
    "session_id",
    "label",
    "feature_version",
]


def _sort_bulk_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return bulk-loaded rows in a stable, canonical order."""
    sort_columns = [column for column in _BULK_SORT_COLUMNS if column in df.columns]
    if not sort_columns or df.empty:
        return df.reset_index(drop=True)
    return df.sort_values(
        sort_columns,
        kind="mergesort",
        na_position="last",
        key=lambda values: values.astype("string"),
    ).reset_index(drop=True)


@dataclass
class LabelStore:
    """Manages labeled data storage for a single dataset partition.

    Uses normalized format with separate stores:
    - labels/human/dataset={id}/data.csv - Human labels (metadata only)
    - labels/features/dataset={id}/data.parquet - Computed features
    - labels/data/dataset={id}/data.parquet - Raw pair data (geometries)

    When adding labels, writes to all three stores.
    """

    dataset_id: str
    labels_dir: Path = DEFAULT_LABELS_DIR
    _df: pd.DataFrame | None = None

    def __post_init__(self):
        self.labels_dir = Path(self.labels_dir)
        # Use normalized human labels directory
        self.human_dir = self.labels_dir / "human"
        self.partition_path = self.human_dir / f"dataset={self.dataset_id}"
        self.csv_path = self.partition_path / "data.csv"
        self._df = None

    @property
    def df(self) -> pd.DataFrame:
        """Lazy load dataframe."""
        if self._df is None:
            self._df = self._load()
        return self._df

    def _load(self) -> pd.DataFrame:
        """Load labels from CSV with backup recovery.

        Attempts to load from primary CSV first. If that fails and the file
        exists, tries to recover from backup (.csv.bak). Only returns an
        empty dataframe if no file exists; raises LabelLoadError if files
        exist but cannot be read.

        Returns:
            DataFrame with labels

        Raises:
            LabelLoadError: If files exist but cannot be loaded
        """
        backup_path = self.csv_path.with_suffix(".csv.bak")
        primary_exists = self.csv_path.exists()
        backup_exists = backup_path.exists()

        # Try primary file first
        if primary_exists:
            try:
                df = self._read_and_migrate(self.csv_path)
                return df
            except Exception as primary_error:
                logger.warning(f"Failed to load labels from {self.csv_path}: {primary_error}")

                # Try backup file
                if backup_exists:
                    try:
                        logger.info(f"Attempting recovery from backup: {backup_path}")
                        df = self._read_and_migrate(backup_path)
                        logger.info(f"Successfully recovered {len(df)} labels from backup")
                        return df
                    except Exception as backup_error:
                        logger.error(f"Backup recovery also failed: {backup_error}")
                        raise LabelLoadError(
                            f"Both primary and backup label files are corrupted.\n"
                            f"Primary ({self.csv_path}): {primary_error}\n"
                            f"Backup ({backup_path}): {backup_error}"
                        ) from backup_error

                # Primary exists but is corrupted, no backup available
                raise LabelLoadError(
                    f"Label file is corrupted and no backup available: {self.csv_path}\n"
                    f"Error: {primary_error}"
                ) from primary_error

        # No primary file - try backup as last resort
        if backup_exists:
            try:
                logger.info(f"Primary file missing, loading from backup: {backup_path}")
                df = self._read_and_migrate(backup_path)
                logger.info(f"Loaded {len(df)} labels from backup (primary missing)")
                return df
            except Exception as e:
                logger.warning(f"Backup file exists but failed to load: {e}")
                raise LabelLoadError(
                    f"Backup file exists but is corrupted: {backup_path}\nError: {e}"
                ) from e

        # No files exist - return empty dataframe (fresh start)
        return self._empty_dataframe()

    def _read_and_migrate(self, path: Path) -> pd.DataFrame:
        """Read CSV and apply backward compatibility migrations.

        Args:
            path: Path to CSV file

        Returns:
            Migrated DataFrame

        Raises:
            ValueError: If file is missing required columns (corrupted schema)
        """
        df = pd.read_csv(path)

        # Validate required columns exist (detect schema corruption)
        # Need either gers_id or ref_id (legacy) to be present
        has_gers_id = "gers_id" in df.columns
        has_ref_id = "ref_id" in df.columns
        has_target_id = "target_id" in df.columns
        has_label = "label" in df.columns

        if not (has_gers_id or has_ref_id):
            cols = list(df.columns)
            sample = f"{cols[:3]}...{cols[-2:]}" if len(cols) > 5 else str(cols)
            raise ValueError(f"Missing required column: gers_id (found {len(cols)} cols: {sample})")
        if not has_target_id:
            cols = list(df.columns)
            sample = f"{cols[:3]}...{cols[-2:]}" if len(cols) > 5 else str(cols)
            raise ValueError(
                f"Missing required column: target_id (found {len(cols)} cols: {sample})"
            )
        if not has_label:
            cols = list(df.columns)
            sample = f"{cols[:3]}...{cols[-2:]}" if len(cols) > 5 else str(cols)
            raise ValueError(f"Missing required column: label (found {len(cols)} cols: {sample})")

        # Handle backward compatibility - add missing subsegment columns
        for col, default_val in SUBSEGMENT_DEFAULTS.items():
            if col not in df.columns:
                df[col] = default_val
        # Handle backward compatibility - add missing version columns
        for col, default_val in VERSION_DEFAULTS.items():
            if col not in df.columns:
                df[col] = default_val
        # Handle ref_id -> gers_id rename for backward compatibility
        if "ref_id" in df.columns and "gers_id" not in df.columns:
            df = df.rename(columns={"ref_id": "gers_id"})
        return df

    def _empty_dataframe(self) -> pd.DataFrame:
        """Create empty DataFrame with correct schema."""
        return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS)

    def save(self) -> None:
        """Save labels to CSV atomically with backup.

        Uses a write-to-temp-then-rename pattern to prevent data loss
        if the process crashes during write:
        1. Write to temporary file (.csv.tmp)
        2. Backup existing file (.csv.bak) if present
        3. Atomic rename temp file to final path
        """
        self.partition_path.mkdir(parents=True, exist_ok=True)

        temp_path = self.csv_path.with_suffix(".csv.tmp")
        backup_path = self.csv_path.with_suffix(".csv.bak")

        # Write to temp file first
        self._df.to_csv(temp_path, index=False, float_format=lambda x: f"{x:.10g}")

        # Backup existing file (if present)
        if self.csv_path.exists():
            # Use replace() for cross-platform atomicity (rename() fails on Windows if dest exists)
            self.csv_path.replace(backup_path)

        # Atomic replace temp to final
        temp_path.replace(self.csv_path)

    def add(
        self,
        gers_id: str,
        target_id: str,
        label: str,
        labeler: str,
        session_id: str,
        original_decision: str,
        original_confidence: float,
        features: dict[str, float],
        ref_start_pct: float = 0.0,
        ref_end_pct: float = 1.0,
        target_start_pct: float = 0.0,
        target_end_pct: float = 1.0,
        ref_data_version: str | None = None,
        target_data_version: str | None = None,
        feature_version: str | None = None,
        ref_geometry: LineString | None = None,
        target_geometry: LineString | None = None,
        ref_class_raw: str | None = None,
        target_class_raw: str | None = None,
        ref_subclass: str | None = None,
        target_subclass: str | None = None,
        ref_names: dict | None = None,
        target_names: dict | None = None,
        ref_topology: dict | None = None,
        target_topology: dict | None = None,
    ) -> None:
        """Add a new label.

        Writes to all three normalized stores:
        - labels/human/: Label metadata in CSV
        - labels/data/: Raw geometries and attributes in GeoParquet
        - labels/features/: Computed features in Parquet

        Args:
            gers_id: Overture reference segment ID (GERS ID)
            target_id: Target segment ID
            label: Label value (match, no_match, unsure)
            labeler: Name of the labeler
            session_id: Unique session identifier
            original_decision: Rule-based matcher decision
            original_confidence: Rule-based matcher confidence
            features: Dict of feature values
            ref_start_pct: Start of reference sub-segment (0.0-1.0)
            ref_end_pct: End of reference sub-segment (0.0-1.0)
            target_start_pct: Start of target sub-segment (0.0-1.0)
            target_end_pct: End of target sub-segment (0.0-1.0)
            ref_data_version: Version identifier for reference data file
            target_data_version: Version identifier for target data file
            feature_version: Feature computation version (defaults to FEATURE_VERSION)
            ref_geometry: Reference geometry (WGS84) for persistence in data store
            target_geometry: Target geometry (WGS84) for persistence in data store
            ref_class_raw: Reference road class for data store
            target_class_raw: Target road class for data store
            ref_subclass: Reference road subclass for data store
            target_subclass: Target road subclass for data store
        """
        # Determine if this is a sub-segment selection
        is_subseg = is_subsegment_selection(
            ref_start_pct, ref_end_pct, target_start_pct, target_end_pct
        )

        # Build the new row with metadata only (no features)
        new_row = {
            "gers_id": str(gers_id),
            "target_id": str(target_id),
            "label": label,
            "labeler": labeler,
            "labeled_at": datetime.now(UTC).isoformat(),
            "session_id": session_id,
            "original_decision": original_decision,
            "original_confidence": original_confidence,
            "ref_start_pct": ref_start_pct,
            "ref_end_pct": ref_end_pct,
            "target_start_pct": target_start_pct,
            "target_end_pct": target_end_pct,
            "is_subsegment": is_subseg,
            "ref_data_version": ref_data_version,
            "target_data_version": target_data_version,
        }

        # Remove any existing label for this pair (re-labeling replaces, not duplicates)
        # Use self.df (property) to ensure data is loaded from disk first
        df = self.df
        if len(df) > 0:
            mask = (df["gers_id"] == str(gers_id)) & (df["target_id"] == str(target_id))
            if mask.any():
                self._df = df[~mask]

        self._df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self.save()

        # Write to FeatureStore (if features provided). A snapshot partition is not
        # written live: the label is kept, and gets features from the next
        # `snapshot migrate` + `backfill --snapshot`.
        from .feature_store import SNAPSHOT_WORKFLOW, FeatureStore

        feature_store = FeatureStore(self.dataset_id, features_dir=self.labels_dir / "features")
        if features and feature_store.is_snapshot:
            logger.warning(
                f"{self.dataset_id}: label saved; features not written (snapshot feature "
                f"store). {SNAPSHOT_WORKFLOW}"
            )
        elif features:
            feature_store.add(
                gers_id=gers_id,
                target_id=target_id,
                features=features,
                feature_version=feature_version if feature_version else FEATURE_VERSION,
            )
            feature_store.save()

        # Write to DataStore (if geometries provided)
        if ref_geometry is not None and target_geometry is not None:
            from .data_store import DataStore

            data_store = DataStore(self.dataset_id, data_dir=self.labels_dir / "data")
            data_store.add(
                gers_id=gers_id,
                target_id=target_id,
                ref_geometry=ref_geometry,
                target_geometry=target_geometry,
                ref_class=ref_class_raw,
                target_class=target_class_raw,
                ref_subclass=ref_subclass,
                target_subclass=target_subclass,
                ref_names=ref_names,
                target_names=target_names,
                ref_topology=ref_topology,
                target_topology=target_topology,
            )
            data_store.save()

    def update_label(
        self,
        gers_id: str,
        target_id: str,
        new_label: str,
        labeler: str,
        session_id: str | None = None,
        labeled_at: str | None = None,
    ) -> bool:
        """Update an existing label's value.

        Preserves original metadata but updates label, labeler, and timestamp.
        Ids, the aligned stretch (``*_pct``) and the stored geometry are never touched.

        Args:
            gers_id: Overture reference segment ID
            target_id: Target segment ID
            new_label: New label value (match, no_match, unsure)
            labeler: Name of the labeler making the update
            session_id: Optional provenance stamp for the ``session_id`` column, such as
                ``label-audit-2026-12-10-pass1`` for a correction from a label audit. When None,
                the row keeps its session id.
            labeled_at: Optional ISO timestamp of the decision, for a correction decided
                before it is applied (such as a review recorded earlier). When None, the time
                of the update.

        Returns:
            True if found and updated, False if pair not found.
        """
        df = self.df
        mask = (df["gers_id"] == str(gers_id)) & (df["target_id"] == str(target_id))
        if not mask.any():
            return False

        idx = df[mask].index[-1]  # Latest entry for this pair
        set_cell(self._df, idx, "label", new_label)
        set_cell(self._df, idx, "labeler", labeler)
        set_cell(self._df, idx, "labeled_at", labeled_at or datetime.now(UTC).isoformat())
        if session_id is not None:
            set_cell(self._df, idx, "session_id", session_id)
        self.save()
        return True

    def delete_label(
        self,
        gers_id: str,
        target_id: str,
    ) -> bool:
        """Delete a label and its associated feature/geometry data.

        Removes from all three stores (human labels, features, data).

        Args:
            gers_id: Overture reference segment ID
            target_id: Target segment ID

        Returns:
            True if found and deleted, False if pair not found.
        """
        from .data_store import DataStore
        from .feature_store import FeatureStore

        df = self.df
        mask = (df["gers_id"] == str(gers_id)) & (df["target_id"] == str(target_id))
        if not mask.any():
            return False

        # Remove from labels
        self._df = df[~mask].reset_index(drop=True)
        self.save()

        # Remove from feature store
        fs = FeatureStore(self.dataset_id, features_dir=self.labels_dir / "features")
        fs.delete_pair(gers_id, target_id)

        # Remove from data store
        ds = DataStore(self.dataset_id, data_dir=self.labels_dir / "data")
        ds.delete_pair(gers_id, target_id)

        return True

    def get_labeled_pairs(self, labeler: str | None = None) -> set[tuple[str, str]]:
        """Get set of already-labeled (gers_id, target_id) pairs.

        Args:
            labeler: If provided, only return pairs labeled by this labeler.
        """
        df = self.df
        if df is None or len(df) == 0:
            return set()

        if labeler:
            df = df[df["labeler"] == labeler]

        if len(df) == 0:
            return set()
        return set(zip(df["gers_id"], df["target_id"], strict=True))

    def get_stats(self) -> dict[str, Any]:
        """Get labeling statistics."""
        df = self.df
        if df is None or len(df) == 0:
            return {"total": 0, "match": 0, "no_match": 0, "skip": 0}

        return {
            "total": len(df),
            "match": (df["label"] == "match").sum(),
            "no_match": (df["label"] == "no_match").sum(),
            "skip": (df["label"] == "skip").sum(),
            "unsure": (df["label"] == "unsure").sum(),
        }

    def remove_last(self) -> dict | None:
        """Remove the last label (for undo). Returns removed row or None."""
        df = self.df
        if df is None or len(df) == 0:
            return None

        last_row = df.iloc[-1].to_dict()
        self._df = df.iloc[:-1].reset_index(drop=True)
        self.save()
        return last_row

    @staticmethod
    def load_all(
        labels_dir: Path = DEFAULT_LABELS_DIR,
        skip_errors: bool = True,
        required_datasets: Collection[str] | None = None,
        exclude_datasets: Collection[str] | None = None,
        *,
        purpose: LabelPurpose = "development",
        include_holdout: bool = False,
    ) -> pd.DataFrame:
        """Load all human labels joined with features for ML training.

        Loads from normalized format:
        - labels/human/dataset=*/data.csv - Human labels (metadata)
        - labels/features/dataset=*/data.parquet - Computed features

        Args:
            labels_dir: Base labels directory (contains human/, features/ subdirs)
            skip_errors: If True (default), skip partitions that fail to load.
                        If False, raise an error on any loading failure.
            required_datasets: If provided, load only these datasets. In strict
                        mode every requested human and feature partition must exist.
            exclude_datasets: Datasets to omit before strict partition loading
                        and the human-feature join.
            purpose: Why the labels are read (``crosswalk.evaluation.holdout.LabelPurpose``).
                        The default, ``"development"``, leaves out the current
                        holdout (the test-tile pairs, and any held-out datasets) and the
                        reserved datasets; see ``label_exclusions`` and
                        ``drop_test_tile_rows``.
            include_holdout: With ``"development"``, keep the current holdout
                        (an explicit ``--include-holdout`` run).

        Returns:
            DataFrame with all labels joined with features and 'dataset' column

        Raises:
            ValueError: If skip_errors=False and any partition fails to load
        """
        from .feature_store import FeatureStore

        labels_dir = Path(labels_dir)
        human_dir = labels_dir / "human"
        features_dir = labels_dir / "features"

        # Load human labels
        human_labels = LabelStore.load_human_labels(
            human_dir,
            skip_errors=skip_errors,
            required_datasets=required_datasets,
            exclude_datasets=exclude_datasets,
            purpose=purpose,
            include_holdout=include_holdout,
        )
        if len(human_labels) == 0:
            return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS + FEATURE_COLUMNS + ["dataset"])

        # Features computed from a pinned snapshot leave the pairs its label
        # migration parked without features (docs/FEATURE_STUDY.md D3): leave
        # those labels out rather than failing the join.
        from .migration import drop_parked_labels

        human_labels = drop_parked_labels(human_labels, labels_dir, strict=not skip_errors)
        if len(human_labels) == 0:
            return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS + FEATURE_COLUMNS + ["dataset"])

        # Load features
        join_columns = ["gers_id", "target_id", "dataset"]
        if not skip_errors:
            missing_label_columns = sorted(set(join_columns) - set(human_labels.columns))
            if missing_label_columns:
                raise ValueError(
                    f"Human labels are missing training join columns: {missing_label_columns}"
                )
        human_datasets = set(human_labels["dataset"].dropna().astype(str))
        features = FeatureStore.load_all(
            features_dir,
            skip_errors=skip_errors,
            required_datasets=human_datasets if not skip_errors else None,
            exclude_datasets=None if not skip_errors else exclude_datasets,
            purpose=purpose,
            include_holdout=include_holdout,
        )
        if len(features) == 0:
            if not skip_errors:
                raise ValueError(
                    f"No feature rows found for required datasets: {sorted(human_datasets)}"
                )
            logger.warning(f"No features found in {features_dir}")
            return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS + FEATURE_COLUMNS + ["dataset"])

        if not skip_errors:
            missing_feature_columns = sorted(set(join_columns) - set(features.columns))
            if missing_feature_columns:
                raise ValueError(
                    f"Features are missing training join columns: {missing_feature_columns}"
                )

            duplicate_feature_mask = features.duplicated(join_columns, keep=False)
            if duplicate_feature_mask.any():
                sample = (
                    features.loc[duplicate_feature_mask, join_columns]
                    .sort_values(join_columns, kind="mergesort")
                    .head(5)
                    .to_dict("records")
                )
                raise ValueError(
                    f"{int(duplicate_feature_mask.sum())} feature rows have duplicate "
                    f"training join keys; sample: {sample}"
                )

            feature_keys = features[join_columns].drop_duplicates()
            missing_keys = human_labels[join_columns].merge(
                feature_keys,
                on=join_columns,
                how="left",
                indicator=True,
            )
            missing_keys = missing_keys[missing_keys["_merge"] == "left_only"]
            if not missing_keys.empty:
                sample = missing_keys[join_columns].head(5).to_dict("records")
                raise ValueError(
                    f"{len(missing_keys)} human labels are missing feature join keys; "
                    f"sample: {sample}"
                )

        # Drop feature_version from human labels if present — it belongs in
        # FeatureStore and having it on both sides creates _x/_y suffixes
        if "feature_version" in human_labels.columns:
            human_labels = human_labels.drop(columns=["feature_version"])

        # Join labels with features
        result = human_labels.merge(
            features,
            on=join_columns,
            how="inner",
        )

        if len(result) < len(human_labels):
            missing = len(human_labels) - len(result)
            logger.warning(f"{missing} labels missing features (run 'crosswalk backfill')")

        return _sort_bulk_rows(result)

    @staticmethod
    def load_human_labels(
        human_dir: Path = DEFAULT_HUMAN_LABELS_DIR,
        skip_errors: bool = True,
        required_datasets: Collection[str] | None = None,
        exclude_datasets: Collection[str] | None = None,
        *,
        purpose: LabelPurpose = "development",
        include_holdout: bool = False,
    ) -> pd.DataFrame:
        """Load human labels from normalized format.

        Args:
            human_dir: Directory containing human label CSVs (labels/human/)
            skip_errors: If True, skip partitions that fail to load.
            required_datasets: If provided, load only these dataset partitions.
            exclude_datasets: Dataset partitions to ignore.
            purpose: Why the labels are read; the default, ``"development"``, leaves out
                the current holdout (the test-tile pairs, and any held-out datasets) and the
                reserved datasets (see ``crosswalk.evaluation.holdout.label_exclusions``
                and ``drop_test_tile_rows``).
            include_holdout: With ``"development"``, keep the current holdout.

        Returns:
            DataFrame with human labels and 'dataset' column
        """
        human_dir = Path(human_dir)
        if not human_dir.exists():
            if not skip_errors and required_datasets:
                raise FileNotFoundError(f"Human-label partition directory is missing: {human_dir}")
            return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS + ["dataset"])

        dfs = []
        excluded = reader_exclusions(
            purpose=purpose,
            include_holdout=include_holdout,
            required_datasets=required_datasets,
            exclude_datasets=exclude_datasets,
        )
        if required_datasets is None:
            partition_dirs = sorted(human_dir.glob("dataset=*"), key=lambda path: path.name)
        else:
            partition_dirs = [
                human_dir / f"dataset={dataset_id}"
                for dataset_id in sorted({str(value) for value in required_datasets})
            ]
        for partition_dir in partition_dirs:
            dataset_id = partition_dir.name.removeprefix("dataset=")
            if dataset_id in excluded:
                continue
            if not partition_dir.is_dir():
                if not skip_errors:
                    raise FileNotFoundError(
                        f"Human-label partition is missing or is not a directory: {partition_dir}"
                    )
                continue
            csv_path = partition_dir / "data.csv"
            if not csv_path.exists():
                if skip_errors:
                    logger.warning(f"Human-label partition has no data.csv: {partition_dir}")
                    continue
                raise FileNotFoundError(f"Human-label partition has no data.csv: {partition_dir}")

            try:
                df = pd.read_csv(
                    csv_path,
                    dtype={"gers_id": str, "ref_id": str, "target_id": str},
                )
                df["dataset"] = dataset_id
                # Handle ref_id -> gers_id rename
                if "ref_id" in df.columns and "gers_id" not in df.columns:
                    df = df.rename(columns={"ref_id": "gers_id"})
                dfs.append(df)
            except Exception as e:
                if skip_errors:
                    logger.warning(f"Failed to load {csv_path}: {e}")
                else:
                    raise

        if dfs:
            # The test tiles' pairs leave development row by row; their target lines are in
            # labels/data beside labels/human.
            rows = drop_test_tile_rows(
                pd.concat(dfs, ignore_index=True),
                human_dir.parent,
                purpose=purpose,
                include_holdout=include_holdout,
            )
            return _sort_bulk_rows(rows.reset_index(drop=True))
        return pd.DataFrame(columns=HUMAN_LABEL_COLUMNS + ["dataset"])

    @staticmethod
    def load_agent_labels(
        agent_dir: Path = DEFAULT_AGENT_LABELS_DIR,
        skip_errors: bool = True,
        required_datasets: Collection[str] | None = None,
        exclude_datasets: Collection[str] | None = None,
        *,
        purpose: LabelPurpose = "development",
        include_holdout: bool = False,
    ) -> pd.DataFrame:
        """Load agent labels from normalized format.

        Args:
            agent_dir: Directory containing agent label CSVs (labels/agent/)
            skip_errors: If True, skip partitions that fail to load.
            required_datasets: If provided, load only these dataset partitions.
            exclude_datasets: Dataset partitions to ignore.
            purpose: Why the labels are read; the default, ``"development"``, leaves out
                the current holdout (the test-tile pairs, and any held-out datasets) and the
                reserved datasets (see ``crosswalk.evaluation.holdout.label_exclusions``
                and ``drop_test_tile_rows``).
            include_holdout: With ``"development"``, keep the current holdout.

        Returns:
            DataFrame with agent labels and 'dataset' column
        """
        agent_dir = Path(agent_dir)
        if not agent_dir.exists():
            if not skip_errors and required_datasets:
                raise FileNotFoundError(f"Agent-label partition directory is missing: {agent_dir}")
            return pd.DataFrame(columns=AGENT_LABEL_COLUMNS + ["dataset"])

        dfs = []
        excluded = reader_exclusions(
            purpose=purpose,
            include_holdout=include_holdout,
            required_datasets=required_datasets,
            exclude_datasets=exclude_datasets,
        )
        if required_datasets is None:
            partition_dirs = sorted(agent_dir.glob("dataset=*"), key=lambda path: path.name)
        else:
            partition_dirs = [
                agent_dir / f"dataset={dataset_id}"
                for dataset_id in sorted({str(value) for value in required_datasets})
            ]
        for partition_dir in partition_dirs:
            dataset_id = partition_dir.name.removeprefix("dataset=")
            if dataset_id in excluded:
                continue
            if not partition_dir.is_dir():
                if not skip_errors:
                    raise FileNotFoundError(
                        f"Agent-label partition is missing or is not a directory: {partition_dir}"
                    )
                continue
            csv_path = partition_dir / "data.csv"
            if not csv_path.exists():
                if skip_errors:
                    logger.warning(f"Agent-label partition has no data.csv: {partition_dir}")
                    continue
                raise FileNotFoundError(f"Agent-label partition has no data.csv: {partition_dir}")

            try:
                df = pd.read_csv(
                    csv_path,
                    dtype={"gers_id": str, "ref_id": str, "target_id": str},
                )
                df["dataset"] = dataset_id
                # Handle ref_id -> gers_id rename
                if "ref_id" in df.columns and "gers_id" not in df.columns:
                    df = df.rename(columns={"ref_id": "gers_id"})
                dfs.append(df)
            except Exception as e:
                if skip_errors:
                    logger.warning(f"Failed to load {csv_path}: {e}")
                else:
                    raise

        if dfs:
            rows = drop_test_tile_rows(
                pd.concat(dfs, ignore_index=True),
                agent_dir.parent,
                purpose=purpose,
                include_holdout=include_holdout,
            )
            return _sort_bulk_rows(rows.reset_index(drop=True))
        return pd.DataFrame(columns=AGENT_LABEL_COLUMNS + ["dataset"])
