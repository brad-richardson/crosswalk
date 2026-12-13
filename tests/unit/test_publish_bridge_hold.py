"""A bridge-only quality hold, the public ``generated_from`` and the snapshot's id column.

- ``quality_hold: {scope: bridges}`` keeps a dataset's ID bridge out of ``factory publish``
  but lets its approved source snapshot (``--targets``) through. Any other scope, or a
  malformed hold, still holds everything (fail-safe).
- Christchurch (``nz_christchurch_streets``) is the reserved held-out region with no labels
  yet: only its city file is approved for the bucket, so it carries a bridge-only hold.
- ``targets/index.json`` is public: ``generated_from`` must never be a local absolute path.
- A fetch sidecar without ``id_column`` falls back to the dataset YAML's.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from crosswalk.factory.licenses import LicenseRegistry
from crosswalk.factory.publish import assemble_staging, dataset_quality_hold
from crosswalk.factory.publish_targets import (
    TARGETS_INDEX_FILENAME,
    TARGETS_PREFIX,
    assemble_targets_staging,
    public_generated_from,
    resolve_snapshot_provenance,
)
from crosswalk.fetch.metadata import FetchMetadata, save_metadata
from crosswalk.filenames import PROJECT_ROOT

CHCH = "nz_christchurch_streets"
BRIDGE_HOLD = {"reason": "reserved held-out region", "since": "2026-12-13", "scope": "bridges"}


def _registry(*names: str) -> LicenseRegistry:
    entry = {
        "status": "approved",
        "geometry_status": "approved",
        "license": "L",
        "attribution": "A",
    }
    return LicenseRegistry(
        {
            "overture": {"attribution": "O", "url": "u", "license": "ODbL-1.0"},
            "datasets": {n: dict(entry) for n in names},
        }
    )


def _yaml(datasets_dir: Path, name: str, **extra) -> None:
    data = {"name": name, "display_name": name, "type": "road", **extra}
    (datasets_dir / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def _target(raw_dir: Path, name: str) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{name}_v1.0.parquet"
    pd.DataFrame({"id": ["a"], "geometry_wkt": ["LINESTRING(0 0, 1 1)"]}).to_parquet(path)
    return path


def _bridge(factory_root: Path, name: str) -> None:
    from .test_factory_publish_targets import _make_bridges_factory_dataset

    _make_bridges_factory_dataset(factory_root, name)


def test_a_bridge_only_hold_lets_the_target_snapshot_through(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    _yaml(datasets, "xx_held", quality_hold=BRIDGE_HOLD)
    _target(tmp_path / "raw", "xx_held")
    report = assemble_targets_staging(
        tmp_path / "raw", tmp_path / "staging", _registry("xx_held"), datasets_dir=datasets
    )
    assert [d.dataset for d in report.published] == ["xx_held"]


def test_a_bridge_only_hold_still_holds_the_bridge(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    _yaml(datasets, "xx_held", quality_hold=BRIDGE_HOLD)
    _bridge(tmp_path / "factory", "xx_held")
    report = assemble_staging(
        tmp_path / "factory",
        tmp_path / "staging",
        _registry("xx_held"),
        datasets_dir=datasets,
        generated_at="fixed",
    )
    held = [d for r in report.releases for d in r.datasets]
    assert len(held) == 1 and not held[0].published
    assert held[0].reason.startswith("quality hold: reserved held-out region")


def test_any_other_scope_holds_the_target_snapshot_too(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    for name, scope in (("xx_a", "targets"), ("xx_b", "Bridges"), ("xx_c", ["bridges"])):
        _yaml(datasets, name, quality_hold={"reason": "r", "scope": scope})
        _target(tmp_path / "raw", name)
    report = assemble_targets_staging(
        tmp_path / "raw",
        tmp_path / "staging",
        _registry("xx_a", "xx_b", "xx_c"),
        datasets_dir=datasets,
    )
    assert report.n_published == 0


def test_christchurch_holds_its_bridge_but_not_its_city_file(tmp_path):
    hold = dataset_quality_hold(CHCH)
    assert hold is not None and hold["scope"] == "bridges"
    _target(tmp_path / "raw", CHCH)
    report = assemble_targets_staging(
        tmp_path / "raw",
        tmp_path / "staging",
        LicenseRegistry.load(),
        datasets=[CHCH],
    )
    assert [d.dataset for d in report.published] == [CHCH]


def test_generated_from_is_never_a_local_absolute_path(tmp_path):
    assert public_generated_from(PROJECT_ROOT / "data" / "raw") == "data/raw"
    outside = tmp_path / "somewhere" / "raw"
    assert not Path(public_generated_from(outside)).is_absolute()
    _target(outside, "xx_ok")
    assemble_targets_staging(
        outside, tmp_path / "staging", _registry("xx_ok"), datasets_dir=tmp_path
    )
    index = json.loads((tmp_path / "staging" / TARGETS_PREFIX / TARGETS_INDEX_FILENAME).read_text())
    assert not Path(index["generated_from"]).is_absolute()
    assert str(tmp_path) not in json.dumps(index)


def test_sidecar_without_id_column_falls_back_to_the_dataset_yaml(tmp_path):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    _yaml(datasets, "xx_ok", fetch={"id_column": "StreetCentreLineID"})
    path = _target(tmp_path / "raw", "xx_ok")
    save_metadata(
        path, FetchMetadata(fetched_at=datetime(2026, 12, 13, tzinfo=UTC), source="arcgis")
    )
    prov = resolve_snapshot_provenance(path, "xx_ok", datasets_dir=datasets)
    assert prov.provenance_from == "sidecar"
    assert prov.id_column == "StreetCentreLineID"


def test_generated_from_reads_data_raw_through_a_symlinked_data_dir(tmp_path, monkeypatch):
    """A checkout whose data/ is a symlink to another disk still records data/raw."""
    repo, elsewhere = tmp_path / "repo", tmp_path / "disk" / "crosswalk-data"
    (elsewhere / "raw").mkdir(parents=True)
    repo.mkdir()
    (repo / "data").symlink_to(elsewhere)
    monkeypatch.setattr("crosswalk.filenames.PROJECT_ROOT", repo)
    assert public_generated_from(repo / "data" / "raw") == "data/raw"
