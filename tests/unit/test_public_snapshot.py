"""The public rebuild can use S1's existing objects without fetching withheld inputs."""

import hashlib
import json
import runpy
import sys
import urllib.error
from pathlib import Path

import pytest

from crosswalk.factory.licenses import LicenseRegistry
from crosswalk.labeling.snapshot import SnapshotManifest

ROOT = Path(__file__).resolve().parents[2]


def test_public_snapshot_contains_only_the_approved_inputs_from_s1():
    snapshots = ROOT / "labels" / "snapshots"
    original = SnapshotManifest.from_json((snapshots / "S1.json").read_text())
    public = SnapshotManifest.from_json((snapshots / "S2.json").read_text())
    registry = LicenseRegistry.load()
    approved = {
        name: entry
        for name, entry in original.datasets.items()
        if registry.decision(name).geometry_approved
    }
    assert public.snapshot_id == "S2"
    assert public.schema_version == original.schema_version
    assert public.params == original.params
    assert public.datasets == approved
    assert public.labels_data_sha256 == {
        name: original.labels_data_sha256[name] for name in approved
    }
    segments = {entry["overture"] for entry in approved.values()}
    assert public.utm_epsg == {name: original.utm_epsg[name] for name in segments}
    assert public.overture_releases == {name: original.overture_releases[name] for name in segments}
    inputs = segments | {entry["target"] for entry in approved.values()}
    inputs.update(name.replace("_segments_", "_connectors_") for name in segments)
    files = inputs | {name + ".meta.yaml" for name in inputs}
    assert public.files == {name: original.files[name] for name in files if name in original.files}


@pytest.mark.parametrize("snapshot, prefix", [("S2", "S1"), ("S1", "S1"), ("S3", "S3")])
def test_fetch_uses_the_requested_manifest_and_destination(tmp_path, monkeypatch, snapshot, prefix):
    script = ROOT / "scripts" / "fetch_snapshot.py"
    manifest_dir = tmp_path / "labels" / "snapshots"
    manifest_dir.mkdir(parents=True)
    bucket = tmp_path / "bucket"
    (bucket / prefix).mkdir(parents=True)
    (bucket / prefix / "public").write_bytes(b"ok")
    manifest = {"files": {"public": {"sha256": hashlib.sha256(b"ok").hexdigest()}}}
    (manifest_dir / f"{snapshot}.json").write_text(json.dumps(manifest))
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setattr(sys, "argv", [str(script), snapshot, "--base", bucket.as_uri()])
    assert main(tmp_path) == 0
    dest = tmp_path / "data" / "snapshots" / snapshot
    assert json.loads((dest / "manifest.json").read_text()) == manifest
    assert (dest / "public").read_bytes() == b"ok"
    (dest / "public").write_bytes(b"stale")
    (bucket / prefix / "public").write_bytes(b"wrong")
    assert main(tmp_path) == 1
    assert not (dest / "public").exists()


def test_missing_public_object_reports_remote_path(tmp_path, monkeypatch, capsys):
    script = ROOT / "scripts" / "fetch_snapshot.py"
    manifests = tmp_path / "labels" / "snapshots"
    manifests.mkdir(parents=True)
    (manifests / "S2.json").write_text(json.dumps({"files": {"absent": {"sha256": "0" * 64}}}))
    monkeypatch.setattr(sys, "argv", [str(script), "S2"])

    def missing(request, **kwargs):
        raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", missing)
    assert runpy.run_path(str(script))["main"](tmp_path) == 2
    message = capsys.readouterr().out
    assert "S1/absent" in message
    assert "withheld" not in message
