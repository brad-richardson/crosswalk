"""The one-time read of the feature-study holdout for v1.0 (``docs/V1_HOLDOUT_REGISTRATION.md``).

**Run it once, after the registration is merged, and only when Brad says so.** It spends the
holdout: there is no second read.

    uv run python research/v1_gate_2026-12/read_holdout.py <registration commit> [twin dir]

Before it loads any holdout row it refuses (and loads nothing) unless:

- it runs from the repository root, before the registered time limit, in a tree with no tracked
  changes;
- no result exists (beside this file, at HEAD or on ``origin/main``) and no start marker exists
  (in the clone's shared git directory, so every worktree of the clone sees it);
- the registration at ``<registration commit>`` (an ancestor of HEAD and of ``origin/main``) and
  in the working tree is the approved one (:data:`REGISTRATION_BLOB`);
- ``holdout.json`` and ``holdout_keys.csv`` are the frozen files, ``holdout.json`` names the
  key list's sha256 and the regions of ``crosswalk.evaluation.holdout.V1_READ_REGIONS``
  (``HOLDOUT_REGIONS`` until the read; the current holdout is empty since);
- ``FEATURE_VERSION`` is the registered one;
- the development twin (``model.json`` and ``manifest.json`` in ``twin dir``, default
  ``data/v1_gate/twin``; built there from development labels if missing) has the pinned
  model and calibration hashes.

It then fits the descriptive seed-43–46 twins (development labels only), writes the start
marker, and loads the holdout. Before scoring it refuses, and removes the marker, if the loader
doesn't accept exactly :data:`EXPECTED_LOADED_ROWS` holdout rows or a frozen verdict changed.
It scores the frozen keys once, writes the gated result atomically, prints the verdict, and only
then adds the descriptive extras (an error there is recorded, not raised). It prints aggregates
only, never a pair.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dev_reference as dev  # noqa: E402

REPO = HERE.parents[1]
REGISTRATION = Path("docs/V1_HOLDOUT_REGISTRATION.md")
STUDY = Path("research/feature_study_2026-12")
HOLDOUT_JSON = STUDY / "holdout.json"
HOLDOUT_KEYS = STUDY / "holdout_keys.csv"
RESULT_PATH = Path("research/v1_gate_2026-12/holdout_read_result.json")
RESULT = REPO / RESULT_PATH
MARKER_NAME = "crosswalk-v1-holdout-read.started"
DEFAULT_TWIN = Path("data/v1_gate/twin")

#: Git blob of the approved registration (``git rev-parse <commit>:docs/V1_HOLDOUT_REGISTRATION.md``).
REGISTRATION_BLOB = "225483d5b94ae5f35778642188814d92f72565f2"
HOLDOUT_JSON_SHA256 = "3eab36d4a6db85f659c756d9a1a3ea4112a25e0451da89d0f6a3312745431605"
HOLDOUT_KEYS_BLOB = "06decc8ad6c43e273c7b85aac9b385734d829033"
FEATURE_VERSION = "2026-12-10.3"
TWIN_MODEL_SHA256 = "a47b6a45d0bb79a6030f9f5efb78f05bd3160c44efd9d2ba59711a0ab4a3aca3"
TWIN_CALIBRATION_SHA256 = "5b5d47e37a0359038e4e01a868be719eb340b508dfa01311eb0ee80ebda98f42"
#: Holdout rows the training loader accepts: the shipped refit's 4,975 human rows (its
#: manifest) less the twin's 4,057 development rows, read through the same loader.
EXPECTED_LOADED_ROWS = 918
LAST_DAY = date(2026, 12, 31)

#: The approved bar (2026-12-11) and the confidence rule.
BAR = {"precision": 0.88, "lower90": 0.80, "recall": 0.85, "mcc": 0.72}
N_BOOT = 10_000
BOOT_SEED = 20261211
DESCRIPTIVE_SEEDS = (43, 44, 45, 46)
LOW_PRECISION = 0.75
SLICE_MIN_LABELS = 100
SLICE_MIN_REGIONS = 2


class ReadRefused(RuntimeError):
    """A precondition of the read failed; nothing of the holdout was scored."""


# --- preflight: nothing here reads a holdout row -------------------------------------------


def _git(*args: str, cwd: Path = REPO, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if out.returncode and check:
        raise ReadRefused(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip() if not out.returncode else ""


def _git_ok(*args: str, cwd: Path = REPO) -> bool:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False).returncode == 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def marker_path(root: Path = REPO) -> Path:
    """The start marker, in the git directory every worktree of this clone shares."""
    common = Path(_git("rev-parse", "--git-common-dir", cwd=root))
    return (common if common.is_absolute() else root / common) / MARKER_NAME


def check_environment(root: Path = REPO, today: date | None = None) -> None:
    """Repository root, within the time limit, no tracked changes, HEAD is a fresh origin/main
    (so a result committed from another clone is seen)."""
    if Path.cwd().resolve() != root.resolve():
        raise ReadRefused(f"run from the repository root ({root}): label paths are relative")
    if (today or datetime.now(UTC).date()) > LAST_DAY:
        raise ReadRefused(f"past the registered time limit ({LAST_DAY}): Brad decides")
    if _git("status", "--porcelain", "--untracked-files=no", cwd=root):
        raise ReadRefused("the tree has tracked changes: commit or stash first")
    _git("fetch", "--quiet", "origin", "main", cwd=root)
    if _git("rev-parse", "HEAD", cwd=root) != _git("rev-parse", "origin/main", cwd=root):
        raise ReadRefused("HEAD isn't origin/main: check out the current main")


def check_not_read(result: Path = RESULT, started: Path | None = None, root: Path = REPO) -> None:
    """The read happens once: refuse if a result or a start marker exists anywhere we can see."""
    started = started if started is not None else marker_path(root)
    for path in (result, started):
        if Path(path).exists():
            raise ReadRefused(f"{path} exists: the holdout has been read (or a read started)")
    for ref in ("HEAD", "origin/main"):
        if _git_ok("cat-file", "-e", f"{ref}:{RESULT_PATH.as_posix()}", cwd=root):
            raise ReadRefused(f"{ref} already has {RESULT_PATH}: the holdout has been read")


def check_registration(commit: str, *, blob: str = REGISTRATION_BLOB, root: Path = REPO) -> str:
    """The approved registration is at ``commit`` (merged: an ancestor of HEAD and of
    origin/main) and in the working tree."""
    if blob == "PENDING":
        raise ReadRefused("no approved registration is pinned (REGISTRATION_BLOB)")
    full = _git("rev-parse", "--verify", f"{commit}^{{commit}}", cwd=root)
    for ref in ("HEAD", "origin/main"):
        if not _git_ok("merge-base", "--is-ancestor", full, ref, cwd=root):
            raise ReadRefused(f"registration commit {full[:12]} isn't on {ref}")
    at_commit = _git("rev-parse", f"{full}:{REGISTRATION.as_posix()}", cwd=root)
    in_tree = _git("hash-object", str(root / REGISTRATION), cwd=root)
    if at_commit != blob or in_tree != blob:
        raise ReadRefused(
            f"registration blob {at_commit} at {full[:12]}, {in_tree} in the tree; approved {blob}"
        )
    return full


def check_holdout_record(
    root: Path = REPO,
    *,
    json_sha256: str = HOLDOUT_JSON_SHA256,
    keys_blob: str = HOLDOUT_KEYS_BLOB,
) -> None:
    """The frozen holdout files, checked by hash only (no key or verdict is read here)."""
    from crosswalk.evaluation.holdout import V1_READ_REGIONS

    record_path, keys_path = root / HOLDOUT_JSON, root / HOLDOUT_KEYS
    if _sha256(record_path) != json_sha256:
        raise ReadRefused(f"{HOLDOUT_JSON} differs from the freeze")
    if _git("hash-object", str(keys_path), cwd=root) != keys_blob:
        raise ReadRefused(f"{HOLDOUT_KEYS} differs from the freeze")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["label_keys"]["sha256"] != _sha256(keys_path):
        raise ReadRefused(f"{HOLDOUT_KEYS} doesn't match the sha256 in {HOLDOUT_JSON}")
    regions = {r: sorted(d) for r, d in record["regions"].items()}
    if regions != {r: sorted(d) for r, d in V1_READ_REGIONS.items()}:
        raise ReadRefused("V1_READ_REGIONS differs from holdout.json")


def check_versions() -> None:
    from crosswalk.config import FEATURE_VERSION as current

    if current != FEATURE_VERSION:
        raise ReadRefused(f"FEATURE_VERSION is {current}, registered {FEATURE_VERSION}")


def twin_files(
    twin: Path,
    *,
    model_sha256: str = TWIN_MODEL_SHA256,
    calibration_sha256: str = TWIN_CALIBRATION_SHA256,
) -> tuple[bytes, dict]:
    """The pinned twin, built from development labels if it isn't on disk."""
    twin = Path(twin)
    if not (twin / "model.json").is_file() or not (twin / "manifest.json").is_file():
        print(f"building the development twin in {twin} (development labels only)", flush=True)
        dev.build_twin(twin)
    model_json = (twin / "model.json").read_bytes()
    manifest = json.loads((twin / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(model_json).hexdigest() != model_sha256:
        raise ReadRefused(f"{twin}/model.json isn't the registered twin")
    if dev.calibration_sha256(manifest) != calibration_sha256:
        raise ReadRefused(f"{twin}/manifest.json has other calibration knots than the twin")
    if manifest.get("feature_version") != FEATURE_VERSION:
        raise ReadRefused("the twin's feature_version isn't the registered one")
    # The registered twin predates manifests' model_sha256, which MatchModel.load requires
    # since engine 0.6.0. Its model file was just checked against the registered hash.
    return model_json, {**manifest, "model_sha256": hashlib.sha256(model_json).hexdigest()}


def provenance(root: Path = REPO) -> dict:
    """What ran: HEAD and the blobs of the read's own code."""
    return {
        "head": _git("rev-parse", "HEAD", cwd=root),
        "read_holdout_py": _git("hash-object", str(HERE / "read_holdout.py"), cwd=root),
        "dev_reference_py": _git("hash-object", str(HERE / "dev_reference.py"), cwd=root),
    }


def descriptive_models() -> dict:
    """The seed-43-46 twins (development labels only), fitted before the holdout is opened."""
    frame, osm = dev.load_frames()
    Xo, yo, go, wo = dev.osm_arrays(osm)
    seg = frame.meta["seg_group"].to_numpy()
    return {
        seed: dev.twin_fit(frame.X, frame.y, seg, Xo, yo, go, wo, seed, 4)
        for seed in DESCRIPTIVE_SEEDS
    }


# --- the read --------------------------------------------------------------------------------


def load_holdout(root: Path = REPO):
    """The frozen key list's holdout rows: features as training reads them, frozen verdicts.

    Returns (X, rows, counts): ``rows`` has region (``V1_READ_REGIONS``), type and y. Refuses,
    before any scoring, if the loader doesn't accept :data:`EXPECTED_LOADED_ROWS` holdout rows
    or a frozen verdict changed.
    """
    from crosswalk.evaluation import harness
    from crosswalk.evaluation.holdout import V1_READ_DATASETS, V1_READ_REGIONS, v1_read_holdout

    with v1_read_holdout():  # the loader's path at the read: the v1.0 holdout opted in
        frame = harness.load_eval_frame(
            root / dev.LABELS, dev.feature_names(), include_holdout=True
        )
    held = frame.meta["dataset"].isin(V1_READ_DATASETS).to_numpy()
    meta = frame.meta.loc[held, ["dataset", "gers_id", "target_id", "label"]].reset_index()
    keys = pd.read_csv(root / HOLDOUT_KEYS, dtype=str)[["dataset", "gers_id", "target_id", "label"]]
    joined = meta.merge(
        keys,
        on=["dataset", "gers_id", "target_id"],
        how="left",
        suffixes=("", "_frozen"),
        validate="one_to_one",
    )
    frozen = joined["label_frozen"].notna().to_numpy()
    changed = int((joined.loc[frozen, "label"] != joined.loc[frozen, "label_frozen"]).sum())
    counts = {
        "holdout_rows_loaded": int(len(joined)),
        "rows_added_after_freeze_left_out": int((~frozen).sum()),
        "frozen_keys": int(len(keys)),
        "frozen_keys_read": int(frozen.sum()),
        "frozen_keys_not_loaded": int(len(keys) - frozen.sum()),
        "frozen_verdicts_changed": changed,
    }
    if counts["holdout_rows_loaded"] != EXPECTED_LOADED_ROWS:
        raise ReadRefused(
            f"the loader accepts {counts['holdout_rows_loaded']} holdout rows, registered "
            f"{EXPECTED_LOADED_ROWS}"
        )
    if changed:
        raise ReadRefused(f"{changed} frozen holdout verdicts changed since the freeze")
    rows = joined.loc[frozen].reset_index(drop=True)
    region_of = {d: r for r, ds in V1_READ_REGIONS.items() for d in ds}
    rows["region"] = rows["dataset"].map(region_of)
    rows["type"] = [dev.dataset_type(d) for d in rows["dataset"]]
    rows["y"] = (rows["label"] == "match").astype(int)
    X = frame.X[rows["index"].to_numpy()]
    return X, rows.drop(columns=["index", "label", "label_frozen"]), counts


def region_statistics(df: pd.DataFrame, prob: str) -> tuple[pd.DataFrame, dict]:
    """Per-region rates (with ECE over scored rows) and their macro (NaN skipped)."""
    from crosswalk.matching.calibration import expected_calibration_error

    table = dev.unit_table(df, "region", prob)
    eces = []
    for _, g in df.groupby("region", sort=True):
        ok = g[prob].notna().to_numpy()
        eces.append(
            expected_calibration_error(g[prob].to_numpy()[ok], g["y"].to_numpy()[ok])
            if ok.any()
            else float("nan")
        )
    table["ece"] = eces
    return table, dev.macro(table)


def bootstrap_precision(table: pd.DataFrame) -> dict:
    """Percentile bootstrap over the regions of macro precision (registered seed)."""
    if table["precision"].notna().sum() == 0:
        return {"n_boot": N_BOOT, "seed": BOOT_SEED, "lower90": float("nan")}
    rng = np.random.default_rng(BOOT_SEED)
    boots = dev.bootstrap_macro(table, "precision", rng, N_BOOT)
    p5, p10, p50, p90, p95 = np.percentile(boots, [5, 10, 50, 90, 95])
    return {
        "n_boot": N_BOOT,
        "seed": BOOT_SEED,
        "lower90": float(p10),
        "percentiles_5_10_50_90_95": [float(x) for x in (p5, p10, p50, p90, p95)],
    }


def verdict(macro: dict, lower90: float) -> dict:
    """Pass, conditional (primary passes, a guard fails) or fail, per the registration."""
    checks = {
        "precision": macro["precision"] >= BAR["precision"],
        "lower90": lower90 >= BAR["lower90"],
        "recall": macro["recall"] >= BAR["recall"],
        "mcc": macro["mcc"] >= BAR["mcc"],
    }
    checks = {k: bool(v) for k, v in checks.items()}  # NaN compares False: a failed check
    primary = checks["precision"] and checks["lower90"]
    guards = checks["recall"] and checks["mcc"]
    outcome = "pass" if primary and guards else "conditional" if primary else "fail"
    return {"outcome": outcome, "bar": BAR, "checks": checks}


def gated_result(df: pd.DataFrame) -> dict:
    """The registered statistics at the operating point: per region, macro, bootstrap, verdict."""
    table, mac = region_statistics(df, "probability")
    boot = bootstrap_precision(table)
    return {
        "verdict": verdict(mac, boot["lower90"]),
        "macro": mac,
        "bootstrap": boot,
        "per_region": table.to_dict("records"),
        "regions_without_mcc": sorted(table.loc[table["mcc"].isna(), "region"].tolist()),
    }


def slices(df: pd.DataFrame) -> dict:
    out = {}
    for kind, g in df.groupby("type", sort=True):
        _, mac = region_statistics(g, "probability")
        out[kind] = {
            "labels": int(len(g)),
            "regions": int(g["region"].nunique()),
            "reportable": bool(
                len(g) >= SLICE_MIN_LABELS and g["region"].nunique() >= SLICE_MIN_REGIONS
            ),
            "macro": mac,
            "pooled": dev.rates(dev.counts(g["y"].to_numpy(), g["probability"].to_numpy())),
        }
    return out


def descriptive(df: pd.DataFrame, X: np.ndarray, models: dict) -> dict:
    """Reported, not gated."""
    raw_table, raw_macro = region_statistics(df, "raw")
    seeds = {}
    unusable = np.isnan(X).all(axis=1)  # as MatchModel: such a row has no score
    for seed, (model, calibrator) in models.items():
        p = calibrator.transform(model.predict_proba(X)[:, 1])
        p[unusable] = np.nan
        seeds[str(seed)] = region_statistics(df.assign(probability=p), "probability")[1]
    table = dev.unit_table(df, "region", "probability")
    return {
        "pooled": dev.rates(dev.counts(df["y"].to_numpy(), df["probability"].to_numpy())),
        "raw_at_0.5": {"macro": raw_macro, "per_region": raw_table.to_dict("records")},
        "slices": slices(df),
        "regions_below_precision_0.75": sorted(
            table.loc[table["precision"] < LOW_PRECISION, "region"].tolist()
        ),
        "seeds_43_46": seeds,
    }


def _clean(value):
    """JSON-safe: NaN and infinities become null."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_atomic(path: Path, data: dict, *, exclusive: bool) -> None:
    """Write JSON through a temporary file; ``exclusive`` refuses an existing ``path``."""
    path = Path(path)
    if exclusive and path.exists():
        raise ReadRefused(f"{path} exists")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_clean(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run(
    commit: str,
    twin: Path,
    *,
    result: Path = RESULT,
    started: Path | None = None,
    root: Path = REPO,
) -> dict:
    from crosswalk_engine.model import MatchModel

    check_environment(root)
    started = started if started is not None else marker_path(root)
    check_not_read(result, started, root)
    full = check_registration(commit, root=root)
    check_holdout_record(root)
    check_versions()
    model_json, manifest = twin_files(twin)
    model = MatchModel.load(model_json, manifest)
    ran = provenance(root)
    print("fitting the descriptive seed-43-46 twins (development labels only)", flush=True)
    models = descriptive_models()

    with open(started, "x", encoding="utf-8") as f:
        json.dump({"started_at": datetime.now(UTC).isoformat(), "registration": full}, f)
    try:
        X, df, counts = load_holdout(root)
        phys = dev.feature_names().index(dev.ENGINE_PHYSICAL_FEATURES[0])
        if not np.isnan(X[:, phys:]).all():  # by construction: load_eval_frame sets them NaN
            raise ReadRefused("holdout rows carry physical values; physical_conflict would apply")
    except BaseException:
        started.unlink()  # nothing scored: the read may be retried once the cause is fixed
        raise

    # Scored from here on: the marker stays whatever happens, so there is no second read.
    raw = model.predict_raw_scores(X)
    df["raw"] = raw
    df["probability"] = model.calibrate(raw)  # NaN (unscored) is never >= 0.5: not a match
    out = {
        "registration": {"commit": full, "blob": REGISTRATION_BLOB},
        "ran": ran,
        "read_at": datetime.now(UTC).isoformat(),
        "model": {
            "model_sha256": TWIN_MODEL_SHA256,
            "calibration_sha256": TWIN_CALIBRATION_SHA256,
            "model_version": model.version,
            "feature_version": FEATURE_VERSION,
        },
        "operating_point": "calibrated probability >= 0.5, physical_conflict false (no city "
        "row has physical values)",
        "rows": {**counts, "unscored": int(np.isnan(raw).sum())},
    }
    try:
        out.update(gated_result(df))
    except Exception as exc:  # keep what was scored: never lose the one read silently
        out["error"] = f"gated statistics failed: {exc!r}"
        write_atomic(result, out, exclusive=True)
        raise
    write_atomic(result, out, exclusive=True)
    print_summary(out)
    try:
        out["descriptive"] = descriptive(df, X, models)
    except Exception as exc:
        out["descriptive_error"] = repr(exc)
    write_atomic(result, out, exclusive=False)
    print(f"wrote {result}")
    return out


def print_summary(out: dict) -> None:
    v, m, b = out["verdict"], out["macro"], out["bootstrap"]
    print(f"VERDICT: {v['outcome'].upper()}  checks {v['checks']}", flush=True)
    print(
        f"macro over {m['units']} regions: precision {m['precision']:.4f} (90% lower bound "
        f"{b['lower90']:.4f}), recall {m['recall']:.4f}, MCC {m['mcc']:.4f}"
    )
    for row in out["per_region"]:
        print(
            f"  {row['region']:10s} n {row['n']:4.0f}  wrong {row['wrong']:3.0f}  missed "
            f"{row['missed']:3.0f}  precision {row['precision']:.3f}  recall {row['recall']:.3f}"
        )


def main(argv: list[str]) -> None:
    if not argv or len(argv) > 2:
        raise SystemExit(__doc__)
    run(argv[0], Path(argv[1]) if len(argv) > 1 else REPO / DEFAULT_TWIN)


if __name__ == "__main__":
    main(sys.argv[1:])
