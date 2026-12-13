"""Rules 4 to 6 over whole components, together or apart: the same rows.

Spark's ``pick_links_by_tile`` decides the candidates of many whole connected components
(of roads and segments joined by candidates) in one ``links.decide_links`` call, batched
by component label in each task, its rows in whatever order Spark gives them; the pandas
tiles decide all of them in one call. On ``test_differential``'s seeded random areas, and
its areas with rule 5's exact and near ties (``RULE_5_TIE_TOLERANCE``, broken by key
order), and its areas with foot and cycle ways, with their own network kind and declared a
network of sidewalks (rule 3b, ``sidewalk_network``), each component decided alone, all in one call, and random batches of whole
components with their rows shuffled give every candidate the same ``drop_reason`` and
``group``. Splitting a component between two calls changes rows, so the check has power.
``test_spark_tiles`` runs the batching itself (``spark._whole_components``) and a few seeds
through Spark with tiny batches and several tasks.
"""

import numpy as np
import pandas as pd
import pytest
from helpers import foot_cycle_area, random_area, tied_area
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from test_differential import FOOT_CYCLE_SEEDS, SEEDS, TIED_SEEDS

from crosswalk_engine import links
from crosswalk_engine.links import MEASURED_COLUMNS, decide_links


def sidewalk_network_area(seed):
    """``helpers.foot_cycle_area(seed)``, its roads declared a network of sidewalks."""
    pairs, floor, tile_m, halo_m, tables = foot_cycle_area(seed)
    return pairs, floor, tile_m, halo_m, {**tables, "network_kind": "sidewalks"}


def _screened_candidates(area, seed):
    """The area's candidates after rules 0 to 3b, with what rules 4 to 6 read, and each one's
    connected component of roads and segments named as Spark names it: by its smallest
    vertex, ``r`` and a road id or ``s`` and a segment id, as text. None for an area that
    every call refuses."""
    pairs, floor, _, _, tables = area(seed)
    try:
        screened = links.screen_links(pairs, floor, **tables)
    except ValueError:
        return None, floor, None
    candidates = screened[screened["drop_reason"].isna()]
    read = ["id", "base_id", *(["oneway"] if "oneway" in candidates else [])]
    candidates = candidates[[*read, "drop_reason", *MEASURED_COLUMNS]]
    n = len(candidates)
    vertices, index = np.unique(
        np.concatenate(
            [
                ("r" + candidates["id"].astype(str)).to_numpy(dtype=object),
                ("s" + candidates["base_id"].astype(str)).to_numpy(dtype=object),
            ]
        ),
        return_inverse=True,
    )
    graph = coo_matrix((np.ones(n), (index[:n], index[n:])), shape=(len(vertices),) * 2)
    found = connected_components(graph, directed=False)[1]
    # Vertices are sorted, so each component's first vertex is its smallest.
    _, first = np.unique(found, return_index=True)
    return candidates, floor, vertices[first[found[index[:n]]]]


def _answers(decided):
    return decided[["drop_reason", "group"]].astype(object).where(decided.notna(), None)


@pytest.mark.parametrize(
    ("area", "seed"),
    [(random_area, seed) for seed in SEEDS]
    + [(tied_area, seed) for seed in TIED_SEEDS]
    + [(foot_cycle_area, seed) for seed in FOOT_CYCLE_SEEDS]
    + [(sidewalk_network_area, seed) for seed in FOOT_CYCLE_SEEDS],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_deciding_whole_components_together_or_alone_gives_the_same_rows(area, seed):
    """Spark decides the candidates of many whole components in one ``decide_links`` call,
    in batches of components sorted by their label, its rows in whatever order Spark gives
    them. Each component decided alone, every component in one call, and random batches of
    whole components with their rows shuffled give every candidate the same ``drop_reason``
    and ``group``, rule 5's exact and near ties (``tied_area``) included."""
    candidates, floor, label = _screened_candidates(area, seed)
    if candidates is None or not len(candidates):
        return

    def decide(rows):
        return _answers(decide_links(candidates.iloc[rows], floor, keep_dropped=True))

    together = decide(np.arange(len(candidates)))
    names = np.unique(label)
    alone = pd.concat([decide(np.flatnonzero(label == k)) for k in names])
    pd.testing.assert_frame_equal(alone.loc[together.index], together)
    # Up to four batches of components, in label order, each batch's rows shuffled.
    rng = np.random.default_rng(seed)
    cuts = rng.choice(np.arange(1, len(names)), min(3, len(names) - 1), replace=False)
    batched = pd.concat(
        [
            decide(rng.permutation(np.flatnonzero(np.isin(label, chosen))))
            for chosen in np.split(names, np.sort(cuts))
        ]
    )
    pd.testing.assert_frame_equal(batched.loc[together.index], together)


def test_splitting_a_component_between_calls_changes_rows():
    """The test above has power: deciding a component's candidates in two calls, the first
    half in key order apart from the second, changes some rows on some seeds."""
    changed = 0
    for seed in SEEDS:
        candidates, floor, label = _screened_candidates(random_area, seed)
        if candidates is None or not len(candidates):
            continue
        together = _answers(decide_links(candidates, floor, keep_dropped=True))
        key = candidates["base_id"].astype(str) + "/" + candidates["id"].astype(str)
        parts = []
        for k in np.unique(label):
            rows = np.flatnonzero(label == k)
            rows = rows[np.argsort(key.to_numpy()[rows], kind="stable")]
            for half in np.array_split(rows, 2):
                if len(half):
                    part = candidates.iloc[half]
                    parts.append(_answers(decide_links(part, floor, keep_dropped=True)))
        split = pd.concat(parts).loc[together.index]
        changed += not split["drop_reason"].equals(together["drop_reason"])
    assert changed >= len(SEEDS) // 2
