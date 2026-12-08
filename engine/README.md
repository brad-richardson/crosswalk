# crosswalk_engine

Decides whether a road is the same as an Overture segment, and where the two overlap.

Each result depends only on the two roads in the pair. There is no road network, spatial
index or file access, so pairs can be split across Spark workers in any way. Scoring a pair
takes about 1 ms on one core.

```python
import json
from pathlib import Path

from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

model = MatchModel.load(
    Path("spark_model.json").read_bytes(), json.loads(Path("spark_manifest.json").read_text())
)
score_pairs(pairs, model)  # pairs is a pandas table with one row per pair
```

| id | base_id | probability | start | end | base_start | base_end | is_reversed |
|---|---|---|---|---|---|---|---|
| road-1 | segment-7 | 0.98 | 0.0 | 1.0 | 0.0 | 0.5 | true |

`scoring.py` describes every input and output column. For Spark, `spark.find_nearby_pairs`
and `spark.score_nearby_pairs` do the same from a table of roads and one of segments. What to
accept, and which segment to pick when several match, is up to the caller.

Things to know:

- **Geometry is WKB in longitude and latitude.** Each pair is projected to metres in the
  segment's UTM zone. The functions below `score_pairs` expect metres.
- **Names** can be plain strings or Overture `names` structs. With structs, the most alike
  pair of names is compared.
- **Pairs that can't be compared** (a missing, broken, empty, zero-length or multi-part line)
  keep their row, with every value missing. Coordinates that aren't in degrees raise an error.
- **Results can differ slightly between machines.** Where an overlap ends is sometimes a close
  call, and rounding in the last digit can tip it. About 3% of real pairs change by more than
  0.001 in probability, and 1 in 1,000 cross 0.5.
- **The model must match the code.** Loading fails if the model expects other features, or
  was saved by a newer XGBoost.

| Module | What it does |
|---|---|
| `scoring` | The entry point: a table of pairs in, probabilities and overlaps out |
| `spark` | Optional: finds nearby pairs with Sedona, and scores them on the workers |
| `model` | Loads the model and calibrates its scores |
| `projection` | Longitude and latitude to metres |
| `features` | Aligned pairs to a feature matrix |
| `contract` | The 34 feature names, in model order |
| `alignment` | Finds the overlap between two lines |
| `geometry`, `names`, `road_classes` | The features themselves |
| `kernels` | Compiled helpers |

## Copying it elsewhere

Copy `crosswalk_engine/`, the two model files from `src/crosswalk/_model/`
(`spark_model.json` and `spark_manifest.json`), and `examples/scored_pairs.json`.

The examples are 171 made-up pairs with the expected output, features and raw score. They
cover reversed, partial, curved and very short roads, the far north, the antimeridian and
unusable input. `tests/engine/test_examples.py` shows how to check against them.

## Rules for changes

- Import only within this package (with relative imports) and from the dependencies in
  `pyproject.toml`, never from `crosswalk`. The folder must work when copied elsewhere.
- After changing a compiled function in `kernels.py` or `alignment.py`, delete crosswalk's
  numba cache (`find src engine -name '*.nb[ic]' -delete`). Compiled code in `src` that calls
  it isn't rebuilt by itself.
- Crosswalk trains on these same functions. A change to any feature value needs a
  `FEATURE_VERSION` bump and a retrained model.
- After a feature change or a new Spark model, run `scripts/build_engine_examples.py`.
