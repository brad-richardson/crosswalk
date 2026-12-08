# crosswalk_engine

Compares a road with an Overture segment: where the two lines overlap, and 34 numbers that
describe how alike they are. Crosswalk's small model reads those numbers to decide whether
the two are the same road.

Each result depends only on the two roads in the pair. There is no road network, spatial
index or file access, so pairs can be split across Spark workers in any way.

```python
from shapely import LineString

from crosswalk_engine.features import Roads, compute_features

ref = Roads([LineString([(0, 0), (100, 0)])], names=["Main Street"], classes=["residential"])
target = Roads([LineString([(0, 2), (100, 2)])], names=["Main St"], classes=["residential"])
result = compute_features(ref, target)
result.matrix  # one row per pair, columns in contract.FEATURE_NAMES order
result.alignments  # the overlap, as fractions along each line
```

Things to know:

- **Coordinates are in metres.** Project to a local system such as UTM first. Degrees give
  wrong numbers without an error.
- **Names** can be plain strings or Overture `names` structs. With structs, the most alike
  pair of names is compared.
- **Unusable lines** (missing, empty, zero length or not a LineString) give a row of NaN and
  no alignment. Don't score those rows.
- **Column order matters.** XGBoost doesn't check names when it is given an array.

| Module | What it does |
|---|---|
| `contract` | Feature names, in model order |
| `features` | The entry point: pairs in, feature matrix out |
| `alignment` | Finds the overlap between two lines |
| `geometry` | Distance, offset and shape features |
| `names` | Name clean-up and similarity |
| `road_classes` | Road class similarity and typical widths |
| `kernels` | Compiled helpers |

## Rules for changes

- Import only within this package (with relative imports) and from the dependencies in
  `pyproject.toml`, never from `crosswalk`. The folder must work when copied elsewhere.
- After changing a compiled function in `kernels.py` or `alignment.py`, delete crosswalk's
  numba cache (`find src engine -name '*.nb[ic]' -delete`). Compiled code in `src` that calls
  it isn't rebuilt by itself.
- Crosswalk trains on these same functions. A change to any value needs a `FEATURE_VERSION`
  bump and a retrained model.
