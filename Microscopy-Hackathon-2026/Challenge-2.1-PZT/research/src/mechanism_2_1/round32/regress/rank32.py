"""Post-hoc allocation of the R30 to R32 reduction in prediction RMSE.

Each value comes from a separately trained subset, with the R30 features
always included. The unit is nm of RMSE reduction, not physical force.
"""
import csv
from collections import defaultdict
from itertools import permutations
from math import isclose, sqrt
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
features = "ABC"
orders = list(permutations(features))
subsets = {"", "A", "B", "C", "AB", "AC", "BC", "ABC"}


def allocation(values):
    assert set(values) == subsets
    gains = {x: [] for x in features}
    for order in orders:
        old = ""
        for x in order:
            new = "".join(sorted(old + x))
            gains[x].append(values[old] - values[new])
            old = new
    result = {x: sum(gains[x]) / len(orders) for x in features}
    total = values[""] - values["ABC"]
    assert isclose(sum(result.values()), total, abs_tol=1e-12)
    # Independent check using the four possible preceding sets per feature.
    for x in features:
        y, z = features.replace(x, "")
        single = values[""] - values[x]
        last = values[y + z] - values[features]
        middle = sum(values[v] - values["".join(sorted(x + v))] for v in (y, z))
        assert isclose(result[x], (single + last) / 3 + middle / 6, abs_tol=1e-12)
    return dict(r30=values[""], r32=values["ABC"], gain=total, **result,
                order=">".join(sorted(features, key=result.get, reverse=True)))


def collect():
    scores = defaultdict(dict)
    for level, name in (("pooled", "summary"), ("six_frames", "blocks"), ("frame", "frames")):
        with (D / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                if not r["model"].startswith("r30"):
                    continue
                period = r.get("first", r.get("k", ""))
                key = (r["src"], r["mode"], level, r["subset"], period)
                model = r["model"][3:]
                assert model not in scores[key]
                scores[key][model] = float(r["rmse"])
    for src in ("tr", "rt"):
        folds = [scores[src, "spatial", "pooled", f"fold{i}", ""] for i in range(4)]
        scores[src, "spatial", "pooled", "equal_quadrants", ""] = {
            name: sqrt(sum(x[name] ** 2 for x in folds) / 4) for name in subsets}
    return [dict(src=src, mode=mode, level=level, subset=sub, frame_start=period, **allocation(v))
            for (src, mode, level, sub, period), v in scores.items()]


if __name__ == "__main__":
    rows = collect()
    path = D / "ranking.csv"
    if sys.argv[1:] == ["--check"]:
        with path.open() as f:
            saved = list(csv.DictReader(f))
        assert len(saved) == len(rows)
        for row, old in zip(rows, saved):
            for k, v in row.items():
                if isinstance(v, float):
                    assert isclose(v, float(old[k]), abs_tol=1e-12)
                else:
                    assert old[k] == v
        print("Verified all 6 orders and decomposition of RMSE gains in", len(rows), "comparisons.")
    elif not sys.argv[1:]:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    else:
        raise SystemExit("Usage: python rank32.py [--check]")
