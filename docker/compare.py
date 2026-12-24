"""Compare a result file with the results that the authors saved in data/.

Prints one line per map and number of robots, then the criterion:
C1 success rate, C2 sum of costs, C3 makespan, C4 cost of a single robot.
Exit code 0 on PASS, 1 on FAIL.
"""
import argparse
import json
import pickle  # nosec B403 - reads files of this repository only
import sys
from pathlib import Path

import numpy as np

from check_solutions import check

ROOT = Path(__file__).resolve().parents[1]
FILES = {"PBS": "PBS+STGCS", "SP": "SP+STGCS", "RP": "PP+STGCS"}
SUCCESS = {"empty2d": 0.95, "complex2d": 0.95, "simple2d": 0.90}


def saved(name, method):
    """Costs and run times saved by the authors."""
    with open(ROOT / "data" / f"{name}-{FILES[method]}.pkl", "rb") as stream:
        return pickle.load(stream)  # nosec B301


def main():
    """Table and criterion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = [json.loads(x) for x in
            args.results.read_text(encoding="utf-8").splitlines()]
    method = rows[0]["method"]
    cells, single, rate, instance = [], [], {}, []
    print(f"{method}+ST-GCS, ours / authors (costs: instances solved by both)")
    print("map        n  solved     SoC              makespan         "
          "mean time [s]")
    for name in SUCCESS:
        mine = [r for r in rows if r["map"] == name]
        if not mine:
            continue
        theirs = saved(name, method)
        good = {(r["n"], r["seed"]): r for r in mine
                if r["costs"] and check(r)["ok"]}
        rate[name] = (len(good), len(mine),
                      sum(bool(theirs[r["n"]][r["seed"]][0]) for r in mine))
        for n in sorted({r["n"] for r in mine}):
            cell = [r for r in mine if r["n"] == n]
            reference = [theirs[n][r["seed"]] for r in cell]
            both = [(r["costs"], t[0]) for r, t in zip(cell, reference)
                    if (n, r["seed"]) in good and t[0]]
            text = "-"
            if both:
                soc = np.array([[sum(a), sum(b)] for a, b in both])
                top = np.array([[max(a), max(b)] for a, b in both])
                instance.extend(soc[:, 0] / soc[:, 1] - 1)
                cells.append((soc[:, 0].mean() / soc[:, 1].mean() - 1,
                              top[:, 0].mean() / top[:, 1].mean() - 1))
                if n == 1:
                    single.extend(soc[:, 0] / soc[:, 1] - 1)
                text = (f"{soc[:, 0].mean():7.3f}/{soc[:, 1].mean():7.3f} "
                        f"{top[:, 0].mean():7.3f}/{top[:, 1].mean():7.3f}")
            print(f"{name:9s} {n:2d}  "
                  f"{sum((n, r['seed']) in good for r in cell):2d}/"
                  f"{sum(bool(t[0]) for t in reference):2d} of {len(cell):2d} "
                  f"{text}  {np.mean([r['time'] for r in cell]):6.1f}/"
                  f"{np.mean([t[1] for t in reference]):6.1f}")
    cells, single = np.abs(np.array(cells)), np.abs(np.array(single))
    instance = np.array(instance)
    print(f"single instances: SoC difference median {np.median(instance):+.2%}, "
          f"within 1 %: {np.sum(np.abs(instance) <= .01)} of {len(instance)}, "
          f"within 5 %: {np.sum(np.abs(instance) <= .05)}")
    results = {}
    for name, (ours, total, theirs) in rate.items():
        results[f"C1 {name}"] = (
            ours / total >= SUCCESS[name],
            f"{ours} of {total} solved and valid (authors {theirs}), "
            f"needed {SUCCESS[name]:.0%}")
    for k, (label, limit) in enumerate((("C2 sum of costs", .05),
                                        ("C3 makespan", .10))):
        inside = int(np.sum(cells[:, k] <= limit))
        results[label] = (inside >= .9 * len(cells),
                          f"{inside} of {len(cells)} cells within {limit:.0%}, "
                          f"largest difference {cells[:, k].max():.1%}")
    if len(single):
        inside = int(np.sum(single <= .01))
        results["C4 one robot"] = (
            inside >= 34 / 36 * len(single) - 1e-9,
            f"{inside} of {len(single)} within 1 %")
    for label, (good, text) in results.items():
        print(f"{label}: {'pass' if good else 'FAIL'} ({text})")
    passed = all(good for good, _ in results.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
