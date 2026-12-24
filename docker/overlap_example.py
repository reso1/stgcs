"""Plan one instance with PBS+ST-GCS and test all pairs of the returned plans.

The test is the authors' own function mrmp.pbs.collision_checking, applied to
every pair of robots, whether or not the search gave the pair a priority. The
last line is the independent check of docker/check_solutions.py.

The planner follows the order of Python sets, so the plan changes from run to
run; set PYTHONHASHSEED (for example to 0) to get the same plan again.
"""
import argparse
import tempfile
from itertools import combinations

import numpy as np
import run_benchmark  # installs the free solver before mrmp is imported
from check_solutions import check


def main():
    """Command line; the default instance takes about one minute."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="simple2d", choices=run_benchmark.MAPS)
    parser.add_argument("--robots", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=750.0)
    args = parser.parse_args()

    from mrmp.pbs import collision_checking

    with tempfile.TemporaryDirectory() as logdir:
        row = run_benchmark.run(("PBS", args.map, args.robots, args.seed,
                                 args.timeout, logdir))
    print(f"{args.map} n={args.robots} seed={args.seed}: "
          f"{'plan returned' if row['costs'] else 'no plan'}, "
          f"SoC {sum(row['costs']):.3f}, {row['time']:.0f} s "
          f"{row['error'] or ''}")
    if not row["costs"]:
        return
    prob = row["problem"]
    plans = [[np.array(x) for x in t] for t in row["trajectories"]]
    pairs = [(i, j) for i, j in combinations(range(len(plans)), 2)
             if collision_checking(plans[i], plans[j], prob["radius"], 0.0,
                                   prob["tmax"])]
    print("pairs in collision (mrmp.pbs.collision_checking):", pairs or "none")
    print("smallest distance between two robots minus 2 r (own check): "
          f"{check(row)['robots']:.4f}, r = {prob['radius']}")


if __name__ == "__main__":
    main()
