"""The two case studies of the paper with PBS+ST-GCS: Fig. 7(a) and Fig. 8(a).

Same instances and settings as demos/empty_n2.py (with the PBS line that is
commented out there) and demos/simple2d_n8.py, without the animation windows.
"""
import contextlib
import json
import logging
import os
import tempfile
import time
from pathlib import Path

import free_solver
import numpy as np
from check_solutions import check

free_solver.install()

# (map, vlimit, starts, goals, start times, SoC and makespan of the paper)
CASES = {
    "Fig. 7(a)": ("EMPTY2D_4DynamicSPHERE", 0.5,
                  [[0, 0], [1, 1]], [[1, 1], [0, 0]], [0, 0], 4.80, 2.40),
    "Fig. 8(a)": ("SIMPLE2D", 1.0,
                  [[1.2, 0.5], [0.5, 1.2], [2.7, 3.5], [3.5, 2.7],
                   [0.5, 2.6], [1.3, 3.5], [3.5, 1.5], [2.6, 0.5]],
                  [[2.7, 3.5], [3.5, 2.7], [1.2, 0.5], [0.5, 1.2],
                   [3.5, 1.5], [2.6, 0.5], [0.5, 2.6], [1.3, 3.5]],
                  [0, 1, 0, 1, 0, 1, 0, 1], 26.4, 4.94),
}


def main():
    """Solve, check and print both cases."""
    from environment import examples
    from mrmp.pbs import PBS

    logging.getLogger("drake").setLevel(logging.WARNING)
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp())
    for label, (name, vlimit, starts, goals, t0s, soc, top) in CASES.items():
        env = getattr(examples, name)
        points = [[np.array(p, dtype=float) for p in x] for x in (starts, goals)]
        begin = time.perf_counter()
        with open(out / f"{name}.log", "w", encoding="utf-8") as log, \
                contextlib.redirect_stdout(log):
            plans, _ = PBS(env, 50, vlimit, *points, [float(t) for t in t0s],
                           750, scaler_multiplier=3.0)
        used = time.perf_counter() - begin
        if not plans:
            print(f"{label}: no solution in {used:.0f} s")
            continue
        discs = [{"radius": o.radius,
                  "t": [o.segments[0].itvl.start]
                  + [s.itvl.end for s in o.segments],
                  "way": [o.x0.tolist()] + [s.xt.tolist() for s in o.segments]}
                 for o in env.O_Dynamic]
        row = {"costs": [float(p.cost) for p in plans],
               "trajectories": [[x.tolist() for x in p.trajectory]
                                for p in plans],
               "problem": {
                   "vlimit": vlimit, "tmax": 50, "radius": env.robot_radius,
                   "starts": starts, "goals": goals, "t0s": t0s,
                   "free_sets": [c.tolist() for c in env.C_Space],
                   "static": [o.vertices.tolist() for o in env.O_Static],
                   "dynamic": discs}}
        (out / f"{name}.json").write_text(json.dumps(row), encoding="utf-8")
        result = check(row)
        print(f"{label}: SoC {sum(row['costs']):.3f} (paper {soc}), "
              f"largest cost {max(row['costs']):.3f}, "
              f"last arrival {max(p.itvl.end for p in plans):.3f} "
              f"(paper makespan {top}), {used:.1f} s, "
              f"valid: {result['ok']} "
              + str({k: float(f'{v:.2g}') for k, v in result.items()}))


if __name__ == "__main__":
    main()
