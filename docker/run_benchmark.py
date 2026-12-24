"""Run the authors' planners on the authors' instances (data/*.ps).

One JSON line per instance: costs, run time, trajectories and the geometry that
docker/check_solutions.py needs. Instances that are already in the output file
are skipped, so that an interrupted run can go on.
"""
import argparse
import contextlib
import json
import logging
import multiprocessing
import os
import pickle  # nosec B403 - reads files of this repository only
import time
from pathlib import Path

import free_solver

free_solver.install()

ROOT = Path(__file__).resolve().parents[1]
MAPS = ("empty2d", "simple2d", "complex2d")
SETS = {}


def numbers(text):
    """'1-3,7' -> [1, 2, 3, 7]"""
    ret = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        ret.extend(range(int(first), int(last or first) + 1))
    return ret


class ProblemReader(pickle.Unpickler):  # nosec B301
    """The .ps files name the class MRMP as a member of __main__."""

    def find_class(self, module, name):
        """Take MRMP from the module that defines it."""
        if name == "MRMP":
            module = "environment.problems"
        return super().find_class(module, name)


def load(name):
    """Read a problem file of the authors (part of the repository)."""
    if name not in SETS:
        with open(ROOT / "data" / f"{name}.ps", "rb") as stream:
            SETS[name] = ProblemReader(stream).load()
    return SETS[name]


def geometry(problem):
    """Plain numbers of one instance, for the independent check."""
    env = problem.env
    return {
        "vlimit": problem.vlimit, "tmax": problem.tmax,
        "radius": env.robot_radius,
        "starts": [p.tolist() for p in problem.starts],
        "goals": [p.tolist() for p in problem.goals],
        "t0s": [float(t) for t in problem.T0s],
        "free_sets": [c.tolist() for c in env.C_Space],
        "static": [o.vertices.tolist() for o in env.O_Static],
        "dynamic": [{"x0": o.x0.tolist(), "xt": o.xt.tolist(),
                     "radius": o.radius, "t": [o.itvl.start, o.itvl.end]}
                    for o in env.O_Dynamic],
    }


def plan(method, p, seed, timeout):
    """Call the planner with the arguments of exp.py."""
    from baselines.rp_stgcs import (randomized_prioritized_planning,
                                    sequential_planning)
    from mrmp.pbs import PBS

    args = (p.env, p.tmax, p.vlimit, p.starts, p.goals, p.T0s)
    if method == "PBS":
        return PBS(*args, timeout_secs=timeout, scaler_multiplier=1)
    if method == "SP":
        return sequential_planning(*args, timeout)
    return randomized_prioritized_planning(
        *args, seed=seed, max_ordering_trials=1000, timeout_secs=timeout)


def run(job):
    """Solve one instance; the planner's messages go to a log file."""
    method, name, n, seed, timeout, logdir = job
    problem = load(name)[n][seed]
    row = {"method": method, "map": name, "n": n, "seed": seed,
           "timeout": timeout, "problem": geometry(problem)}
    log = Path(logdir) / f"{method}-{name}-n{n}-s{seed}.log"
    begin = time.perf_counter()
    solution, edges, error = [], -1, None
    with open(log, "w", encoding="utf-8") as stream, \
            contextlib.redirect_stdout(stream):
        drake_log = logging.getLogger("drake")
        drake_log.handlers = [logging.StreamHandler(stream)]
        drake_log.propagate = False
        try:
            solution, edges = plan(method, problem, seed, timeout)
        except Exception as exc:  # recorded as a failure of the instance
            error = f"{type(exc).__name__}: {exc}"
            print(error)
    row.update(
        time=time.perf_counter() - begin, edges=float(edges), error=error,
        costs=[float(s.cost) for s in solution],
        trajectories=[[x.tolist() for x in s.trajectory] for s in solution])
    return row


def main():
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="PBS", choices=("PBS", "SP", "RP"))
    parser.add_argument("--maps", default=",".join(MAPS))
    parser.add_argument("--robots", type=numbers, default=numbers("1-10"))
    parser.add_argument("--seeds", type=numbers, default=numbers("0-11"))
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["method"], row["map"], row["n"], row["seed"]))
    logdir = args.out.with_suffix(".logs")
    logdir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.method, name, n, seed, args.timeout, str(logdir))
            for n in args.robots for name in args.maps.split(",")
            for seed in args.seeds
            if (args.method, name, n, seed) not in done]
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.jobs, maxtasksperchild=20) as pool, \
            open(args.out, "a", encoding="utf-8") as stream:
        for row in pool.imap_unordered(run, jobs):
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(f"{row['method']} {row['map']:9s} n={row['n']:2d} "
                  f"seed={row['seed']:2d} "
                  f"{'solved' if row['costs'] else 'FAILED'} "
                  f"SoC={sum(row['costs']):.4f} t={row['time']:.1f}s "
                  f"{row['error'] or ''}")


if __name__ == "__main__":
    main()
