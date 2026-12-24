"""Independent check of ST-GCS solutions (NumPy only, no code of the planner).

A robot waits at its start before its start time and at its goal after its
arrival. Checked for the whole horizon: distance between robots, distance to
the moving discs (from the start time on), path inside the union of the free
convex sets, speed limit per axis, start, goal and continuity. "robots" is the
smallest margin between robots for the whole horizon and decides; "started" is
the same from the moment when both robots of a pair have started, for
information.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

TOL = 1e-4        # lengths and times
SPEED_TOL = 1e-5  # |dx| <= v dt + SPEED_TOL


def polyline(segments, start, t0, tmax):
    """Times and points of a trajectory, extended to [0, tmax]."""
    dim = len(segments[0]) // 2
    points = [segments[0][:dim]] + [s[dim:] for s in segments]
    jumps = [np.abs(a[dim:] - b[:dim]).max()
             for a, b in zip(segments[:-1], segments[1:])]
    points = np.array(points)
    times, xy = points[:, -1].copy(), points[:, :-1]
    # The planner may have added the waiting parts to the list itself.
    if times[0] > 0:
        times = np.concatenate([[0.0], times])
        xy = np.vstack([xy[0], xy])
    if times[-1] < tmax:
        times = np.concatenate([times, [tmax]])
        xy = np.vstack([xy, xy[-1]])
    at_t0 = position(times, xy, np.array([t0]))[0]
    return times, xy, max(jumps, default=0.0), np.abs(at_t0 - start).max()


def position(times, xy, query):
    """Linear interpolation of every coordinate."""
    return np.stack([np.interp(query, times, xy[:, k])
                     for k in range(xy.shape[1])], axis=1)


def moving_distance(first, second, begin, end):
    """Smallest distance of two piecewise linear motions in [begin, end]."""
    knots = np.unique(np.concatenate([first[0], second[0], [begin, end]]))
    knots = knots[(knots >= begin) & (knots <= end)]
    gap = position(*first, knots) - position(*second, knots)
    a, b = gap[:-1], np.diff(gap, axis=0)
    norm = (b * b).sum(1)
    s = np.where(norm > 0, -(a * b).sum(1) / np.where(norm > 0, norm, 1), 0)
    closest = a + np.clip(s, 0, 1)[:, None] * b
    return float(np.sqrt((closest * closest).sum(1)).min())


def ordered(polygon):
    """Vertices of a convex polygon, counter-clockwise."""
    v = np.array(polygon, dtype=float)
    centre = v.mean(0)
    return v[np.argsort(np.arctan2(*(v - centre).T[::-1]))]


def inside_union(p, q, polygons, tol):
    """Is the segment p-q covered by convex polygons grown by tol?"""
    spans = []
    for v in polygons:
        edge = np.roll(v, -1, axis=0) - v
        normal = np.stack([edge[:, 1], -edge[:, 0]], 1)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        value = ((p - v) * normal).sum(1) - tol
        slope = normal @ (q - p)
        low, high = 0.0, 1.0
        for c, d in zip(value, slope):
            if abs(d) < 1e-14:
                if c > 0:
                    low, high = 1.0, 0.0
            elif d > 0:
                high = min(high, -c / d)
            else:
                low = max(low, -c / d)
        if low <= high:
            spans.append((low, high))
    reach = 0.0
    for low, high in sorted(spans):
        if low > reach + 1e-9:
            return False
        reach = max(reach, high)
    return reach >= 1 - 1e-9


def segment_gap(p, q, polygon):
    """Distance of the segment p-q to a convex polygon outside of it."""
    def point_segment(x, a, b):
        d = b - a
        n = d @ d
        s = np.clip((x - a) @ d / n, 0, 1) if n > 0 else 0.0
        return np.linalg.norm(x - a - s * d)

    if any(inside_union(x, x, [polygon], 0.0) for x in (p, q)):
        return 0.0
    ret = np.inf
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        def side(x, y, z):
            return (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
        if side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0:
            return 0.0
        ret = min(ret, point_segment(p, a, b), point_segment(q, a, b),
                  point_segment(a, p, q), point_segment(b, p, q))
    return float(ret)


def check(row):
    """Margins of one solution; 'ok' says whether all limits are kept."""
    prob = row["problem"]
    r, v, tmax = prob["radius"], prob["vlimit"], prob["tmax"]
    free = [ordered(c) for c in prob["free_sets"]]
    static = [ordered(c) for c in prob["static"]]
    paths, worst = [], {"robots": np.inf, "discs": np.inf, "static": np.inf,
                        "speed": -np.inf, "ends": 0.0, "jump": 0.0,
                        "started": np.inf, "outside": 0}
    for i, trajectory in enumerate(row["trajectories"]):
        segs = [np.array(s) for s in trajectory]
        goal, t0 = np.array(prob["goals"][i]), prob["t0s"][i]
        times, xy, jump, start_gap = polyline(
            segs, np.array(prob["starts"][i]), t0, tmax)
        step, dt = np.abs(np.diff(xy, axis=0)).max(1), np.diff(times)
        arrival = t0 + row["costs"][i]
        at_arrival = position(times, xy, np.array([arrival]))[0]
        worst["ends"] = max(worst["ends"], start_gap,
                            np.abs(at_arrival - goal).max(),
                            np.abs(xy[-1] - goal).max())
        worst["jump"] = max(worst["jump"], jump, float(-dt.min()))
        worst["speed"] = max(worst["speed"], float((step - v * dt).max()))
        for p, q in zip(xy[:-1], xy[1:]):
            worst["outside"] += not inside_union(p, q, free, TOL)
            for polygon in static:
                worst["static"] = min(worst["static"],
                                      segment_gap(p, q, polygon) - r)
        paths.append((times, xy))
        for disc in prob["dynamic"]:
            way = disc.get("way") or [disc["x0"], disc["xt"]]
            motion = (np.array(disc["t"]), np.array(way))
            worst["discs"] = min(
                worst["discs"], moving_distance(paths[-1], motion, t0, tmax)
                - r - disc["radius"])
    for i, j in combinations(range(len(paths)), 2):
        both = max(prob["t0s"][i], prob["t0s"][j])
        for key, begin in (("robots", 0.0), ("started", both)):
            worst[key] = min(worst[key], moving_distance(
                paths[i], paths[j], begin, tmax) - 2 * r)
    worst["ok"] = bool(
        worst["robots"] >= -TOL and worst["discs"] >= -TOL
        and worst["speed"] <= SPEED_TOL and worst["ends"] <= TOL
        and worst["jump"] <= TOL and worst["outside"] == 0)
    return worst


def main():
    """Print the worst margins of every map in a result file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = [json.loads(x) for x in
            args.results.read_text(encoding="utf-8").splitlines()]
    for name in sorted({r["map"] for r in rows}):
        checked = [(r, check(r)) for r in rows if r["map"] == name and r["costs"]]
        if not checked:
            continue
        print(f"{name}: {sum(c['ok'] for _, c in checked)} of {len(checked)} "
              "solutions pass; worst margins: "
              + ", ".join(f"{k} {min(c[k] for _, c in checked):.2e}"
                          for k in ("robots", "started", "discs", "static"))
              + "; largest: "
              + ", ".join(f"{k} {max(c[k] for _, c in checked):.2e}"
                          for k in ("speed", "ends", "jump", "outside")))
        for r, c in checked:
            if not c["ok"]:
                print("   not valid:", r["method"], f"n={r['n']}",
                      f"seed={r['seed']}",
                      {k: float(f"{x:.3g}") for k, x in c.items()})


if __name__ == "__main__":
    main()
