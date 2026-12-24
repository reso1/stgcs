---
venue: IROS
year: 2025
repo: reso1__stgcs
url: https://github.com/reso1/stgcs
commit: 87e7be9 (branch iros; the default branch main, 81eab1a, is the code of another paper)
paper: Space-Time Graphs of Convex Sets for Multi-Robot Motion Planning
languages: Python (Drake)
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/ (free_solver.py, run_benchmark.py, check_solutions.py, compare.py, overlap_example.py, run_cases.py, run_demo.sh, requirements.txt)
base_image: python:3.12-slim-bookworm
gpu_required: "no"
data: bundled (360 instances of the paper and the authors' saved results)
demo: "PBS+ST-GCS on the paper's 108 instances with 1 to 3 robots (3 maps x 12 seeds) with Drake's free solver, independent check, comparison with the authors' saved costs"
run_command: docker build -t stgcs-iros . && docker run --rm stgcs-iros
result: partial
result_detail: "Fig. 4, PBS+ST-GCS, all 360 instances with Clarabel instead of MOSEK: the planner returns 120/120 empty, 120/120 complex, 116/120 simple (authors 120, 120, 117); mean sum of costs within 5 % of the authors' files in 29 of 30 cells, makespan within 10 % in 28 of 30, all 36 one-robot costs equal within 1 %; but our own check finds two robots overlapping in 41 of the 356 returned plans, so valid plans are 112, 105 and 98 of 120 and the success criterion fails"
fixes: "MosekSolver calls in mrmp/utils.py sent to Drake's free solvers at run time (no licence); optimizer_time added to the details of the free solvers; pydrake==0.2.1 left out (a Riot Games API wrapper that overwrites Drake's pydrake/__init__.py when it is installed after Drake); matplotlib.cm.get_cmap restored; class MRMP of the .ps pickles mapped to environment.problems"
image_size: 1.12 GB
build_minutes: 5
work_minutes: 270
date: "2026-12-24"
---

## Summary

ST-GCS plans robot paths as shortest paths in a graph of convex sets in space and time; PBS+ST-GCS uses it for several robots with Priority-Based Search. The branch `iros` contains the 360 random instances of Fig. 4 and, for every method, the cost of every robot that the authors obtained. We ran PBS+ST-GCS on **all 360 instances**, with Drake's free solver Clarabel because MOSEK needs a licence, and compared case by case.

- **The numbers of the paper are reproduced.** The planner returns a plan in 120/120 (*empty*), 120/120 (*complex*) and 116/120 (*simple*) instances; the authors have 120, 120 and 117. The mean sum of costs is within 5 % of theirs in 29 of 30 cells (map x number of robots); on *empty* the costs agree in all cells to three decimals.
- **Not all returned plans are free of collisions.** Our independent check finds overlapping robots in 41 of the 356 returned plans. In 24 of them two robots overlap while both are under way, in 17 only while one still waits at its start. One cause is a line of `mrmp/pbs.py` that looks at the plans of the parent node instead of the new ones (see Steps 6). Under our criterion, written before the first run, such plans do not count as solved, so the success rates are 93 %, 88 % and 82 % and the criterion **fails**. The result is therefore partial, not success.
- The sampling-based baselines (T-PRM, ST-RRT*) and RP+ST-GCS were not run.

## Repository

- https://github.com/reso1/stgcs, branch `iros`, commit `87e7be9` (24 March 2025), Python on Drake 1.36.0.
- The README says that `iros` belongs to this paper. The default branch (`main`, called *master* in the README, commit `81eab1a`) is a rewrite in C++ for a **later paper** (arXiv 2607.00444); it was not used. In the local clone, `iros` was added as a branch next to `main`; the replication files are based on `87e7be9`.
- `data/<map>.ps`: instances; `data/<map>-<method>.pkl`: costs of every robot and run time of every instance; `data/<map>.gs`: graph sizes (Fig. 5). The saved PBS results agree with the curves of Fig. 4 (read from the page image: *empty* n = 10 SoC about 11.5, *complex* n = 10 about 41).
- Issue 1 (closed) asks for the steps to reproduce; the answer points to `demos/`. No other issue and no pull request.
- License GPL-3.0.

## Steps

1. **Pass criterion**, written at 04:32 on 2026-12-24, before the image was built and before the first run, and not changed afterwards:

   > Target: Fig. 4 of the IROS paper, method PBS+ST-GCS, against the authors' saved results (`data/<map>-PBS+STGCS.pkl`, costs of every robot in every instance).
   > Sample: all 360 instances of the authors' `data/*.ps` (3 maps x n = 1..10 robots x 12 seeds), run in order of growing n; time limit 750 s per instance (5 x the paper's 150 s, for a slower CPU share and another solver). If the complete run does not end within about 6 h, it is stopped, the largest n are missing, the missing cells are named, and the criterion is applied to the complete cells; it then needs at least n = 1..7 on all maps.
   >
   > - C1 success rate: a solution counts only if the planner returns it AND it passes the independent check. empty and complex: at least 95 % each (authors 100 %); simple: at least 90 % (authors 97.5 %).
   > - C2 sum of costs: mean SoC per map and n, over instances solved by both, within 5 % of the authors' mean in at least 90 % of the cells.
   > - C3 makespan: the same, within 10 % in at least 90 % of the cells.
   > - C4 one robot (n = 1): path cost within 1 % of the authors' cost in at least 34 of 36 instances.
   > - Independent check (own code, no Drake): robot-robot distance >= 2r - 1e-4 for the whole horizon (robots wait at start before t0 and at goal after arrival); distance to the moving discs >= r + r_obs - 1e-4 from t0 on; path inside the union of the authors' collision-free convex sets within 1e-4; |dx|, |dy| <= vlimit dt + 1e-5 on every segment (the paper's limit is per axis); start, start time and goal within 1e-4; no jumps above 1e-4.
   > - Run times are reported and do not decide.
   > - PASS = C1, C2, C3 and C4.
   > - Extra, does not decide (added 2026-12-24 04:41 before running it): case studies of Fig. 7(a) (SoC 4.80, makespan 2.40) and Fig. 8(a) (SoC 26.4, makespan 4.94) with the authors' demo settings; expected within 2 %.
   > - Extra, does not decide: SP+ST-GCS for n = 5 on the three maps against the authors' files (lower success rate than PBS expected).

2. **Solver.** The authors use MOSEK. The shortest-path programs do not name a solver, so Drake chooses one and skips MOSEK without a licence: the Drake log says "Solved GCS shortest path using Clarabel". Without a licence two things stop the code (each tested alone on *simple* n = 2 seed 0): `mrmp/utils.py` calls `MosekSolver()` explicitly in seven places, for small linear programs (for example the bounds of a polyhedron), and `mrmp/graph.py` reads `optimizer_time` (four places), which only the MOSEK details have. With `Solve(prog)` of Drake in the first file and `getattr(..., "optimizer_time", nan)` in the second, the unmodified rest runs and gives the same costs as our stand-in. `docker/free_solver.py` replaces that name at run time by a class that asks Drake for the best free solver. It also adds `optimizer_time` to the details of the free solvers, which `mrmp/graph.py:660` reads. The programs are unchanged. The optimal cost of a convex program does not depend on the solver, but the fractional flows of the relaxation can differ, and these steer the random rounding; therefore paths, costs of harder cases and run times can differ. (The MOSEK options in `mrmp/graph.py:436-441` are set on an object that is never passed to Drake.)
3. **Python packages.** `requirements.txt` also lists `pydrake==0.2.1`. On PyPI this is an unrelated wrapper of the Riot Games API with the same package folder as Drake. Tested in clean environments (Python 3.12): `pip install -r requirements.txt` works today, because pip installs `drake` last and its files win; `pydrake` first and then `drake` works too. When `pydrake==0.2.1` is installed after Drake (for example, Drake was there before), it replaces `pydrake/__init__.py` (6236 bytes become 30) and `import pydrake.all` fails with `ImportError: cannot import name 'getDrakePath' from 'pydrake'`. The line is not needed and is left out here. (An earlier version of this log said only that the import fails, without the condition on the order.)
4. The `.ps` files were pickled from a script, so they name the class as `__main__.MRMP`; the first demo start failed with `Can't get attribute 'MRMP'`. The reader maps it to `environment.problems`.
5. **First demo**, 18 instances (n = 1, 3, 5; two seeds): printed `RESULT: FAIL`, because with two seeds per cell the *simple* n = 5 cell was 5.6 % (SoC) and 14.2 % (makespan) **below** the authors' cost, and the limits are two-sided. The criterion was kept. The default demo now runs the complete cells of n = 1, 2, 3 (12 seeds each, as the criterion defines a cell).
6. **All 360 instances** (3 h, two processes, `pbs.jsonl`). The planner reported success for 356; four *simple* instances ended at the 750 s limit (n = 8 seed 8, n = 9 seeds 2 and 8, n = 10 seed 2). Our check then found the overlaps. We looked for a convention under which they are right:
   - The paper (Sec. IV-A) reserves the start position of a robot before its start time and the goal after its arrival, and the code does the same. It says that ECD "ensures the robot can safely stay" at its start before the start time and at its goal after the arrival. If robots instead appeared at their start time, 17 of the 41 plans would be valid; 24 would not. No overlap depends on the waiting at the goal: in 23 plans it happens while both robots travel, in 17 while one waits at its start, in one plan both.
   - The overlaps are far above the tolerances: up to 0.0988 with a robot radius of 0.05 (two robots almost on the same spot); on *empty* it is one case (seed 3, all n >= 3) of 0.0004 with a radius of 0.01.
   - Cause A: `mrmp/pbs.py:40` decides whether a lower-priority robot must be planned again with `collision_checking(parent.sols[i].trajectory, parent.sols[j].trajectory, ...)`, the plans of the **parent** node. A conflict with the **new** plan of robot i is not seen, and `find_first_conflict` skips pairs that already have a priority. Example *simple* n = 4 seed 4: robot 1 is planned again after "3 < 1", robot 0 (after 1) is not. Algorithm 3 (line 17) of the paper checks the plans of the node that is being updated.
   - Cause B: a higher-priority robot may cross the start position of a lower-priority robot that still waits. Planning the lower one again cannot repair this, and the pair is not checked any more.
   - The history of the branch gives no other reading: both commits of `mrmp/pbs.py` have the same comparison. The code on `main` (only read, not run) no longer has it: `baselines/priority_search.py:262` and `stgcs_cplusplus/src/multi_robot.cc:226` test the plans of the node itself, and a node with a remaining conflict between two robots that already have a priority is rejected (lines 204 and 278), which covers cause B.
   - In 11 of the 41 plans every robot has the same cost as in the authors' file (within 0.001). The authors saved only costs, so whether their plans overlap too is not known.
7. **Test of the causes** (not part of the result; `pbs.py` changed only in a mounted copy). Fix A: `self.sols` instead of `parent.sols` in line 40. Fix B: a new plan that still collides with a higher-priority robot is rejected, so that the search takes the other branch (three more lines after `self.sols[j] = sol`).
   - Fix A alone, on the 14 overlapping plans with up to 7 robots: the 5 plans with an overlap while both robots are under way become valid, the 9 with a waiting robot do not.
   - Fixes A and B, on all 41 overlapping instances (limit 750 s): 38 give a valid plan, 3 end at the time limit without a plan (*simple* n = 9 seeds 3 and 10, n = 10 seed 8; for the last two the authors have no plan either). No returned plan overlaps, neither in our check nor with the authors' `collision_checking`. The sum of costs of the 38 changes by +1.7 % on average (median 0.0 %, from -8.3 % to +11.6 %); this contains the variation from run to run, see the next point.
   - The plan, and with it the overlap, changes from run to run (see Limitations): *simple* n = 4 seed 4, run twice more with the published `pbs.py`, overlapped once and once not. Therefore the 14 instances with up to 7 robots were run with `PYTHONHASHSEED=0` for both versions: with the published `pbs.py` 12 of 14 plans overlap, with fixes A and B none; the costs of these 12 change by 0 to +8.1 % (mean +2.6 %), the other two costs stay equal.
   - Fixes A and B, on 25 instances that were valid before (n = 3 to 7; the lowest valid seed on *empty*, the two lowest on *simple* and *complex*; rule fixed before the run), against the published `pbs.py` with the same `PYTHONHASHSEED=0`: all 25 returned plans are identical.
   - The full benchmark was not run with the fixes; the other valid instances were not repeated.
8. **Case studies** (Fig. 7(a) and 8(a)) with the settings of `demos/`, and **SP+ST-GCS** for n = 5; see Result.

## Result

All 360 instances, `docker/compare.py` ("solved" of ours: returned and valid; costs: means over instances solved by both):

```
PBS+ST-GCS, ours / authors (costs: instances solved by both)
map        n  solved     SoC              makespan         mean time [s]
empty2d    1  12/12 of 12   1.079/  1.079   1.079/  1.079     0.0/   0.0
empty2d    2  12/12 of 12   2.300/  2.300   1.352/  1.352     0.0/   0.0
empty2d    3  11/12 of 12   3.789/  3.789   1.612/  1.612     0.0/   0.0
empty2d    4  11/12 of 12   4.942/  4.942   1.677/  1.677     0.0/   0.0
empty2d    5  11/12 of 12   6.284/  6.284   1.713/  1.713     1.1/   0.1
empty2d    6  11/12 of 12   7.273/  7.273   1.713/  1.713     2.2/   0.1
empty2d    7  11/12 of 12   8.209/  8.209   1.715/  1.715     2.4/   0.1
empty2d    8  11/12 of 12   9.503/  9.503   1.777/  1.777     1.8/   0.1
empty2d    9  11/12 of 12  10.435/ 10.435   1.783/  1.783     1.6/   0.2
empty2d   10  11/12 of 12  11.588/ 11.588   1.838/  1.838     1.9/   0.2
complex2d  1  12/12 of 12   4.582/  4.582   4.582/  4.582     0.0/   0.2
complex2d  2  12/12 of 12   9.533/  9.541   5.873/  5.881     0.5/   0.3
complex2d  3  12/12 of 12  12.670/ 12.680   6.007/  6.017     6.0/   1.0
complex2d  4  12/12 of 12  16.817/ 16.828   6.313/  6.307    13.1/   1.8
complex2d  5  12/12 of 12  20.928/ 21.256   6.546/  6.652    30.4/   2.7
complex2d  6  10/12 of 12  24.337/ 24.494   6.678/  6.851    36.1/   3.9
complex2d  7  10/12 of 12  28.213/ 28.302   6.892/  7.132    41.0/   5.5
complex2d  8  10/12 of 12  32.319/ 31.257   7.371/  7.132   107.7/   7.9
complex2d  9   7/12 of 12  34.328/ 34.842   7.287/  7.410   108.1/  12.0
complex2d 10   8/12 of 12  42.120/ 40.417   8.483/  7.823   130.8/  20.3
simple2d   1  12/12 of 12   2.222/  2.222   2.222/  2.222     1.7/   0.4
simple2d   2  12/12 of 12   4.612/  4.700   2.982/  2.982     3.7/   0.9
simple2d   3  12/12 of 12   6.882/  7.053   3.122/  3.170     8.0/   1.8
simple2d   4  11/12 of 12  10.524/ 10.582   3.739/  3.783    38.4/   4.4
simple2d   5  11/12 of 12  13.869/ 13.761   4.159/  4.080    57.3/   8.2
simple2d   6  11/12 of 12  16.159/ 17.136   3.978/  4.678   139.0/  19.0
simple2d   7  10/12 of 12  18.560/ 19.186   4.102/  4.377   141.6/  16.8
simple2d   8   7/12 of 12  21.018/ 20.970   4.067/  3.983   199.5/  19.8
simple2d   9   6/11 of 12  23.882/ 24.875   4.212/  4.421   316.3/  43.6
simple2d  10   6/10 of 12  26.814/ 26.041   5.127/  4.381   404.0/  54.1
single instances: SoC difference median -0.00%, within 1 %: 248 of 314, within 5 %: 281
C1 empty2d: FAIL (112 of 120 solved and valid (authors 120), needed 95%)
C1 complex2d: FAIL (105 of 120 solved and valid (authors 120), needed 95%)
C1 simple2d: FAIL (98 of 120 solved and valid (authors 117), needed 90%)
C2 sum of costs: pass (29 of 30 cells within 5%, largest difference 5.7%)
C3 makespan: pass (28 of 30 cells within 10%, largest difference 17.0%)
C4 one robot: pass (36 of 36 within 1 %)
[demo] RESULT: FAIL
```

What the planner itself reports, which is the paper's definition of success:

| Map | returned, ours | returned, authors (Fig. 4) | valid, ours (own check) | needed |
| --- | --- | --- | --- | --- |
| empty | 120 of 120 | 120 of 120 | 112 (93.3 %) | 95 % |
| complex | 120 of 120 | 120 of 120 | 105 (87.5 %) | 95 % |
| simple | 116 of 120 | 117 of 120 | 98 (81.7 %) | 90 % |

Over all plans returned by both (valid or not) the picture of the costs is the same: 29 of 30 cells within 5 % (sum of costs) and 29 of 30 within 10 % (makespan); the largest differences are *simple* n = 6, where ours are lower (-5.1 % and -12.6 %).

All returned plans keep the other limits: distance to moving discs, free space, speed per axis, start and goal (largest violations: 5.3e-5 in the distance to static obstacles, 5e-10 in speed, 4e-11 at the ends).

Default demo (108 instances, 1 min 43 s):

```
PBS+ST-GCS, ours / authors (costs: instances solved by both)
map        n  solved     SoC              makespan         mean time [s]
empty2d    1  12/12 of 12   1.079/  1.079   1.079/  1.079     0.0/   0.0
empty2d    2  12/12 of 12   2.300/  2.300   1.352/  1.352     0.0/   0.0
empty2d    3  11/12 of 12   3.789/  3.789   1.612/  1.612     0.0/   0.0
complex2d  1  12/12 of 12   4.582/  4.582   4.582/  4.582     0.0/   0.2
complex2d  2  12/12 of 12   9.533/  9.541   5.873/  5.881     0.5/   0.3
complex2d  3  12/12 of 12  12.703/ 12.680   6.041/  6.017     4.8/   1.0
simple2d   1  12/12 of 12   2.223/  2.222   2.223/  2.222     1.0/   0.4
simple2d   2  12/12 of 12   4.612/  4.700   2.982/  2.982     2.8/   0.9
simple2d   3  12/12 of 12   6.882/  7.053   3.122/  3.170     6.5/   1.8
single instances: SoC difference median -0.00%, within 1 %: 99 of 107, within 5 %: 104
C1 empty2d: pass (35 of 36 solved and valid (authors 36), needed 95%)
C1 complex2d: pass (36 of 36 solved and valid (authors 36), needed 95%)
C1 simple2d: pass (36 of 36 solved and valid (authors 36), needed 90%)
C2 sum of costs: pass (9 of 9 cells within 5%, largest difference 2.4%)
C3 makespan: pass (9 of 9 cells within 10%, largest difference 1.5%)
C4 one robot: pass (36 of 36 within 1 %)
[demo] RESULT: PASS
```

Case studies (they do not decide):

```
Fig. 7(a): SoC 4.686 (paper 4.8), largest cost 2.400, last arrival 2.400 (paper makespan 2.4), 51.1 s, valid: True
Fig. 8(a): SoC 25.830 (paper 26.4), largest cost 3.540, last arrival 4.474 (paper makespan 4.94), 715.4 s, valid: False
```

Both costs are lower than the paper's (2.4 % and 2.2 %, a little outside the 2 % that we expected). Our plan for Fig. 8(a) is one of those with an overlap (0.054), so its lower cost is not a better result.

SP+ST-GCS (fixed priority order) for n = 5, 36 instances: 14 solved, all valid; the authors solved 13. PBS+ST-GCS returned a plan for all 36 of the same instances (34 valid), so PBS solves many more than the fixed order, as in the paper. On *simple* we solved none and the authors two:

```
SP+ST-GCS, ours / authors (costs: instances solved by both)
map        n  solved     SoC              makespan         mean time [s]
empty2d    5   6/ 5 of 12   5.836/  5.631   1.652/  1.561    72.3/   9.3
complex2d  5   8/ 6 of 12  17.226/ 18.555   5.527/  6.209   113.4/  11.8
simple2d   5   0/ 2 of 12 -   193.9/  16.1
single instances: SoC difference median -0.00%, within 1 %: 5 of 9, within 5 %: 5
```

The PASS/FAIL lines of `compare.py` for this extra run have no meaning for the criterion and are left out here.

Run times are only indicative: shared host with load 8 to 12, one thread per instance, Clarabel instead of MOSEK, and an Apple M4 in the paper. On *simple* and *complex* with 5 or more robots ours were about 6 to 14 times longer.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/reso1__stgcs.git
cd reso1__stgcs
docker build -t stgcs-iros .
docker run --rm stgcs-iros                       # 108 instances, about 2 minutes
mkdir -p out && chmod 777 out                             # all 360 instances, about 3 hours
docker run --rm -v "$PWD/out:/out" stgcs-iros \
  python docker/run_benchmark.py --robots 1-10 --seeds 0-11 --jobs 2 --timeout 750 --out /out/pbs.jsonl
docker run --rm -v "$PWD/out:/out" stgcs-iros python docker/check_solutions.py /out/pbs.jsonl
docker run --rm -v "$PWD/out:/out" stgcs-iros python docker/compare.py /out/pbs.jsonl
docker run --rm stgcs-iros python docker/run_cases.py   # Fig. 7(a), 8(a), about 13 minutes
```

`docker/overlap_example.py` was added after the replication and is only in the folder that contains this copy of the log. In an image built from here,
it plans *simple* n = 4 seed 4 and tests all pairs with the authors' `collision_checking` (about one minute):

```bash
docker run --rm -e PYTHONHASHSEED=0 stgcs-iros python docker/overlap_example.py
```

## Limitations / notes

- **Not run:** SP+T-PRM and SP+ST-RRT* (up to 150 s per instance by design), RP+ST-GCS, SP+ST-GCS for other n, graph sizes (Fig. 5), constrained sampling (Fig. 6), Fig. 7(b) and 8(b), the other demos.
- Deviations: Clarabel and other free solvers of Drake instead of MOSEK; time limit 750 s instead of 150 s (the code tests it only between search nodes); two CPUs; two instances at a time with one Drake thread each. Within the paper's 150 s this computer returned 120 (*empty*), 106 (*complex*) and 87 (*simple*) plans of 120.
- Two runs of the same instance can give slightly different costs (*complex* n = 3: mean 12.670 in the full run, 12.703 in the demo). The order of the Python sets of vertex names in `mrmp/ecd.py` changes with every process: with `PYTHONHASHSEED=0` two runs gave the same mean (12.672), with `PYTHONHASHSEED=1` it was 12.616. The runs reported here used the default (random) order, like the authors' code.
- The 41 overlapping plans are those of one complete run; another run can give a somewhat different set (12 of the 14 cases that were repeated with a fixed hash seed overlap again).
- The option "started" in `docker/check_solutions.py` (margin from the moment when both robots have started) was added after the overlaps were seen, for information; it does not decide.
- Large outputs (plans, console output, planner logs) are kept outside the repository.

## Reviewer note (2026-12-24)

All 356 returned plans were checked again in two ways: with a separate script (positions of all robots at 8001 times) and with the authors' own function
`collision_checking` of `mrmp/pbs.py`, applied to every pair of the returned plans. Both flag the same 41 plans (8 *empty*, 15 *complex*, 18 *simple*); in 24 of them
the robots overlap after both have started; the largest overlap is 0.0987. For the 14 plans run again, both flag 9 with fix A and none with fixes A and B.
Line 17 of Algorithm 3 in the paper tests the plans of the node that is updated (N), while `pbs.py:40` reads the plans of its parent.
The costs and the numbers of returned plans agree with the authors' files. The result stays **partial**, because the criterion written before the first run
counts valid plans only.
