"""Run ST-GCS (IROS branch) without a MOSEK licence.

The repository calls ``pydrake.all.MosekSolver`` in one place only
(``mrmp/utils.py``, small linear programs). The shortest-path programs let Drake
choose the solver, and Drake skips MOSEK by itself when there is no licence.

``install()`` must be called before any module of the repository is imported.
It changes three names at run time and no file of the repository:

1. ``pydrake.all.MosekSolver`` becomes a small class with the same ``id()`` and
   ``Solve()`` that sends the program to the best free solver that Drake has;
2. the solver details of the free solvers get the attribute ``optimizer_time``,
   which ``mrmp/graph.py`` reads (only the MOSEK details have it);
3. ``matplotlib.cm.get_cmap``, removed in Matplotlib 3.9, is restored because
   the drawing code calls it with the pinned Matplotlib 3.10.1.

The programs, their costs and their constraints stay the same.
"""
import matplotlib
import pydrake.all as drake

_LICENSED_SOLVER = drake.MosekSolver


class FreeSolver:
    """Stand-in for the interface of MosekSolver that the repository uses."""

    @staticmethod
    def id():
        """Keep the MOSEK id, so that MOSEK-only options are ignored."""
        return _LICENSED_SOLVER.id()

    @staticmethod
    def Solve(prog, initial_guess=None, solver_options=None):
        """Solve with the solver that Drake chooses (MOSEK is not enabled)."""
        del solver_options  # MOSEK tolerances and printing only
        solver = drake.MakeSolver(drake.ChooseBestSolver(prog))
        return solver.Solve(prog, initial_guess, None)


def install():
    """Install the three replacements; refuse to run if MOSEK is enabled."""
    if _LICENSED_SOLVER().enabled():
        raise RuntimeError("a MOSEK licence is present: use the original code")
    drake.MosekSolver = FreeSolver
    for name in ("ClarabelSolverDetails", "ScsSolverDetails",
                 "ClpSolverDetails", "OsqpSolverDetails", "CsdpSolverDetails"):
        details = getattr(drake, name, None)
        if details is not None and not hasattr(details, "optimizer_time"):
            details.optimizer_time = property(
                lambda self: getattr(self, "solve_time", float("nan")))
    if not hasattr(matplotlib.cm, "get_cmap"):
        matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
