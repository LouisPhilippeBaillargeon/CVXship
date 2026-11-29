from types import SimpleNamespace

from cvxpy.error import SolverError

import lib.optimizers as optimizers


def test_solve_optimizer_problem_records_solver_error(monkeypatch):
    def fail_solve(problem, **kwargs):
        raise SolverError("Solver 'MOSEK' failed.")

    monkeypatch.setattr(optimizers, "solve_with_logging", fail_solve)

    runner = SimpleNamespace()
    problem = SimpleNamespace(status=None, solver_stats=None)

    ok = optimizers._solve_optimizer_problem(
        runner,
        problem,
        "JoPSPo-D",
        verbose=False,
        solve_kind="MICP",
    )

    assert ok is False
    assert runner.solver_status == "solver_error"
    assert runner.solve_time >= 0.0
    assert runner.failure_reason == "solver_error:Solver 'MOSEK' failed."
