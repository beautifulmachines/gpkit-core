"Tests for choosing the solver a program is handed to"

import os
import sys
import threading

import pytest
from cvxopt import matrix
from cvxopt.solvers import gp as cvxopt_gp

from gpkit import Model, Variable, settings
from gpkit.solvers import DefaultSolver, default_solver
from gpkit.solvers.cvxopt import optimize as cvxopt_optimize
from gpkit.tests.conftest import run_threads


def test_default_is_the_solver_chosen_at_build():
    assert default_solver() == settings["default_solver"]


def test_override_is_scoped_to_its_block():
    with DefaultSolver("a_solver"):
        assert default_solver() == "a_solver"
    assert default_solver() == settings["default_solver"]


def test_override_is_reentrant():
    "Exiting an inner block must restore the outer one, not the build default."
    with DefaultSolver("outer"):
        with DefaultSolver("inner"):
            assert default_solver() == "inner"
        assert default_solver() == "outer"


def test_no_solver_available_says_so():
    "A build that found no solver gives a clear error, not an empty name."
    build_default = settings["default_solver"]
    settings["default_solver"] = ""
    try:
        with pytest.raises(ValueError, match="No default solver"):
            default_solver()
    finally:
        settings["default_solver"] = build_default


def test_thread_isolation():
    "One thread's override must not retarget another thread's solve."
    override_set = threading.Barrier(4)
    reads_done = threading.Barrier(4)
    seen = {}

    def choose(i):
        if i == 0:
            with DefaultSolver("only_mine"):
                override_set.wait(timeout=10)  # hold the override while others read
                seen[i] = default_solver()
                reads_done.wait(timeout=10)
        else:
            override_set.wait(timeout=10)
            seen[i] = default_solver()
            reads_done.wait(timeout=10)

    run_threads(choose, count=4)
    assert seen[0] == "only_mine"
    assert [seen[i] for i in (1, 2, 3)] == [settings["default_solver"]] * 3


def test_bare_solve_uses_the_active_default():
    "A solve that names no solver is handed the contextual default."
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return cvxopt_optimize(*args, **kwargs)

    x = Variable("x")
    m = Model(x, [x >= 2])
    with DefaultSolver(spy):
        sol = m.solve(verbosity=0)
    assert len(calls) == 1
    assert sol.cost == pytest.approx(2, rel=1e-4)


def test_named_solver_beats_the_default():
    "An explicit solver= argument wins over the contextual default."
    x = Variable("x")
    m = Model(x, [x >= 2])
    with DefaultSolver("not_a_solver"):
        sol = m.solve(solver="cvxopt", verbosity=0)
    assert sol.cost == pytest.approx(2, rel=1e-4)


@pytest.mark.parametrize("verbosity", [0, 1, 2])
def test_verbosity_chooses_what_prints_not_what_is_logged(verbosity, capsys):
    x = Variable("x")
    m = Model(x, [x >= 2])
    m.solve(solver="cvxopt", verbosity=verbosity)
    printed = capsys.readouterr().out
    assert ("Solving took" in printed) == (verbosity > 0)
    assert ("pcost" in printed) == (verbosity > 1)
    log = m.program.solve_log.written
    assert log.split()[0] == "pcost"
    assert log.endswith("Optimal solution found.\n")


def test_errors_that_are_not_about_the_model_come_through():
    "Only a solver's verdict on the model is reported as infeasibility."

    def broken(*_args, **_kwargs):
        raise KeyError("a bug")

    x = Variable("x")
    m = Model(x, [x >= 2])
    with pytest.raises(KeyError, match="a bug"):
        m.solve(solver=broken, verbosity=0)
    with pytest.raises(ValueError, match="must be a positive integer"):
        m.solve(solver="cvxopt", options={"maxiters": 0}, verbosity=0)


def test_overlapping_solves_keep_their_own_logs():
    "Solves in different threads run at the same time, each with its own log."
    solving = threading.Barrier(4)

    def log_of(i, solver):
        x, y = Variable("x"), Variable("y")
        m = Model(x + y, [x * y >= i + 2, x >= y**0.5])
        m.solve(solver=solver, verbosity=0)
        return m.program.solve_log.written

    def overlapping(*args, **kwargs):
        solving.wait(timeout=10)  # breaks unless all four are solving at once
        return cvxopt_optimize(*args, **kwargs)

    logs = {}

    def worker(i):
        logs[i] = log_of(i, overlapping)

    run_threads(worker, count=4)
    alone = {i: log_of(i, cvxopt_optimize) for i in range(4)}
    assert logs == alone
    assert len(set(alone.values())) == 4


def test_cvxopt_prints_as_usual_outside_gpkit(capsys):
    "gpkit redirects cvxopt's printing only during a gpkit solve."
    one = matrix(1.0)
    cvxopt_gp([1], one, one, G=-one, h=matrix(0.0))
    assert "Optimal solution found." in capsys.readouterr().out


MSKEXPOPT = """#!/bin/sh
echo "interior-point log"
cat > "$3" <<END
PROBLEM STATUS      : PRIMAL_AND_DUAL_FEASIBLE
SOLUTION STATUS     : OPTIMAL
OBJECTIVE           : 2.000000e+000

PRIMAL VARIABLES
INDEX   ACTIVITY
1       6.931471805599453e-001

DUAL VARIABLES
INDEX   ACTIVITY
1       1.000000e+000
2       1.000000e+000
END
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in is a shell script")
def test_mosek_cli_output_goes_to_the_log(tmp_path, monkeypatch, capsys):
    "Uses a stand-in for mskexpopt, which solves only this model."
    program = tmp_path / "mskexpopt"
    program.write_text(MSKEXPOPT)
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    x = Variable("x")
    m = Model(x, [x >= 2])
    assert m.solve(solver="mosek_cli", verbosity=0).cost == pytest.approx(2)
    assert m.program.solve_log.written == "interior-point log\n"
    assert not capsys.readouterr().out
