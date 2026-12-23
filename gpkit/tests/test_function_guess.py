"""Tests for exp_guess: exp on a constraint's greater-than side, by tangents"""

from itertools import pairwise

import numpy as np
import pytest

from gpkit import Model, Variable, VectorVariable, exp_guess, pi, units
from gpkit.constraints.set import keyed_constraints
from gpkit.constraints.tight import Tight
from gpkit.display.render import LATEX, render
from gpkit.exceptions import InvalidGPConstraint
from gpkit.tests.test_gpm_build import build

# A point source behind a shield at a fixed distance, neglecting buildup
S, R, D_MAX, MU = 1e10, 1, 1e3, 10  # [1/s], [m], [1/(s*m^2)], [1/m]
LN_K = np.log(S / (4 * np.pi * R**2 * D_MAX))  # e-foldings the shield must give


def shield(guess=10):
    """The thinnest shield holding the dose rate at r to D_max: mu*t = ln K."""
    s = Variable("S", "1/s", "source strength", value=S)
    r = Variable("r", "m", "distance", value=R)
    d = Variable("D_max", "1/(s*m^2)", "dose rate limit", value=D_MAX)
    mu = Variable("mu", "1/m", "attenuation coefficient", value=MU)
    t = Variable("t", "cm", "shield thickness")
    dose = s / (4 * pi * r**2 * d) <= exp_guess(mu * t, guess)
    return Model(t, [dose]), dose, {"S": s, "t": t}


def meters(length):
    return length.to("m").magnitude


class TestShield:
    def test_localsolve_reaches_closed_form(self, solver):
        m, _, v = shield()
        sol = m.localsolve(solver=solver, verbosity=0)
        assert meters(sol[v["t"]]) == pytest.approx(LN_K / MU, rel=1e-5)
        assert sol.sens.variables[v["S"]] == pytest.approx(1 / LN_K, rel=1e-4)
        assert m.program.slack == 1  # guessed, so no slack

    def test_each_gp_is_conservative(self, solver):
        m, _, _ = shield()
        m.localsolve(solver=solver, verbosity=0)
        costs = [meters(res.cost) for res in m.program.results]
        assert costs[0] > LN_K / MU * (1 + 1e-2)
        assert all(b <= a * (1 + 1e-6) for a, b in pairwise(costs))

    def test_solve_points_to_localsolve(self, solver):
        m, _, _ = shield()
        with pytest.raises(InvalidGPConstraint, match="localsolve"):
            m.solve(solver=solver, verbosity=0)

    def test_local_gp_is_the_first_gp(self, solver):
        m, _, _ = shield()
        first = m.local_gp().solve(solver=solver, verbosity=0)
        m.localsolve(solver=solver, verbosity=0)
        assert meters(first.cost) == pytest.approx(meters(m.program.results[0].cost))

    def test_sensitivity_is_keyed_to_the_written_constraint(self, solver):
        m, dose, _ = shield()
        sol = m.localsolve(solver=solver, verbosity=0)
        (key,) = [k for k, c in keyed_constraints(m) if c is dose]
        assert sol.sens.constraints_by_key[key] == pytest.approx(1 / LN_K, rel=1e-4)

    def test_its_argument_gets_lambda_times_the_slope(self, solver):
        """dlog exp(m)/dlog m = m, ln K at the optimum: the less side's one term
        gets lambda, 1/ln K, and the argument -lambda*ln K = -1."""
        m, _, _ = shield()
        sol = m.localsolve(solver=solver, verbosity=0)
        ((_, terms),) = sol.sens.terms_by_key.items()
        assert terms == pytest.approx((1 / LN_K, -1), rel=1e-4)

    def test_unconverged_it_is_the_solved_gps_sensitivity(self, solver):
        """Duals go back through the tangent as built, at the previous solve,
        not re-measured at this one: the free t's column still sums to 0, and
        t = ln K/mu gives mu its -1, however loose reltol is."""
        m, _, v = shield()
        sol = m.localsolve(solver=solver, verbosity=0, reltol=1e-2)
        assert sol.sens.variables[v["t"]] == pytest.approx(0, abs=1e-6)
        assert sol.sens.variables["mu"] == pytest.approx(-1, abs=1e-6)

    @pytest.mark.parametrize("t_min", [0.1, 2])
    def test_tight_compares_with_its_exact_value(self, solver, t_min):
        "Tight where the dose limit sets t, 1.359 m, and loose where t_min does."
        _, dose, v = shield()
        m = Model(v["t"], [Tight([dose]), v["t"] >= t_min * units("m")])
        sol = m.localsolve(solver=solver, verbosity=0)
        warnings = sol.meta["warnings"].get("Unexpectedly Loose Constraints", [])
        if t_min == 0.1:
            assert not warnings
        else:
            (warn,) = warnings
            expected = 1 - np.exp(LN_K - MU * t_min)
            assert warn["value"] == pytest.approx(expected, rel=1e-6)

    def test_a_guess_far_too_low_overflows_clearly(self, solver):
        m, _, _ = shield(guess=1)
        with pytest.raises(OverflowError, match="a guess nearer the solution"):
            m.localsolve(solver=solver, verbosity=0)

    def test_it_prints_and_serializes_as_written(self):
        m, dose, _ = shield()
        assert str(dose) == "S/(4⋅π⋅r²⋅D_max) ≤ exp_guess(mu⋅t, 10)"
        assert r"\exp\left(" in render(dose, LATEX)
        ir = m.to_ir()["constraints"]
        (entry,) = [e for e in ir.values() if e["type"] == "FunctionGuessInequality"]
        assert entry["right"]["ast"]["op"] == "exp_guess"
        (argument,) = entry["right"]["argument"]["terms"]  # mu*t, which duals index
        assert argument["exps"] == {"mu": 1, "t": 1}


class TestWrittenForm:
    def test_each_element_of_a_vector_side(self, solver):
        x, a = Variable("x"), VectorVariable(2, "a", value=[2, 5])
        m = Model(x, [a <= exp_guess(x, 2)])
        sol = m.localsolve(solver=solver, verbosity=0)
        assert sol[x] == pytest.approx(np.log(5), rel=1e-5)

    @pytest.mark.parametrize(
        ("write", "error", "match"),
        [
            (lambda x, _: exp_guess(x + 1, 1), TypeError, "takes a monomial"),
            (lambda _, t: exp_guess(t, 1), ValueError, "dimensionless"),
            (lambda x, _: exp_guess(x, 0), ValueError, "number > 0"),
            (lambda x, _: exp_guess(x, 1) <= 2, TypeError, "greater-than side"),
            (lambda x, _: exp_guess(x, 1) == 2, TypeError, "greater-than side"),
            (lambda x, _: 2 * exp_guess(x, 1), TypeError, "unsupported operand"),
            (lambda x, _: exp_guess(x, 1) + x, TypeError, "unsupported operand"),
            (lambda x, _: exp_guess(x, 1) * exp_guess(x, 1), TypeError, "operand"),
        ],
    )
    def test_what_it_refuses(self, write, error, match):
        with pytest.raises(error, match=match):
            write(Variable("x"), Variable("t", "m"))


class TestGPM:
    def test_it_solves_to_the_closed_form(self, tmp_path):
        text = f"""\
            model Shield "A shield at a fixed distance from a point source."
              minimize t
              S = {S:g} [1/s] "source strength"
              r = {R} [m] "distance"
              D_max = {D_MAX:g} [1/(s*m^2)] "dose rate limit"
              mu = {MU} [1/m] "attenuation coefficient"
              t [cm] "shield thickness"
              dose: S/(4*pi*r^2*D_max) <= exp_guess(mu*t, 10)
            """
        sol = build(tmp_path, text).localsolve(verbosity=0)
        assert meters(sol.cost) == pytest.approx(LN_K / MU, rel=1e-5)
