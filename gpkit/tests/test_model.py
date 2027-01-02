"""Tests for GP and SP classes"""

import copy
import os
import subprocess
import sys
from io import StringIO

import numpy as np
import pytest

from gpkit import (
    ArrayVariable,
    Model,
    NamedVariables,
    SignomialEquality,
    SignomialsEnabled,
    Var,
    Variable,
    Vectorize,
    VectorVariable,
    settings,
    units,
)
from gpkit.constraints.bounded import Bounded
from gpkit.constraints.relax import (
    ConstantsRelaxed,
    ConstraintsRelaxed,
    ConstraintsRelaxedEqually,
)
from gpkit.constraints.set import fixed_values, keyed_constraints
from gpkit.exceptions import (
    DualInfeasible,
    InvalidGPConstraint,
    InvalidPosynomial,
    PrimalInfeasible,
    UnboundedGP,
    UnknownInfeasible,
    UnnecessarySGP,
)
from gpkit.programs.gp import DEFAULT_SOLVER_KWARGS
from gpkit.units import DimensionalityError
from gpkit.util.small_classes import CootMatrix

NDIGS = {"cvxopt": 5, "mosek_cli": 5, "mosek_conif": 3}
# name: decimal places of accuracy achieved in these tests


def get_ndig(solver_name):
    """Get the number of decimal places for a given solver"""
    return NDIGS.get(solver_name, 5)  # default to 5 if solver not found


class TestGP:
    """
    Test GeometricPrograms.
    This TestCase gets run once for each installed solver via the solver fixture.
    """

    def test_no_monomial_constraints(self, solver):
        x = Variable("x")
        ndig = get_ndig(solver)
        sol = Model(x, [x + 1 / x <= 3]).solve(solver=solver, verbosity=0)
        assert sol.cost == pytest.approx(0.381966, abs=10 ** (-ndig))

    def test_trivial_gp(self, solver):
        """
        Create and solve a trivial GP:
            minimize    x + 2y
            subject to  xy >= 1

        The global optimum is (x, y) = (sqrt(2), 1/sqrt(2)).
        """
        x = Variable("x")
        y = Variable("y")
        prob = Model(cost=(x + 2 * y), constraints=[x * y >= 1])
        assert prob.is_gp()
        sol = prob.solve(solver=solver, verbosity=0)
        assert isinstance(prob.latex(), str)
        assert isinstance(prob._repr_latex_(), str)
        assert sol["x"] == pytest.approx(np.sqrt(2.0), abs=10 ** (-get_ndig(solver)))
        assert sol["y"] == pytest.approx(
            1 / np.sqrt(2.0), abs=10 ** (-get_ndig(solver))
        )
        assert sol["x"] + 2 * sol["y"] == pytest.approx(
            2 * np.sqrt(2), abs=10 ** (-get_ndig(solver))
        )
        assert sol.cost == pytest.approx(2 * np.sqrt(2), abs=10 ** (-get_ndig(solver)))

    def test_dup_eq_constraint(self, solver):
        # regression test for issue #1551
        a = Variable("a", value=1)
        b = Variable("b")
        c = Variable("c", value=2)
        d = Variable("d")
        z = Variable("z", value=0.5)

        # create a simple GP with equality constraints
        const = [
            z == b / a,
            z == d / c,
        ]

        # simple cost
        cost = a + b + c + d

        # create a model
        m = Model(cost, const)

        # solve the first version of the model (solves successfully)
        m.solve(verbosity=0, solver=solver)

        # add a redundant equality constraint
        m.extend([z == b / a])

        # solver will fail and attempt to debug
        m.solve(verbosity=0, solver=solver)

    def test_same_exponents_different_coefficients(self, solver):
        "x >= 2 and x >= 5 share exponents but are not duplicates"
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")
        m = Model(x / (y * z), [x >= 2, 2 * y + 2 * z <= 1, x >= 5])
        sol = m.solve(verbosity=0, solver=solver)
        assert sol[x] == pytest.approx(5, abs=10 ** (-get_ndig(solver)))
        assert sol.cost == pytest.approx(80, abs=10 ** (-get_ndig(solver)))

    def test_sigeq(self, solver):
        x = Variable("x")
        y = VectorVariable(1, "y")
        c = Variable("c")
        # test left vector input to sigeq
        with SignomialsEnabled():
            m = Model(
                c,
                [c >= (x + 0.25) ** 2 + (y - 0.5) ** 2, SignomialEquality(x**2 + x, y)],
            )
        assert not m.is_gp()
        sol = m.localsolve(solver=solver, verbosity=0)
        assert sol["x"] == pytest.approx(0.1639472, abs=10 ** (-get_ndig(solver)))
        assert sol["y"][0] == pytest.approx(0.1908254, abs=10 ** (-get_ndig(solver)))
        assert sol["c"] == pytest.approx(0.2669448, abs=10 ** (-get_ndig(solver)))
        # test right vector input to sigeq
        with SignomialsEnabled():
            m = Model(
                c,
                [c >= (x + 0.25) ** 2 + (y - 0.5) ** 2, SignomialEquality(y, x**2 + x)],
            )
        sol = m.localsolve(solver=solver, verbosity=0)
        assert sol["x"] == pytest.approx(0.1639472, abs=10 ** (-get_ndig(solver)))
        assert sol["y"][0] == pytest.approx(0.1908254, abs=10 ** (-get_ndig(solver)))
        assert sol["c"] == pytest.approx(0.2669448, abs=10 ** (-get_ndig(solver)))
        # test scalar input to sigeq
        z = Variable("z")
        with SignomialsEnabled():
            m = Model(
                c,
                [c >= (x + 0.25) ** 2 + (z - 0.5) ** 2, SignomialEquality(x**2 + x, z)],
            )
        sol = m.localsolve(solver=solver, verbosity=0)
        assert sol["x"] == pytest.approx(0.1639472, abs=10 ** (-get_ndig(solver)))
        assert sol["z"] == pytest.approx(0.1908254, abs=10 ** (-get_ndig(solver)))
        assert sol["c"] == pytest.approx(0.2669448, abs=10 ** (-get_ndig(solver)))

    def test_601(self, solver):
        # tautological monomials should solve but not pass to the solver
        x = Variable("x")
        y = Variable("y", value=2)
        m = Model(x, [x >= 1, y == 2])
        m.solve(solver=solver, verbosity=0)
        assert len(list(m.as_hmapslt1({}))) == 3
        assert len(m.program.hmaps) == 2

    def test_cost_freeing(self, solver):
        "Test freeing a variable that's in the cost."
        x = Variable("x", value=1)
        x_min = Variable("x_{min}", value=2)
        intermediary = Variable("intermediary")
        m = Model(x, [x >= intermediary, intermediary >= x_min])
        with pytest.raises((PrimalInfeasible, UnknownInfeasible)):
            m.solve(solver=solver, verbosity=0)
        x = Variable("x", value=1)
        x_min = Variable("x_{min}", value=2)
        m = Model(x, [x >= x_min])
        with pytest.raises(PrimalInfeasible):
            m.solve(solver=solver, verbosity=0)
        m.free(x)
        assert m.solve(solver=solver, verbosity=0).cost == pytest.approx(2)
        m.free(x_min)
        with pytest.raises(UnboundedGP):
            m.solve(solver=solver, verbosity=0)
        gp = m.gp(checkbounds=False)
        with pytest.raises(DualInfeasible):
            gp.solve(solver=solver, verbosity=0)

    def test_infeasible_raises_even_with_verbosity(self, solver):
        """GP.solve() should raise on infeasibility regardless of verbosity.

        Previously, at verbosity > 0, a fast (< 1s) infeasible solve would
        silently call self.model.debug() and return whatever it produced --
        a Solution for a *different*, relaxed problem -- instead of raising.
        Callers who want a debug breakdown should call .debug() themselves.
        """
        x = Variable("x", value=1)
        x_min = Variable("x_{min}", value=2)
        intermediary = Variable("intermediary")
        m = Model(x, [x >= intermediary, intermediary >= x_min])
        with pytest.raises((PrimalInfeasible, UnknownInfeasible)):
            m.solve(solver=solver, verbosity=1)

    def test_simple_united_gp(self, solver):
        R = Variable("R", "nautical_miles")
        a0 = Variable("a0", "m/s", value=340.29)
        theta = Variable("\\theta", value=0.7598)
        t = Variable("t", "hr", value=10)
        T_loiter = Variable("T_{loiter}", "hr", value=1)
        T_reserve = Variable("T_{reserve}", "min", value=45)
        M = VectorVariable(2, "M")

        prob = Model(
            1 / R, [t >= sum(R / a0 / M / theta**0.5) + T_loiter + T_reserve, M <= 0.76]
        )
        sol = prob.solve(solver=solver, verbosity=0)
        assert 0.000553226 / sol.cost.magnitude == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )
        assert 340.29 / sol.constants["a0"] == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )
        assert 340.29 * a0.units / sol["a0"] == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )
        assert 1807.58 / sol.primal["R"] == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )
        assert 1807.58 * R.units / sol["R"] == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )

    def test_trivial_vector_gp(self, solver):
        "Create and solve a trivial GP with VectorVariables"
        x = VectorVariable(2, "x")
        y = VectorVariable(2, "y")
        prob = Model(cost=(sum(x) + 2 * sum(y)), constraints=[x * y >= 1])
        sol = prob.solve(solver=solver, verbosity=0)
        assert sol["x"].shape == (2,)
        assert sol["y"].shape == (2,)
        for x, y in zip(sol["x"], sol["y"]):
            assert x == pytest.approx(np.sqrt(2.0), abs=10 ** (-get_ndig(solver)))
            assert y == pytest.approx(1 / np.sqrt(2.0), abs=10 ** (-get_ndig(solver)))
        assert sol.cost / (4 * np.sqrt(2)) == pytest.approx(
            1.0, abs=10 ** (-get_ndig(solver))
        )

    def test_mdd_example(self, solver):
        Cl = Variable("Cl", "-", "Lift Coefficient", value=0.5)
        Mdd = Variable("Mdd", "-", "Drag Divergence Mach Number")
        m1 = Model(1 / Mdd, [1 >= 5 * Mdd + 0.5, Mdd >= 0.00001])
        m2 = Model(1 / Mdd, [1 >= 5 * Mdd + 0.5])
        m3 = Model(1 / Mdd, [1 >= 5 * Mdd + Cl, Mdd >= 0.00001])
        sol1 = m1.solve(solver=solver, verbosity=0)
        sol2 = m2.solve(solver=solver, verbosity=0)
        sol3 = m3.solve(solver=solver, verbosity=0)
        gp1, gp2, gp3 = [m.program for m in [m1, m2, m3]]
        assert gp1.data.A == CootMatrix(row=[0, 1, 2], col=[0, 0, 0], data=[-1, 1, -1])
        assert gp2.data.A == CootMatrix(row=[0, 1], col=[0, 0], data=[-1, 1])
        assert gp3.data.A == CootMatrix(row=[0, 1, 2], col=[0, 0, 0], data=[-1, 1, -1])
        assert (gp3.data.A.todense() == np.array([[-1, 1, -1]]).T).all()
        assert sol1[Mdd] == pytest.approx(sol2[Mdd])
        assert sol1[Mdd] == pytest.approx(sol3[Mdd])
        assert sol2[Mdd] == pytest.approx(sol3[Mdd])

    def test_additive_constants(self, solver):
        x = Variable("x")
        m = Model(1 / x, [1 >= 5 * x + 0.5, 1 >= 5 * x])
        m.solve(solver=solver, verbosity=0)
        gp = m.program  # created by solve()
        assert gp.data.c[1] == 2 * gp.data.c[2]
        assert gp.data.A.data[1] == gp.data.A.data[2]

    def test_zeroing(self, solver):
        L = Variable("L")
        k = Variable("k", value=0)
        with SignomialsEnabled():
            constr = [L - 5 * k <= 10]
        sol = Model(1 / L, constr).solve(solver, verbosity=0)
        assert sol[L] == pytest.approx(10, abs=10 ** (-get_ndig(solver)))
        assert sol.cost == pytest.approx(0.1, abs=10 ** (-get_ndig(solver)))
        assert sol.almost_equal(sol)

    @pytest.mark.parametrize(
        "solver", [s for s in settings["installed_solvers"] if s != "cvxopt"]
    )
    def test_singular(self, solver):
        """Create and solve GP with a singular A matrix.

        cvxopt cannot solve singular problems.
        """
        x = Variable("x")
        y = Variable("y")
        m = Model(y * x, [y * x >= 12])
        sol = m.solve(solver=solver, verbosity=0)
        assert sol.cost == pytest.approx(12, abs=10 ** (-get_ndig(solver)))

    def test_constants_in_objective_1(self, solver):
        "Issue 296"
        x1 = Variable("x1")
        x2 = Variable("x2")
        m = Model(1.0 + x1 + x2, [x1 >= 1.0, x2 >= 1.0])
        sol = m.solve(solver=solver, verbosity=0)
        assert sol.cost == pytest.approx(3, abs=10 ** (-get_ndig(solver)))

    def test_constants_in_objective_2(self, solver):
        "Issue 296"
        x1 = Variable("x1")
        x2 = Variable("x2")
        m = Model(x1**2 + 100 + 3 * x2, [x1 >= 10.0, x2 >= 15.0])
        sol = m.solve(solver=solver, verbosity=0)
        assert sol.cost / 245.0 == pytest.approx(1, abs=10 ** (-get_ndig(solver)))

    def test_terminating_constant_(self, solver):
        x = Variable("x")
        y = Variable("y", value=0.5)
        prob = Model(1 / x, [x + y <= 4])
        sol = prob.solve(verbosity=0)
        assert sol.cost == pytest.approx(1 / 3.5, abs=10 ** (-get_ndig(solver)))

    def test_exps_is_tuple(self, solver):
        "issue 407"
        x = Variable("x")
        m = Model(x, [x >= 1])
        m.solve(solver=solver, verbosity=0)
        assert isinstance(m.program.cost.exps, tuple)

    def test_sweep_not_modify_subs(self, solver):
        "make sure sweeping does not modify substitutions"
        A = Variable("A", "ft^2")
        d = Variable("d", "in", value=6)
        m = Model(A, [A >= np.pi / 4 * d**2])
        assert fixed_values(m) == {d.key: 6}
        sol = m.sweep({d: [3, 12, 36]}, solver=solver, verbosity=0)
        assert sol[1][A] / A.units == pytest.approx(0.785398165)
        assert fixed_values(m) == {d.key: 6}

    @pytest.mark.parametrize(
        "solver", [s for s in settings["installed_solvers"] if s == "cvxopt"]
    )
    def test_cvxopt_kwargs(self, solver):
        """Test that kwargs can be passed to cvxopt solver."""
        x = Variable("x")
        m = Model(x, [x >= 12])
        sol = m.solve(solver=solver, verbosity=0, kktsolver="ldl")
        assert sol.cost == pytest.approx(12.0, abs=10 ** (-get_ndig(solver)))

    def test_printing_with_asymmetric_lineage_depth(self, solver):
        """Regression: sol.table() raised IndexError when the same model class
        appears at two different lineage depths in the same solution.

        NamedVariables.modelnums is keyed by (parent_lineage, class_name), so
        the same class in two distinct parent contexts each gets number 0:
          - standalone Inner() → lineage (("Inner", 0),) → lineagestr "Inner0"
          - Outer's Inner()   → lineage (("Outer", 0), ("Inner", 0)) → "Outer0.Inner0"
        Both produce "Inner0" at depth 1, causing a name collision. Widening
        to depth 2 read lineages[-2] of the 1-element standalone list, and
        raised IndexError.
        """

        class _Inner(Model):
            def setup(self):
                v = self.v = Variable("v")
                return [v >= 1]

        class _Outer(Model):
            def setup(self):
                self.inner = _Inner()
                return [self.inner]

        outer = _Outer()
        inner_standalone = _Inner()
        m = Model(
            outer.inner.v + inner_standalone.v,
            [outer, inner_standalone],
        )
        sol = m.solve(solver=solver, verbosity=0)
        tab = sol.table()  # Must not raise IndexError
        assert isinstance(tab, str)


class TestGPSensitivities:
    "test cases for GP sensitivity output -- run for each installed solver"

    def test_sensitivities(self, solver):
        W_payload = Variable("W_{payload}", "lbf", value=175 * (195 + 30))
        f_oew = Variable("f_{oew}", "-", "OEW/MTOW", value=0.53)
        fuel_per_nm = Variable("\\theta_{fuel}", "lbf/nautical_mile", value=13.75)
        R = Variable("R", "nautical_miles", "range", value=3000)
        mtow = Variable("MTOW", "lbf", "max take off weight")

        m = Model(
            61.3e6 * units.USD * (mtow / (1e5 * units.lbf)) ** 0.807,
            [mtow >= W_payload + f_oew * mtow + fuel_per_nm * R],
        )
        sol = m.solve(solver=solver, verbosity=0)
        senss = sol.sens.variables
        assert senss[f_oew] == pytest.approx(0.91, abs=0.01)
        assert senss[R] == pytest.approx(0.41, abs=0.01)
        assert senss[fuel_per_nm] == pytest.approx(0.41, abs=0.01)
        assert senss[W_payload] == pytest.approx(0.39, abs=0.01)

    def test_cost_senss_when_substitution_merges_monomials(self, solver):
        """Two cost monomials collapsing into one must still report separately.

        `a*x + b*x` is two monomials as written and one after a and b are fixed,
        so the solved nu is shorter than the written hmap (#329). Each written
        term's share is its coefficient over the merged total: 2/5 and 3/5.
        """
        a = Variable("a", "-", value=2.0)
        b = Variable("b", "-", value=3.0)
        x = Variable("x", "-")
        m = Model(a * x + b * x, [x >= 1])
        sol = m.solve(solver=solver, verbosity=0)
        assert float(sol.cost) == pytest.approx(5.0)
        senss = sol.sens.variables
        assert senss[a.key] == pytest.approx(0.4)
        assert senss[b.key] == pytest.approx(0.6)
        # the cost's duals sum to 1, so the two shares account for all of it
        assert senss[a.key] + senss[b.key] == pytest.approx(1.0)
        # x is free, so its column of A^T nu vanishes
        assert senss[x.key] == pytest.approx(0.0, abs=1e-9)

    def test_cost_senss_survive_a_merge_against_a_constant(self, solver):
        "A written term whose variables all vanish still owns its share."
        a = Variable("a", "-", value=1.5)
        x = Variable("x", "-")
        m = Model(a * x + x, [x >= 2])  # a*x and x merge into 2.5*x
        sol = m.solve(solver=solver, verbosity=0)
        assert float(sol.cost) == pytest.approx(5.0)
        assert sol.sens.variables[a.key] == pytest.approx(0.6)  # 1.5/2.5

    def test_terms_by_key_gives_a_constraints_term_shares(self, solver):
        """Per-monomial duals, keyed as the aggregate ones are (#324): lambda
        times each written monomial's elasticity, minus on the greater side.

        The weight buildup below has shares 0.3/0.2/0.5 -- the fractions of W
        each term accounts for -- which the aggregate lambda alone cannot give.
        """
        W = Variable("W", "N")
        W_s, W_f = Variable("W_s", "N"), Variable("W_f", "N")
        W_p = Variable("W_p", "N", value=20.0)
        m = Model(W, [W >= W_s + W_f + W_p, W_s >= 0.3 * W, W_f >= 0.2 * W])
        sol = m.solve(solver=solver, verbosity=0)
        assert sol.cost.magnitude == pytest.approx(40.0)

        buildup = next(
            k for k, c in keyed_constraints(m) if "W_s + W_f + W_p" in str(c)
        )
        greater, *nu = sol.sens.terms_by_key[buildup]  # W, then W_s + W_f + W_p
        la = sol.sens.constraints_by_key[buildup]
        assert greater == pytest.approx(-la)
        assert [n / la for n in nu] == pytest.approx([0.3, 0.2, 0.5], abs=1e-6)

    def test_cost_terms_share_out_the_objective(self, solver):
        "The cost's duals are a distribution: they sum to 1."
        x, y = Variable("x", "-"), Variable("y", "-")
        m = Model(x + y, [x >= 1, y >= 3])
        sol = m.solve(solver=solver, verbosity=0)
        assert float(sol.cost) == pytest.approx(4.0)
        assert sum(sol.sens.cost_terms) == pytest.approx(1.0)
        assert sorted(sol.sens.cost_terms) == pytest.approx([0.25, 0.75])

    def test_a_monomial_equality_has_two_opposite_terms(self, solver):
        "Nothing fixed, so substitution hands back the constraint's own posys"
        x, y = Variable("x", "-"), Variable("y", "-")
        m = Model(x, [x == y, y >= 2])  # x >= y, the reverse direction, binds
        sol = m.solve(solver=solver, verbosity=0)
        eq = next(k for k, con in keyed_constraints(m) if "=" in str(con))
        la = sol.sens.constraints_by_key[eq]
        assert la == pytest.approx(-1)
        assert sol.sens.terms_by_key[eq] == pytest.approx((la, -la))
        again = m.solve(solver=solver, verbosity=0)  # nothing a solve sets lingers
        assert again.sens.constraints_by_key[eq] == pytest.approx(la)

    def test_lambda_is_the_constraints_as_written(self, solver):
        """`W >= W_p + f*W` solves as `(W_p/W)/(1 - f) <= 1`, whose own lambda
        is 1. Relaxing it as written, W*r >= ..., gives 1/(1 - f)."""
        W, W_p = Variable("W"), Variable("W_p", value=10)
        f, r = Variable("f", value=0.5), Variable("r", value=1)
        m = Model(W, [W * r >= W_p + f * W])
        sol = m.solve(solver=solver, verbosity=0)
        ((key, la),) = sol.sens.constraints_by_key.items()
        assert la == pytest.approx(2.0)
        assert la == pytest.approx(-sol.sens.variables[r.key])
        assert sum(sol.sens.terms_by_key[key][1:]) == pytest.approx(la)

    def test_a_signomial_made_gp_by_substitution_has_its_written_terms(self, solver):
        """`x + y >= z` with y and z fixed solves as `(z - y)/x <= 1`; splitting
        it moved y across, so lambda as written is z/(z - y)."""
        x, y, z = Variable("x"), Variable("y", value=1), Variable("z", value=4)
        with SignomialsEnabled():
            m = Model(x, [x + y >= z])
        sol = m.solve(solver=solver, verbosity=0)
        assert float(sol.cost) == pytest.approx(3.0)
        assert sol.sens.variables[z.key] == pytest.approx(4 / 3)
        assert sol.sens.variables[y.key] == pytest.approx(-1 / 3)
        ((key, la),) = sol.sens.constraints_by_key.items()
        assert la == pytest.approx(4 / 3)
        # x + y, the greater side, at shares 3/4 and 1/4; then z
        assert sol.sens.terms_by_key[key] == pytest.approx((-1, -1 / 3, 4 / 3))

    def test_fixed_and_free_keys_share_one_sensitivity_map(self, solver):
        "sens.variables covers both, so a filtered copy would be a second encoding."
        x = Variable("x")
        c = Variable("c", "-", value=2.0)
        sol = Model(x, [x >= c]).solve(solver=solver, verbosity=0)
        assert sol.sens.variables[c.key] == pytest.approx(1)
        assert x.key in sol.sens.variables
        assert set(sol.constants) == {c.key}  # how to filter, when needed

    def test_model_sens_is_sum_of_lambdas(self, solver):
        # sens.models[lineage] should equal sum(|lambda_i|) for constraints
        # owned by that lineage — not inflated by fixed-variable sensitivities.
        x = Variable("x")
        c = Variable("c", "-", value=2.0)
        m = Model(x, [x >= c])
        sol = m.solve(solver=solver, verbosity=0)
        sum_lambdas = sum(abs(v) for v in sol.sens.constraints_by_key.values())
        assert sol.sens.models.get("", 0) == pytest.approx(sum_lambdas, rel=1e-4)


class TestSP:
    "test case for SP class -- run for each installed solver via solver fixture"

    def test_unconverged_an_equality_is_the_solved_gps_sensitivity(self, solver):
        """Both sides of x + y = 2 are approximated where the last GP was
        built, so its lambda maps back through the split as written, not
        through the approximation: free variables still have none."""
        x, y = Variable("x"), Variable("y")
        with SignomialsEnabled():
            m = Model(x, [SignomialEquality(x + y, 2), y <= 1.5])
        sol = m.localsolve(solver=solver, verbosity=0, reltol=1e-1)
        assert sol.sens.variables[x.key] == pytest.approx(0, abs=1e-6)
        assert sol.sens.variables[y.key] == pytest.approx(0, abs=1e-6)

    def test_sp_relaxation(self, solver):
        w = Variable("w")
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")
        with SignomialsEnabled():
            m = Model(x, [x + y >= w, x + y <= z / 2, y <= x, y >= 1], {z: 3, w: 3})
        r1 = ConstantsRelaxed(m)
        assert len(r1.vks) == 8
        with pytest.raises(ValueError):
            _ = Model(x * r1.relaxvars, r1)  # no "prod"
        sp = Model(x * r1.relaxvars.prod() ** 10, r1).sp(use_pccp=False)
        cost = sp.localsolve(verbosity=0, solver=solver).cost
        assert cost / 1024 == pytest.approx(1, abs=10 ** (-get_ndig(solver)))
        m.debug(verbosity=0, solver=solver)
        with SignomialsEnabled():
            m = Model(x, [x + y >= z, x + y <= z / 2, y <= x, y >= 1], {z: 3})
        m.debug(verbosity=0, solver=solver)
        r2 = ConstraintsRelaxed(m)
        assert len(r2.vks) == 7
        sp = Model(x * r2.relaxvars.prod() ** 10, r2).sp(use_pccp=False)
        cost = sp.localsolve(verbosity=0, solver=solver).cost
        assert cost / 1024 == pytest.approx(1, abs=10 ** (-get_ndig(solver)))
        with SignomialsEnabled():
            m = Model(x, [x + y >= z, x + y <= z / 2, y <= x, y >= 1], {z: 3})
        m.debug(verbosity=0, solver=solver)
        r3 = ConstraintsRelaxedEqually(m)
        assert len(r3.vks) == 4
        sp = Model(x * r3.relaxvar**10, r3).sp(use_pccp=False)
        cost = sp.localsolve(verbosity=0, solver=solver).cost
        assert cost / (32 * 0.8786796585) == pytest.approx(
            1, abs=10 ** (-get_ndig(solver))
        )

    def test_sp_bounded(self, solver):
        x = Variable("x")
        y = Variable("y")

        with SignomialsEnabled():
            m = Model(x, [x + y >= 1, y <= 0.1])  # solves
        cost = m.localsolve(verbosity=0, solver=solver).cost
        assert cost == pytest.approx(0.9, abs=10 ** (-get_ndig(solver)))

        with SignomialsEnabled():
            m = Model(x, [x + y >= 1])  # dual infeasible
        with pytest.raises(UnboundedGP):
            m.localsolve(verbosity=0, solver=solver)
        gp = m.sp(checkbounds=False).gp()
        with pytest.raises(DualInfeasible):
            gp.solve(solver=solver, verbosity=0)

        with SignomialsEnabled():
            m = Model(x, Bounded([x + y >= 1]))
        sol = m.localsolve(verbosity=0, solver=solver)
        boundedness = sol.meta["boundedness"]
        # depends on solver, platform, whims of the numerical deities
        if "value near lower bound of 1e-30" in boundedness:  # pragma: no cover
            assert x.key in boundedness["value near lower bound of 1e-30"]
        else:  # pragma: no cover
            assert y.key in boundedness["value near upper bound of 1e+30"]

    def test_values_vs_subs(self, solver):
        # Substitutions update method
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")

        with SignomialsEnabled():
            constraints = [x + y >= z, y >= x - 1]
        m = Model(x + y * z, constraints)
        m.substitutions.update({"z": 5})
        sol = m.localsolve(verbosity=0, solver=solver)
        assert sol.cost == pytest.approx(13, abs=10 ** (-get_ndig(solver)))

        # Constant variable declaration method
        z = Variable("z", value=5)
        with SignomialsEnabled():
            constraints = [x + y >= z, y >= x - 1]
        m = Model(x + y * z, constraints)
        sol = m.localsolve(verbosity=0, solver=solver)
        assert sol.cost == pytest.approx(13, abs=10 ** (-get_ndig(solver)))

    def test_initially_infeasible(self, solver):
        x = Variable("x")
        y = Variable("y")

        with SignomialsEnabled():
            sigc = x >= y + y**2 - y**3
            sigc2 = x <= y**0.5

        m = Model(1 / x, [sigc, sigc2, y <= 0.5])

        sol = m.localsolve(verbosity=0, solver=solver)
        assert sol.cost == pytest.approx(2**0.5, abs=10 ** (-get_ndig(solver)))
        assert sol[y] == pytest.approx(0.5, abs=10 ** (-get_ndig(solver)))

    def test_sp_substitutions(self, solver):
        x = Variable("x")
        y = Variable("y", value=1)
        z = Variable("z", value=4)

        old_stdout = sys.stdout
        sys.stdout = stringout = StringIO()

        with SignomialsEnabled():
            m1 = Model(x, [x + z >= y])
        with pytest.raises(UnnecessarySGP):
            m1.localsolve(verbosity=0, solver=solver)
        with pytest.raises(UnboundedGP):
            m1.solve(verbosity=0, solver=solver)

        with SignomialsEnabled():
            m2 = Model(x, [x + y >= z])
            m2.substitutions[y] = 1
            m2.substitutions[z] = 4
        sol = m2.solve(solver, verbosity=0)
        assert sol.cost == pytest.approx(3, abs=10 ** (-get_ndig(solver)))

        sys.stdout = old_stdout
        assert stringout.getvalue() == (
            f"Warning: SignomialConstraint {m1[0]!s} became the "
            "tautological constraint 0 <= x + 3 after substitution.\n"
            f"Warning: SignomialConstraint {m1[0]!s} became the "
            "tautological constraint 0 <= x + 3 after substitution.\n"
        )

    def test_tautological(self, solver):
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")

        old_stdout = sys.stdout
        sys.stdout = stringout = StringIO()

        with SignomialsEnabled():
            m1 = Model(x, [x + y >= z, x >= y])
            m2 = Model(x, [x + 1 >= 0, x >= y])
        m1.substitutions.update({"z": 0, "y": 1})
        m2.substitutions.update({"y": 1})
        assert m1.solve(solver, verbosity=0).cost == pytest.approx(
            m2.solve(solver, verbosity=0).cost
        )

        sys.stdout = old_stdout
        assert stringout.getvalue() == (
            f"Warning: SignomialConstraint {m1[0]!s} became the "
            "tautological constraint 0 <= x + 1 after substitution.\n"
            f"Warning: SignomialConstraint {m2[0]!s} became the "
            "tautological constraint 0 <= x + 1 after substitution.\n"
        )

    def test_impossible(self, solver):
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")

        with SignomialsEnabled():
            m1 = Model(x, [x + y >= z, x >= y])
        m1.substitutions.update({"x": 0, "y": 0})
        with pytest.raises(ValueError):
            _ = m1.localsolve(solver=solver)

    def test_trivial_sp(self, solver):
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            m = Model(x, [x >= 1 - y, y <= 0.1])
        with pytest.raises(InvalidGPConstraint):
            m.solve(verbosity=0, solver=solver)
        sol = m.localsolve(solver, verbosity=0)
        assert sol.primal["x"] == pytest.approx(0.9, abs=10 ** (-get_ndig(solver)))
        with SignomialsEnabled():
            m = Model(x, [x + y >= 1, y <= 0.1])
        sol = m.localsolve(solver, verbosity=0)
        assert sol.primal["x"] == pytest.approx(0.9, abs=10 ** (-get_ndig(solver)))

    def test_tautological_spconstraint(self, solver):
        x = Variable("x")
        y = Variable("y")
        z = Variable("z", value=0)
        with SignomialsEnabled():
            m = Model(x, [x >= 1 - y, y <= 0.1, y >= z])
        with pytest.raises(InvalidGPConstraint):
            m.solve(verbosity=0, solver=solver)
        sol = m.localsolve(solver, verbosity=0)
        assert sol.primal["x"] == pytest.approx(0.9, abs=10 ** (-get_ndig(solver)))

    def test_relaxation(self, solver):
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            constraints = [y + x >= 2, y <= x]
        objective = x
        m = Model(objective, constraints)
        m.localsolve(verbosity=0, solver=solver)

        # issue #257

        A = VectorVariable(2, "A")
        B = ArrayVariable([2, 2], "B")
        C = VectorVariable(2, "C")
        with SignomialsEnabled():
            constraints = [A <= B.dot(C), B <= 1, C <= 1]
        obj = 1 / A[0] + 1 / A[1]
        m = Model(obj, constraints)
        m.localsolve(verbosity=0, solver=solver)

    def test_issue180(self, solver):
        L = Variable("L")
        Lmax = Variable("L_{max}", value=10)
        W = Variable("W")
        Wmax = Variable("W_{max}", value=10)
        A = Variable("A", value=10)
        Obj = Variable("Obj")
        a_val = 0.01
        a = Variable("a", value=a_val)
        with SignomialsEnabled():
            eqns = [
                L <= Lmax,
                W <= Wmax,
                L * W >= A,
                Obj >= a * (2 * L + 2 * W) + (1 - a) * (12 * W**-1 * L**-3),
            ]
        m = Model(Obj, eqns)
        spsol = m.solve(solver, verbosity=0)
        # now solve as GP
        m[-1] = Obj >= a_val * (2 * L + 2 * W) + (1 - a_val) * (12 * W**-1 * L**-3)
        gpsol = m.solve(solver, verbosity=0)
        assert spsol.cost == pytest.approx(gpsol.cost)

    def test_trivial_sp2(self, solver):
        x = Variable("x")
        y = Variable("y")

        # converging from above
        with SignomialsEnabled():
            constraints = [y + x >= 2, y >= x]
        objective = y
        x0 = 1
        y0 = 2
        m = Model(objective, constraints)
        sol1 = m.localsolve(x0={x: x0, y: y0}, verbosity=0, solver=solver)

        # converging from right
        with SignomialsEnabled():
            constraints = [y + x >= 2, y <= x]
        objective = x
        x0 = 2
        y0 = 1
        m = Model(objective, constraints)
        sol2 = m.localsolve(x0={x: x0, y: y0}, verbosity=0, solver=solver)

        assert sol1.primal["x"] == pytest.approx(
            sol2.primal["x"], abs=10 ** (-get_ndig(solver))
        )
        assert sol1.primal["y"] == pytest.approx(
            sol2.primal["x"], abs=10 ** (-get_ndig(solver))
        )

    def test_sp_initial_guess_sub(self, solver):
        x = Variable("x")
        y = Variable("y")
        x0 = 3
        y0 = 2
        with SignomialsEnabled():
            constraints = [y + x >= 4, y <= x]
        objective = x
        m = Model(objective, constraints)
        # Call to local solve with only variables
        sol = m.localsolve(x0={"x": x0, y: y0}, verbosity=0, solver=solver)
        assert sol[x] == pytest.approx(2, abs=10 ** (-get_ndig(solver)))
        assert sol.cost == pytest.approx(2, abs=10 ** (-get_ndig(solver)))

        # Call to local solve with only variable strings
        sol = m.localsolve(x0={"x": x0, "y": y0}, verbosity=0, solver=solver)
        assert sol["x"] == pytest.approx(2, abs=10 ** (-get_ndig(solver)))
        assert sol.cost == pytest.approx(2, abs=10 ** (-get_ndig(solver)))

        # Call to local solve with a mix of variable strings and variables
        sol = m.localsolve(x0={"x": x0, y: y0}, verbosity=0, solver=solver)
        assert sol.cost == pytest.approx(2, abs=10 ** (-get_ndig(solver)))

    def test_small_named_signomial(self, solver):
        x = Variable("x")
        z = Variable("z")
        local_ndig = 4
        nonzero_adder = 0.1
        with SignomialsEnabled():
            J = 0.01 * (x - 1) ** 2 + nonzero_adder
            with NamedVariables("SmallSignomial"):
                m = Model(z, [z >= J])
        sol = m.localsolve(verbosity=0, solver=solver)
        assert sol.cost == pytest.approx(nonzero_adder, abs=10 ** (-local_ndig))
        assert sol["x"] == pytest.approx(0.98725425, abs=10 ** (-get_ndig(solver)))

    def test_sigs_not_allowed_in_cost(self, solver):
        with SignomialsEnabled():
            x = Variable("x")
            y = Variable("y")
            J = 0.01 * ((x - 1) ** 2 + (y - 1) ** 2) + (x * y - 1) ** 2
            m = Model(J)
            with pytest.raises(InvalidPosynomial):
                m.localsolve(verbosity=0, solver=solver)

    def test_a_negative_value_cannot_make_a_signomial(self, solver):
        "A GP constraint can't become signomial through the sign of its data"
        x = Variable("x")
        c = Variable("c")
        y = Variable("y")
        m = Model(x, [y >= 1 + c * x, y <= 0.5], {c: -1})
        with pytest.raises(ValueError, match="negative: c"):
            m.gp()
        with pytest.raises(ValueError, match="negative: c"):
            m.localsolve(solver=solver)

    def test_reassigned_constant_cost(self, solver):
        # for issue 1131
        x = Variable("x")
        x_min = Variable("x_min", value=1)
        y = Variable("y")
        with SignomialsEnabled():
            m = Model(y, [y + 0.5 >= x, x >= x_min, 6 >= y])
        m.localsolve(verbosity=0, solver=solver)
        m.free(x_min)
        m.cost = 1 / x_min
        assert x_min not in m.sp().gp().substitutions

    def test_unbounded_debugging(self, solver):
        "Test nearly-dual-feasible problems"
        x = Variable("x")
        y = Variable("y")
        m = Model(x * y, [x * y**1.01 >= 100])
        with pytest.raises((DualInfeasible, UnknownInfeasible)):
            m.solve(solver, verbosity=0)
        # test one-sided bound
        m = Model(x * y, Bounded(m, lower=0.001))
        sol = m.solve(solver, verbosity=0)
        bounds = sol.meta["boundedness"]
        assert bounds["sensitive to lower bound of 0.001"] == {x.key}
        # end test one-sided bound
        m = Model(x * y, [x * y**1.01 >= 100])
        m = Model(x * y, Bounded(m))
        sol = m.solve(solver, verbosity=0)
        bounds = sol.meta["boundedness"]
        # depends on solver, platform, whims of the numerical deities
        if "sensitive to upper bound of 1e+30" in bounds:  # pragma: no cover
            assert y.key in bounds["sensitive to upper bound of 1e+30"]
        else:  # pragma: no cover
            assert x.key in bounds["sensitive to lower bound of 1e-30"]


class Thing(Model):
    "a thing, for model testing"

    def setup(self, length):
        a = self.a = VectorVariable(length, "a", "g/m")
        b = self.b = VectorVariable(length, "b", "m")
        c = self.c = Variable("c", "g", value=17 / 4.0)
        return [a >= c / b]


class Thing2(Model):
    "another thing for model testing"

    def setup(self):
        self.thing = Thing(2)
        return [self.thing, Model()]


class Box(Model):
    "simple box for model testing"

    h = Var("m", "height")
    w = Var("m", "width")
    d = Var("m", "depth")
    V = Var("m**3", "volume")

    def setup(self):
        return [self.V == self.h * self.w * self.d]


class BoxAreaBounds(Model):
    """for testing functionality of separate analysis models

    Lower Unbounded
    ---------------
    h, d, w
    """

    def setup(self, box):
        A_wall = Variable("A_{wall}", "m^2", "Upper limit, wall area", value=100)
        A_floor = Variable("A_{floor}", "m^2", "Upper limit, floor area", value=50)

        self.h, self.d, self.w = box.h, box.d, box.w

        return [
            2 * box.h * box.w + 2 * box.h * box.d <= A_wall,
            box.w * box.d <= A_floor,
        ]


class Sub(Model):
    "Submodel with mass, for testing"

    def setup(self):
        self.m = Variable("m", "lb", "mass")


class Widget(Model):
    "A model with two Sub models"

    def setup(self):
        m_tot = Variable("m_{tot}", "lb", "total mass")
        self.subA = Sub()
        self.subB = Sub()
        return [self.subA, self.subB, m_tot >= self.subA.m + self.subB.m]


class TestModelNoSolve:
    "model tests that don't require a solver"

    def test_subclass_without_setup_refuses_arguments(self):
        "A subclass with no setup() has nothing to pass arguments to, so it says so"
        x = Variable("x", "m")
        c = Variable("c", "m", value=1.0)

        class NoSetup(Model):
            pass

        with pytest.raises(TypeError, match="has no setup"):
            NoSetup(x, [x >= c])
        assert NoSetup().n_constraints == 0

    def test_modelname_added(self):
        t = Thing(2)
        for vk in t.vks:
            assert vk.lineage == (("Thing", 0),)

    def test_modelcontainmentprinting(self):
        t = Thing2()
        assert t.thing.c.key.models == ("Thing2", "Thing")
        assert isinstance(t.str_without(), str)
        assert isinstance(t.latex(), str)

    def test_no_naming_on_var_access(self):
        # make sure that analysis models don't add their names to
        # variables looked up from other models
        box = Box()
        area_bounds = BoxAreaBounds(box)
        M = Model(box.V, [box, area_bounds])
        for var in ("h", "w", "d"):
            assert len(M.varkeys.by_name(var)) == 1

    def test_anonymous_top_level_walks_children(self):
        """Model(cost, [sub1, sub2]) should detect and walk children."""
        box = Box()
        area_bounds = BoxAreaBounds(box)
        M = Model(box.V, [box, area_bounds])
        assert box in M.submodels
        assert area_bounds in M.submodels
        walked = list(M.walk())
        assert box in walked
        assert area_bounds in walked

    def test_duplicate_submodel_varnames(self):
        w = Widget()
        # w has two Sub models, both with their own variable m
        assert len(w.varkeys.by_name("m")) == 2
        # keys for both submodel m's should be in the parent model varkeys
        assert w.subA.m.key in w.varkeys
        assert w.subB.m.key in w.varkeys
        # keys of w.variables_byname("m") should match m.varkeys
        m_vbn_keys = w.varkeys.by_name("m")
        assert w.subA.m.key in m_vbn_keys
        assert w.subB.m.key in m_vbn_keys
        # dig a level deeper, into the keymap
        assert w.varkeys.keys(w.subA.m) == {w.subA.m.key}

    def test_posy_simplification(self):
        "issue 525"
        D = Variable("D")
        mi = Variable("m_i")
        V = Variable("V", value=1)
        m1 = Model(D + V, [V >= mi + 0.4, mi >= 0.1, D >= mi**2])
        m2 = Model(D + 1, [1 >= mi + 0.4, mi >= 0.1, D >= mi**2])
        gp1 = m1.gp()
        gp2 = m2.gp()
        assert gp1.data.A == gp2.data.A
        assert gp1.data.c == gp2.data.c

    def test_partial_sub_signomial(self):
        "Test SP partial x0 initialization"
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            m = Model(x, [x + y >= 1, y <= 0.5])
        gp = m.sp().gp(x0={x: 0.5})
        (first_gp_constr_posy_exp,) = gp.hmaps[1]  # first after cost
        assert first_gp_constr_posy_exp[x.key] == -1.0 / 3


class TestVar:
    """Tests for the Var class-level variable descriptor."""

    def test_basic_access(self):
        "Var descriptors create Variable instances accessible via self.W, self.S"

        class _Wing(Model):
            W = Var("-", "weight ratio")
            S = Var("-", "surface ratio")

            def setup(self):
                return [self.W >= self.S]

        wing = _Wing()
        assert hasattr(wing.W, "key")
        assert hasattr(wing.S, "key")
        assert wing.W.key.name == "W"
        assert wing.S.key.name == "S"

    def test_lineage(self):
        "Var variables carry the model's lineage"

        class _Component(Model):
            x = Var("-", "ratio")

        c = _Component()
        assert c.x.key.lineage == (("_Component", 0),)

    def test_default(self):
        "A Var's declared value fixes it, without being a substitution"

        class _Aero(Model):
            e = Var("-", "Oswald efficiency", value=0.9)
            x = Var("-", "ratio")

        m = _Aero()
        assert m.e.key not in m.substitutions
        assert fixed_values(m)[m.e.key] == pytest.approx(0.9)
        assert m.x.key not in fixed_values(m)

    def test_default_with_units_is_converted(self):
        "A value made with units() is kept and converted, not dropped"

        class _Leg(Model):
            d = Var("m", "distance", value=2 * units("km"))

        m = _Leg()
        assert fixed_values(m)[m.d.key] == pytest.approx(2000)

    def test_default_in_wrong_units_raises(self):
        class _Leg(Model):
            d = Var("m", "distance", value=2 * units("s"))

        with pytest.raises(DimensionalityError):
            _Leg()

    def test_subclass_inherits_var(self):
        "Child class inherits Var declarations from parent"

        class _Base(Model):
            W = Var("-", "weight ratio")

        class _Child(_Base):
            pass

        c = _Child()
        assert hasattr(c.W, "key")
        assert c.W.key.name == "W"

    def test_vectorize(self):
        "Var becomes a vector when model is instantiated inside Vectorize"

        class _Segment(Model):
            V = Var("-", "speed ratio")

        with Vectorize(4):
            seg = _Segment()
        assert seg.V.shape == (4,)

    def test_reserved_name_raises(self):
        "Declaring a Var with a reserved name raises an error at class definition"
        # Python 3.11 wraps __set_name__ exceptions in RuntimeError;
        # 3.12+ propagates directly
        with pytest.raises((ValueError, RuntimeError)):

            class _Bad(Model):
                cost = Var("-", "should raise")

    def test_underscore_prefix_raises(self):
        "Declaring a Var whose name starts with _var_ raises at class definition"
        # Python 3.11 wraps __set_name__ exceptions in RuntimeError;
        # 3.12+ propagates directly
        with pytest.raises((ValueError, RuntimeError)):

            class _Bad2(Model):
                _var_x = Var("-", "should raise")

    def test_class_descriptor_access(self):
        "Accessing Var on the class (not instance) returns the Var descriptor itself"

        class _M(Model):
            x = Var("-", "ratio")

        assert isinstance(_M.x, Var)


def test_vectorized_block_marker():
    """Vectorize stamps vectorized_block on models created inside its context."""

    class _VBLeaf(Model):
        def setup(self):
            x = Variable("x_vb")
            return [x >= 1]

    class _VBParent(Model):
        def setup(self):
            with Vectorize(5):
                leaf = _VBLeaf()
            y = Variable("y_vb")
            return [y >= 1, leaf]

    m = _VBParent()
    # Parent is NOT vectorized
    assert not m.vectorized_block
    # Child created inside Vectorize IS vectorized
    assert len(m.submodels) == 1
    child = m.submodels[0]
    assert child.vectorized_block


def test_n_free_and_n_constraints():
    """n_free and n_constraints return correct counts."""

    class _M(Model):
        def setup(self):
            x = Variable("x")
            y = Variable("y")
            return [x >= 1, y >= x, x * y <= 10]

    m = _M()
    assert m.n_free == 2
    assert m.n_constraints == 3

    m.substitutions.update({"x": 2})
    assert m.n_free == 1  # x is now fixed

    class _Nested(Model):
        def setup(self):
            a = Variable("a")
            child = _M()
            return [a >= 1, child]

    mn = _Nested()
    assert mn.n_free == 3  # a + x + y
    assert mn.n_constraints == 4  # a>=1 plus 3 from child


def test_n_free_with_unreferenced_constant():
    """n_free counts free variables when a constant appears in no constraint."""
    x = Variable("x", "m")
    rho = Variable("rho", "kg/m^3")
    m = Model(x, [x >= Variable("L", "m", value=2)], substitutions={rho: 1600})
    assert m.n_free == 1  # x; L and rho are both fixed


def test_percentages_read_as_percentages():
    """A percent sign reaches the user as one character.

    %% escapes a literal % for %-style formatting only; inside an f-string it
    is two characters, so these messages used to read "infeasible by 1e+02%%".
    """
    c = Variable("c_pct", value=2)
    with pytest.raises(PrimalInfeasible) as excinfo:
        Model(Variable("x_pct"), [c <= 1]).solve(verbosity=0)
    assert "infeasible by 100%" in str(excinfo.value)


def test_verbose_solve_percentages_read_as_percentages(capsys):
    "The timing breakdown a verbose solve prints is user-facing too."
    x = Variable("x_vrb")
    Model(x, [x >= 1]).solve(verbosity=3)
    printed = capsys.readouterr().out
    assert "Result packing took" in printed
    assert "%%" not in printed


_PRINT_SOLVER_INPUT = """
from gpkit.tests.conftest import load_example

for name in ("pipeline", "uav"):
    gp = load_example(name).gp()
    print([vk.ref for vk in gp.vars], list(gp.data.c))
    print(sorted(zip(gp.data.A.row, gp.data.A.col, gp.data.A.data)))
"""


def test_solver_input_independent_of_hash_seed():
    "One model gives one solver input, however the process hashes strings"
    outputs = {
        subprocess.run(
            [sys.executable, "-c", _PRINT_SOLVER_INPUT],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("0", "1")
    }
    assert len(outputs) == 1


def test_solver_kwargs_do_not_outlive_their_solve():
    "Options passed to one solve never become defaults for the next"
    x = Variable("x")
    before = copy.deepcopy(DEFAULT_SOLVER_KWARGS)
    Model(x, [x >= 1]).solve(solver="cvxopt", verbosity=0, use_leqs=False)
    assert DEFAULT_SOLVER_KWARGS == before


# ── Task 1: _cgroups from dict setup() ──────────────────────────────────────
