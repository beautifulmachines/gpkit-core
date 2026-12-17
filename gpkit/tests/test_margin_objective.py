"Tests for MarginObjective and MarginSolution"

import numpy as np
import pytest

from gpkit import (
    MarginObjective,
    Model,
    SignomialEquality,
    SignomialsEnabled,
    Variable,
    VectorVariable,
    exp_guess,
    ureg,
)
from gpkit.constraints.set import fixed_values

# ---------------------------------------------------------------------------
# Simple models used across multiple tests
# ---------------------------------------------------------------------------


class Spar(Model):
    """Spar mass: physics-based estimate plus a 20% growth allowance."""

    m: Variable

    def setup(self):
        rho = Variable("rho", "kg/m^3", "spar density", value=2700)
        t = Variable("t", "m", "spar wall thickness", value=0.005)
        area = Variable("A", "m^2", "spar wetted area", value=1.0)
        self.m = Variable("m", "kg", "spar mass", growth=0.20)
        self.cost = self.m
        return [self.m >= rho * t * area]


class WingBudget(Model):
    """Wing mass across two spars, under a fixed budget.

    Spars carry 20% component-level allowances; the wing applies an additional
    10% subsystem-level allowance on top of the spars' totals.  A MarginObjective
    tracks remaining headroom against the budget.
    """

    spar1: Spar
    spar2: Spar
    m: Variable

    def setup(self):
        self.spar1 = Spar()
        self.spar2 = Spar()
        self.m = Variable("m", "kg", "wing mass", growth=0.10)
        m_budget = Variable("m_budget", "kg", "mass budget", value=40.0)
        self.cost = MarginObjective("mass margin", m_budget, self.m)
        return [
            self.m >= self.spar1.m + self.spar2.m,
            self.m <= m_budget,
            self.spar1,
            self.spar2,
        ]


class SimpleMarginModel(Model):
    """B >= c * A_allow, margin = A_allow - B."""

    def setup(self):
        a = Variable("A_allow", "kg", "Allowable mass", value=100.0)
        b = Variable("B_mass", "kg", "System mass")
        c = Variable("c_frac", "", "Mass fraction", value=0.8)
        self.cost = MarginObjective("mass margin", a, b)
        return [b >= c * a]


class NegativeMarginModel(Model):
    """B >= c * A with c > 1, so the best margin A - B is negative."""

    def setup(self):
        a, b = Variable("A", "kg", value=100.0), Variable("B", "kg")
        c = Variable("c", "", value=1.25)
        self.cost = MarginObjective("margin", a, b)
        return [b >= c * a]


class PosynomialMarginModel(Model):
    """A - (x + y + k): x is a fraction of A, x*y at least k^2."""

    def setup(self):
        a = Variable("A", "kg", value=100.0)
        x, y = Variable("x", "kg"), Variable("y", "kg")
        k, f = Variable("k", "kg", value=10.0), Variable("f", "", value=0.3)
        self.cost = MarginObjective("margin", a, x + y + k)
        return [x >= f * a, x * y >= k**2]


class MonomialEqualityMarginModel(Model):
    """B == c * A_allow (equality), margin = A_allow - B."""

    def setup(self):
        a = Variable("A_allow", "kg", "Allowable mass", value=100.0)
        b = Variable("B_mass", "kg", "System mass")
        c = Variable("c_frac", "", "Mass fraction", value=0.8)
        self.cost = MarginObjective("mass margin", a, b)
        return [b == c * a]


class MovedThroughEqualityModel(Model):
    """W >= p + f*W moves f*W across; B == W carries it to the margin A - B."""

    def setup(self):
        a = Variable("A", "kg", value=100.0)
        b, w = Variable("B", "kg"), Variable("W", "kg")
        f, p = Variable("f", "", value=0.25), Variable("p", "kg", value=30.0)
        self.cost = MarginObjective("margin", a, b)
        return [w >= p + f * w, b == w]


class SignomialMarginModel(Model):
    "x + B >= c*A, with x capped: B = c*A - x_max, margin A - B"

    def setup(self):
        a, b = Variable("A", "kg", value=100.0), Variable("B", "kg")
        x, x_max = Variable("x", "kg"), Variable("x_max", "kg", value=30.0)
        c = Variable("c", "", value=0.8)
        self.cost = MarginObjective("margin", a, b)
        with SignomialsEnabled():
            return [x + b >= c * a, x <= x_max]


class SignomialEqualityMarginModel(Model):
    "x + B = c*A, with x capped: B = c*A - x_max, margin A - B"

    def setup(self):
        a, b = Variable("A", "kg", value=100.0), Variable("B", "kg")
        x, x_max = Variable("x", "kg"), Variable("x_max", "kg", value=30.0)
        c = Variable("c", "", value=0.8)
        self.cost = MarginObjective("margin", a, b)
        with SignomialsEnabled():
            return [SignomialEquality(x + b, c * a), x <= x_max]


class FunctionGuessMarginModel(Model):
    "k <= exp(B): B = ln k, margin A - B"

    def setup(self):
        a, b = Variable("A", "", value=5.0), Variable("B", "")
        k = Variable("k", "", value=2.0)
        self.cost = MarginObjective("margin", a, b)
        return [k <= exp_guess(b, 1)]


# ---------------------------------------------------------------------------
# Helper: solve with perturbed constant for finite-difference validation
# ---------------------------------------------------------------------------


def _solve(m):
    return m.solve(verbosity=0)


def _localsolve(m):
    return m.localsolve(verbosity=0, reltol=1e-12)


def _fd_margin_sens(model_cls, const_name, eps=0.005, solve=_solve):
    """Return finite-difference ∂(margin)/∂c for constant `const_name`."""
    c0 = None

    def margin_at(factor):
        nonlocal c0
        m = model_cls()
        fixed = fixed_values(m)
        for vk in fixed:
            if vk.name == const_name:
                c0 = float(fixed[vk])
                m.substitutions[vk] = fixed[vk] * factor
                break
        return solve(m).derived.value

    fd_log = (margin_at(1 + eps) - margin_at(1 - eps)) / (2 * eps)
    return fd_log / c0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_simple_margin_value():
    """A* = 100, B* = 80 → margin = 20 kg."""
    sol = SimpleMarginModel().solve(verbosity=0)
    assert sol.derived is not None
    assert abs(sol.derived.value - 20.0) < 1e-4
    assert abs(sol.derived.plus_value - 100.0) < 1e-4
    assert abs(sol.derived.minus_value - 80.0) < 1e-4


def test_simple_margin_sensitivities_analytical():
    """Analytical check of ∂margin/∂c for SimpleMarginModel.

    B* = c_frac * A_allow = 80, margin = A_allow - B* = 20.
    ∂(margin)/∂A_allow: log-sens = +20 kg, divided by A_allow=100 kg → +0.2.
    ∂(margin)/∂c_frac:  log-sens = -80 kg, divided by c_frac=0.8 → -100 kg.
    """
    sol = SimpleMarginModel().solve(verbosity=0)
    senss = {vk.name: v for vk, v in sol.derived.sensitivities.items()}
    assert abs(senss["A_allow"] - 0.2) < 1e-6
    assert abs(senss["c_frac"] - (-100.0)) < 1e-4


def test_simple_margin_sensitivities_fd():
    """Finite-difference cross-check for SimpleMarginModel."""
    sol = SimpleMarginModel().solve(verbosity=0)
    for vk, sens in sol.derived.sensitivities.items():
        fd = _fd_margin_sens(SimpleMarginModel, vk.name)
        assert abs(sens - fd) / max(abs(sens), 1e-10) < 1e-3, (
            f"FD check failed for {vk.name}: computed={sens:.4g}, fd={fd:.4g}"
        )


def test_a_negative_margin():
    "B* = 1.25 A, so the margin is -25 kg; it solves as any other."
    derived = NegativeMarginModel().solve(verbosity=0).derived
    assert derived.value == pytest.approx(-25)
    senss = {vk.name: s for vk, s in derived.sensitivities.items()}
    assert senss == pytest.approx({"A": -0.25, "c": -100})


def test_b_converts_to_a_units():
    "B in grams is rescaled to A's kilograms, so the margin reads 100 - 80 kg."

    class Grams(Model):
        "A [kg] - B [g]"

        def setup(self):
            a, b = Variable("A", "kg", value=100.0), Variable("B", "g")
            self.cost = MarginObjective("margin", a, b)
            return [b >= 0.8 * a]

    derived = Grams().solve(verbosity=0).derived
    assert (derived.value, derived.units) == (pytest.approx(20), "kg")


def test_a_free_a_is_refused():
    "With A free, maximizing A - B isn't minimizing B."

    class Free(Model):
        "A has no value"

        def setup(self):
            a, b = Variable("A", "kg"), Variable("B", "kg")
            self.cost = MarginObjective("margin", a, b)
            return [b >= 0.8 * a, a <= 100 * b]

    with pytest.raises(ValueError, match="A is free"):
        Free().solve(verbosity=0)
    m = Free()
    (a,) = (vk for vk in m.vks if vk.name == "A")
    sol = m.solve(verbosity=0, constants={a: 100.0})  # fixed where it's solved
    assert sol.derived.value == pytest.approx(20)


def test_a_computed_a():
    "A = 2k, so the margin 0.2 A is 0.4 k: A's own term reaches k."

    class Computed(Model):
        "A computed from k"

        def setup(self):
            k = Variable("k", "kg", value=50.0)
            a = Variable("A", "kg", value=lambda c: 2 * c[k] * ureg.kg)
            b = Variable("B", "kg")
            self.cost = MarginObjective("margin", a, b)
            return [b >= 0.8 * a]

    senss = Computed().solve(verbosity=0).derived.sensitivities
    assert {vk.name: s for vk, s in senss.items()} == pytest.approx({"k": 0.4})


def test_no_margin_objective():
    """Models without margin_objective have sol.derived is None."""

    class Plain(Model):
        """Minimal model with no margin_objective."""

        def setup(self):
            x = Variable("x")
            self.cost = x
            return [x >= 1]

    sol = Plain().solve(verbosity=0)
    assert sol.derived is None


def test_growth_allowance_with_margin():
    """WingBudget (with MarginObjective) solves and has valid derived."""
    model = WingBudget()
    sol = model.solve(verbosity=0)
    assert sol.derived is not None
    assert sol.derived.name == "mass margin"
    assert sol.derived.value > 0  # margin = budget - mass > 0


def test_growth_allowance_margin_fd():
    """Finite-difference cross-check for WingBudget margin sensitivities."""

    def stable_key(vk):
        "Instance-stable identifier: strip root model instance counter."
        return (vk.name, vk.lineage[1:])

    def margin_at_factor(src_vk, factor):
        key = stable_key(src_vk)
        m = WingBudget()
        fixed = fixed_values(m)
        for vk in fixed:
            if stable_key(vk) == key:
                m.substitutions[vk] = fixed[vk] * factor
                break
        return m.solve(verbosity=0).derived.value

    def c0_for(src_vk):
        key = stable_key(src_vk)
        fixed = fixed_values(WingBudget())
        for vk in fixed:
            if stable_key(vk) == key:
                return float(fixed[vk])
        return 1.0

    sol = WingBudget().solve(verbosity=0)
    eps = 0.005
    for vk, sens in sol.derived.sensitivities.items():
        c0 = c0_for(vk)
        fd_log = (margin_at_factor(vk, 1 + eps) - margin_at_factor(vk, 1 - eps)) / (
            2 * eps
        )
        fd = fd_log / c0
        assert abs(sens - fd) / max(abs(sens), 1e-10) < 1e-2, (
            f"FD check failed for {vk.name} ({vk.ref}): computed={sens:.4g}, fd={fd:.4g}"
        )


def test_a_zero_allowance_sensitivity_is_unknown():
    """At f = 0 the allowance terms drop, so its derivative is unknown, not 0."""
    model = WingBudget()
    fraction = model.m.key.growth_fraction
    model.substitutions[fraction] = 0
    derived = model.solve(verbosity=0).derived
    assert np.isnan(derived.sensitivities[fraction])
    assert derived.to_ir()["sensitivities"][fraction.ref] is None
    last = derived.table().splitlines()[-1]
    assert "f_growth_m" in last
    assert last.endswith("unknown")


def test_its_two_sides_share_units():
    "A margin subtracts B from A, so B must convert to A's units."
    with pytest.raises(ValueError, match="doesn't share A's units"):
        MarginObjective("m", Variable("A", "kg"), Variable("B", "s"))


def test_a_is_one_value():
    "An element is one value; a whole vector isn't."
    a = VectorVariable(2, "A", "kg")
    MarginObjective("m", a[0], Variable("B", "kg"))
    with pytest.raises(ValueError, match="A is a whole vector"):
        MarginObjective("m", a, Variable("B", "kg"))


def test_to_ir_no_margin_objective():
    """to_ir() has no margin_objective key for plain models."""

    class Plain(Model):
        """Minimal model with no margin_objective."""

        def setup(self):
            x = Variable("x")
            self.cost = x
            return [x >= 1]

    ir = Plain().to_ir()
    assert "margin_objective" not in ir


def test_margin_solution_table():
    """MarginSolution.table() returns a non-empty string."""
    sol = SimpleMarginModel().solve(verbosity=0)
    table = sol.derived.table()
    assert isinstance(table, str)
    assert "mass margin" in table
    assert "A_allow" in table or "c_frac" in table


def test_margin_objective_in_ir():
    """to_ir() names A by ref; B is the cost."""
    model = SimpleMarginModel()
    assert model.to_ir()["margin_objective"] == {
        "name": "mass margin",
        "plus_var": model.margin_objective.plus_var.ref,
    }
    assert [vk.name for vk in model.cost.vks] == ["B_mass"]


def test_monomial_equality_margin_fd():
    """FD cross-check for a margin model whose binding constraint is a
    MonomialEquality."""
    sol = MonomialEqualityMarginModel().solve(verbosity=0)
    assert sol.derived is not None
    assert abs(sol.derived.value - 20.0) < 1e-4
    for vk, sens in sol.derived.sensitivities.items():
        fd = _fd_margin_sens(MonomialEqualityMarginModel, vk.name)
        assert abs(sens - fd) / max(abs(sens), 1e-10) < 1e-3, (
            f"FD check failed for {vk.name}: computed={sens:.4g}, fd={fd:.4g}"
        )


@pytest.mark.parametrize(
    ("model_cls", "solve"),
    [
        (NegativeMarginModel, _solve),
        (PosynomialMarginModel, _solve),
        (MovedThroughEqualityModel, _solve),
        (SignomialMarginModel, _localsolve),
        (SignomialEqualityMarginModel, _localsolve),
        (FunctionGuessMarginModel, _localsolve),
    ],
)
def test_margin_fd(model_cls, solve):
    """Margin sensitivities match finite differences: a negative margin, a
    posynomial B, a constant moved across sides, a signomial's split, a local
    approximation."""
    derived = solve(model_cls()).derived
    assert derived.sensitivities
    for vk, sens in derived.sensitivities.items():
        fd = _fd_margin_sens(model_cls, vk.name, solve=solve)
        assert sens == pytest.approx(fd, rel=1e-4), vk.name
