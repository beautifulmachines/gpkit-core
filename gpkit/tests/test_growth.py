"""Growth allowances: declared on a variable, grown where it stands alone on
the greater side of an inequality."""

import pickle

import pytest

from gpkit import (
    Model,
    SignomialEquality,
    SignomialsEnabled,
    Var,
    Variable,
    VarKey,
    VectorVariable,
    guess,
)
from gpkit.constraints.relax import ConstantsRelaxed, ConstraintsRelaxed
from gpkit.exceptions import DuplicatePath
from gpkit.toml import apply_subs


def kg(sol, var):
    "var's value in sol, in kg."
    return sol[var].to("kg").magnitude


class Wing(Model):
    "Test fixture: wing mass over an estimate, with a 25% growth allowance."

    m = Var("kg", "wing mass", growth=0.25)

    def setup(self):
        e = Variable("e", "kg", "estimate", value=100)
        self.cost = self.m
        return [self.m >= e]


class TestDeclaration:
    "growth is part of a variable's declaration."

    def test_survives_pickle(self):
        vk = VarKey("m", units="kg", growth=0.25)
        restored = pickle.loads(pickle.dumps(vk))
        assert restored.growth == 0.25
        fraction = pickle.loads(pickle.dumps(vk.growth_fraction))
        assert fraction.growth_of == vk

    def test_is_not_identity(self):
        a = VarKey("m", units="kg", growth=0.25)
        b = VarKey("m", units="kg", growth=0.30)
        assert a == b
        assert hash(a) == hash(b)
        assert a.ref == "m"

    def test_fraction_is_fixed_at_the_declared_value(self):
        fraction = Variable("m", "kg", growth=0.25).key.growth_fraction
        assert fraction.name == "f_growth_m"
        assert fraction.value == 0.25
        assert fraction.units is None

    def test_fraction_is_one_of_its_models_variables(self):
        wing = Wing()
        assert wing.m.key.growth_fraction in wing.own_varkeys
        apply_subs(wing, {"Wing": {"f_growth_m": 0.5}})
        assert kg(wing.solve(verbosity=0), wing.m) == pytest.approx(150)

    def test_a_variable_at_the_fractions_path_is_refused(self):
        class Clash(Model):
            "Test fixture: a variable named as m's fraction."

            def setup(self):
                m = Variable("m", "kg", growth=0.25)
                f = Variable("f_growth_m", value=0.1)
                self.cost = m
                return [m >= f * Variable("e", "kg", value=1)]

        with pytest.raises(DuplicatePath, match="fraction of"):
            Clash()


class TestGrown:
    "A growth variable alone on the greater side grows what bounds it."

    def test_grows_by_its_fraction(self):
        wing = Wing()
        assert kg(wing.solve(verbosity=0), wing.m) == pytest.approx(125)

    def test_prints_the_allowance(self):
        m = Variable("m", "kg", growth=0.25)
        a, b = Variable("a", "kg"), Variable("b", "kg")
        assert str(m >= a + b) == "m ≥ (a + b)⋅(1 + f_growth_m)"

    def test_either_direction(self):
        m = Variable("m", "kg", growth=0.25)
        e = Variable("e", "kg", value=100)
        assert kg(Model(m, [e <= m]).solve(verbosity=0), m) == pytest.approx(125)

    def test_zero_fraction_solves(self):
        m = Variable("m", "kg", growth=0)
        e = Variable("e", "kg", value=100)
        assert kg(Model(m, [m >= e]).solve(verbosity=0), m) == pytest.approx(100)

    def test_zero_substitution_solves(self):
        wing = Wing()
        wing.substitutions[wing.m.key.growth_fraction] = 0
        assert kg(wing.solve(verbosity=0), wing.m) == pytest.approx(100)

    def test_vector_shares_a_scalar_fraction(self):
        m = VectorVariable(3, "m", "kg", growth=0.25)
        e = VectorVariable(3, "e", "kg", value=[10, 20, 30])
        sol = Model(m.sum(), [m >= e]).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx([12.5, 25, 37.5], rel=1e-4)
        assert {e.key.growth_fraction for e in m} == {m.key.growth_fraction}

    def test_capability_knockdown(self):
        "A knockdown is growth on the capability: I_geom must exceed I_req by f."
        I_geom = Variable("I_geom", "m^4", growth=0.031)
        I_req = Variable("I_req", "m^4", value=2e-6)
        sol = Model(I_geom, [I_geom >= I_req]).solve(verbosity=0)
        assert sol[I_geom].magnitude == pytest.approx(2e-6 * 1.031)

    def test_each_lower_bound_is_grown(self):
        m = Variable("m", "kg", growth=0.25)
        a = Variable("a", "kg", value=100)
        b = Variable("b", "kg", value=80)
        sol = Model(m, [m >= a, m >= b]).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx(125)

    def test_signomial_less_side(self):
        m = Variable("m", "kg", growth=0.25)
        a = Variable("a", "kg", value=100)
        b = Variable("b", "kg")
        cap = Variable("cap", "kg", value=20)
        with SignomialsEnabled():
            constraint = m >= a - b
        sol = Model(m, [constraint, b <= cap]).localsolve(verbosity=0)
        assert kg(sol, m) == pytest.approx(100, rel=1e-4)

    def test_a_guess_holding_it_alone(self):
        m = Variable("m", "kg", growth=0.25)
        e = Variable("e", "kg", value=100)
        sol = Model(m, [guess({m: 1}) >= e]).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx(125, rel=1e-4)


class TestPlain:
    "Everywhere else, a growth variable means its total."

    def test_less_side(self):
        m = Variable("m", "kg", growth=0.25)
        e = Variable("e", "kg", value=100)
        total = Variable("total", "kg")
        sol = Model(total, [m >= e, total >= m]).solve(verbosity=0)
        assert kg(sol, total) == pytest.approx(125)

    def test_never_grown(self):
        m = Variable("m", "kg", growth=0.25)
        cap = Variable("cap", "kg", value=100)
        sol = Model(1 / m, [m <= cap]).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx(100)


class TestRefused:
    "Any other form of growth variable on a greater side is refused."

    @pytest.mark.parametrize(
        "greater",
        [
            lambda m, _: 2 * m,
            lambda m, s: m**2 / s,
            lambda m, s: m * s,
            lambda m, s: m / s,
        ],
    )
    def test_other_forms(self, greater):
        m = Variable("m", "kg", growth=0.25)
        s = Variable("s", "kg")
        with pytest.raises(TypeError, match="m declares growth"):
            _ = greater(m, s) >= s

    def test_monomial_equality(self):
        m = Variable("m", "kg", growth=0.25)
        with pytest.raises(TypeError, match="m declares growth"):
            Model(m, [m == Variable("e", "kg")])

    def test_vector_equality(self):
        m = VectorVariable(2, "m", "kg", growth=0.25)
        with pytest.raises(TypeError, match="m.* declares growth"):
            Model(m.sum(), [m == VectorVariable(2, "e", "kg")])

    def test_signomial_equality(self):
        m = Variable("m", "kg", growth=0.25)
        a, b = Variable("a", "kg"), Variable("b", "kg")
        with SignomialsEnabled(), pytest.raises(TypeError, match="m declares growth"):
            SignomialEquality(m, a + b)

    def test_a_guess_holding_it_with_another_term(self):
        m = Variable("m", "kg", growth=0.25)
        a, e = Variable("a", "kg"), Variable("e", "kg")
        with pytest.raises(TypeError, match="m declares growth"):
            _ = guess({m: 0.5, a: 0.5}) >= e

    def test_comparing_it_isnt_a_constraint(self):
        "== also compares, as list membership does: refused only in a model"
        m, a = Variable("m", "kg", growth=0.25), Variable("a", "kg")
        assert m in [a, m]
        assert [a, m].index(m) == 1


class TestRelaxed:
    "Relaxing a grown constraint keeps its allowance and doesn't refuse it."

    def test_constraints_relaxed(self):
        m = Variable("m", "kg", growth=0.25)
        e = Variable("e", "kg", value=100)
        cap = Variable("cap", "kg", value=100)
        relaxed = ConstraintsRelaxed([m >= e, m <= cap])
        sol = Model(relaxed.relaxvars.prod(), relaxed).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx(125**0.5 * 100**0.5, rel=1e-3)

    def test_a_fixed_growth_variable_freed(self):
        m = Variable("m", "kg", growth=0.25, value=100)
        e = Variable("e", "kg", value=100)
        relaxed = ConstantsRelaxed([m >= e], include_only=["m"])
        sol = Model(relaxed.relaxvars.prod(), relaxed).solve(verbosity=0)
        assert kg(sol, m) == pytest.approx(125, rel=1e-3)
