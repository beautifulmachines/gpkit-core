"""Tests for Monomial, Posynomial, and Signomial classes"""

import sys

import numpy as np
import pytest

import gpkit
from gpkit import (
    Model,
    Monomial,
    NomialArray,
    Posynomial,
    Signomial,
    SignomialsEnabled,
    Variable,
    VarKey,
    VectorVariable,
    units,
)
from gpkit.display.render import LATEX, TEXT, render
from gpkit.exceptions import DuplicatePath, InvalidPosynomial
from gpkit.nomials import NomialMap


class TestMonomial:
    """TestCase for the Monomial class"""

    def test_init(self):
        "Test multiple ways to create a Monomial"
        m = Monomial({"x": 2, "y": -1}, 5)
        m2 = Monomial({"x": 2, "y": -1}, 5)
        x, y = VarKey("x"), VarKey("y")
        assert m.exp == {x: 2, y: -1}
        assert m.c == 5
        assert m == m2

        # default c and a
        v = Variable("x")
        x = v.key
        assert v.exp == {x: 1}
        assert v.c == 1

        # single (string) var with non-default c
        v = 0.1 * Variable("tau")
        tau = VarKey("tau")
        assert v.exp == {tau: 1}
        assert v.c == 0.1

        # variable names not compatible with python namespaces
        crazy_varstr = "what the !!!/$**?"
        m = Monomial({"x": 1, crazy_varstr: 0.5}, 25)
        crazy_varkey = VarKey(crazy_varstr)
        assert crazy_varkey in m.exp

        # non-positive c raises
        with pytest.raises(InvalidPosynomial):
            Monomial(-2)
        with pytest.raises(InvalidPosynomial):
            Monomial(-1)
        with pytest.raises(InvalidPosynomial):
            Monomial(0)
        with pytest.raises(InvalidPosynomial):
            Monomial(0.0)

        v = Variable("v")
        vel = Variable("v")
        assert v == vel

        # test label kwarg
        x = Variable("x", label="dummy variable")
        assert next(iter(x.exp)).label == "dummy variable"
        _ = hash(m)
        _ = hash(x)
        _ = hash(Monomial(x))

    def test_repr(self):
        "Simple tests for __repr__, which prints more than str"
        x = Variable("x")
        y = Variable("y")
        m = 5 * x**2 / y
        r = repr(m)
        assert isinstance(r, str)
        if sys.platform[:3] != "win":
            assert r == "gpkit.Monomial(5⋅x²/y)"

    def test_pow_ast_exponent(self):
        "Signomial.__pow__ should record the correct exponent in the AST"
        x = Variable("x")
        p = x**3 + x + 5
        p2_str = str(p**2)
        assert "^0" not in p2_str
        if sys.platform[:3] != "win":
            assert "\u00b2" in p2_str  # Unicode superscript ²
            assert p2_str == "(x\u00b3 + x + 5)\u00b2"

    def test_pow_ast_exponent_rounds_like_base(self):
        """A pow's exponent should round for display, same as its base does.

        Real-world exponents come from curve fits and carry 15+ significant
        digits (e.g. from a CSV-loaded regression coefficient); last-ULP
        differences between environments (numpy/pandas versions) shouldn't
        leak into human-facing constraint strings.
        """
        x = Variable("x")
        s = str(x**2.7130075007872931)
        assert s == "x^2.713"

    def test_latex(self):
        "Test latex string creation"
        x = Variable("x")
        m = render(Monomial({"x": 2, "y": -1}, 5), LATEX)
        assert isinstance(m, str)
        assert render(5 * x, LATEX) == "5 x"

    def test_latex_unit_constant_no_spurious_one(self):
        "Unit-only constants (e.g. 4*m^2 / L) must not leave '1' artifacts"
        length = Variable("L", "m", "length")
        expr = 4 * gpkit.units.m**2 / length
        latex = render(expr, LATEX, ("units",))
        assert "1" not in latex  # no spurious coefficient
        assert r"\mathrm" in latex  # units shown on the constant factor
        assert "4" in latex
        assert "L" in latex

    def test_latex_constant_with_units_in_constraint(self):
        """Constants with units must show units in constraint LaTeX,
        even when variables suppress theirs"""
        x = Variable("x", "m")
        c = x >= 4 * gpkit.units("m")
        # a report passes excluded=("units",) to suppress units on variables,
        # but bare constants like 4 [m] are dimensionally meaningless without units
        latex = render(c, LATEX, ("units",))
        assert r"\mathrm" in latex  # units rendered on the constant
        assert "4" in latex

    def test_str_whole_side_unit_literal(self):
        "A bare unit literal is the whole side; it cannot render as nothing (#332)."
        r = Variable("r", "m")
        rendered = str(r >= 1 * units("m"))
        assert not rendered.rstrip().endswith("≥")
        assert "m" in rendered.split("≥")[1]

    def test_str_unit_literal_divisor_survives(self):
        """`(P/P_ref)**0.803` must keep P_ref, which carries a x1000 conversion.

        Dividing a kW variable by a bare 1 W constant, dropping the constant
        shows a constraint wrong by 1000**0.803.
        """
        power = Variable("P", "kW")
        weight = Variable("W", "N")
        coeff = Variable("k", "N", value=1)
        c = weight >= (power / (1 * units("W"))) ** 0.803 * coeff
        assert "W]" in str(c) or "W)" in str(c)  # the unit literal is shown

    def test_str_unit_literal_term_survives(self):
        "A unit-only term in a posynomial cannot vanish from the sum."
        y = Variable("y", "m^2")
        x = Variable("x", "m")
        rendered = str(y >= (x / 2) ** -0.5 * units.m**2.5 + 1 * units.m**2)
        assert not rendered.rstrip().endswith("+")

    def test_str_standalone_unit_literal_keeps_its_coefficient(self):
        "The AST renders nothing here, so the hmap form is the faithful one."
        assert str(1 * units("m")).strip() == "1 [m]"

    def test_str_units_are_not_doubled(self):
        "The nomial appends one suffix, so the inner UnitsNode must not repeat it."
        assert str(2 * units("m")).count("[m]") == 1

    @pytest.mark.parametrize("excluded", [(), ("units",)])
    def test_str_and_latex_agree_on_showing_a_unit_literal(self, excluded):
        """Whatever one renderer shows of a unit literal, the other shows too.

        #332 happened because latex was taught that a constant's units are not a
        variable annotation and str was not, so str silently dropped the factor.
        A renderer may choose its own tokens, never whether the math appears.
        """
        x = Variable("x", "m")
        power = Variable("P", "kW")
        weight = Variable("W", "N")
        coeff = Variable("k", "N", value=1)
        cases = [
            x >= 4 * gpkit.units("m"),
            x >= 1 * gpkit.units("m"),
            # a kW variable over a bare 1 W constant
            weight >= (power / (1 * gpkit.units("W"))) ** 0.803 * coeff,
        ]
        for c in cases:
            shown_str = "[" in render(c, TEXT, excluded)
            shown_latex = r"\mathrm" in render(c, LATEX, excluded)
            assert shown_str == shown_latex, render(c, TEXT, excluded)

    def test_latex_mixed_expr_constant_units_shown(self):
        """In expressions mixing a unit-bearing constant with variables,
        the constant's units must appear even with excluded=('units',)"""
        wing_area = Variable("S", "m^2", "wing area")
        wingspan = Variable("L", "m", "wingspan")
        c = wing_area >= 4 * gpkit.units("m") * wingspan
        latex = render(c, LATEX, ("units",))
        assert r"\mathrm" in latex  # constant's units appear
        assert "4" in latex
        assert "L" in latex  # variable name present

    def test_str_with_units(self):
        "Make sure __str__() works when units are involved"
        S = Variable("S", "m^2")
        rho = Variable("rho", "kg/m^3")
        x = rho * S
        xstr = render(x, TEXT)
        assert isinstance(xstr, str)
        assert "S" in xstr and "rho" in xstr

    def test_add(self):
        x = Variable("x")
        y = Variable("y", "ft")
        with pytest.raises(gpkit.DimensionalityError):
            _ = x + y

    def test_eq_ne(self):
        "Test equality and inequality comparators"
        # simple one
        x = Variable("x")
        y = Variable("y")
        assert x != y
        assert not x == y

        xx = Variable("x")
        assert x == xx
        assert not x != xx

        assert x == x  # noqa: PLR0124
        assert not x != x  # noqa: PLR0124

        m = Monomial({}, 1)
        assert m == 1
        assert m == Monomial({})

        # several vars
        m1 = Monomial({"a": 3, "b": 2, "c": 1}, 5)
        m2 = Monomial({"a": 3, "b": 2, "c": 1}, 5)
        m3 = Monomial({"a": 3, "b": 2, "c": 1}, 6)
        m4 = Monomial({"a": 3, "b": 2}, 5)
        assert m1 == m2
        assert m1 != m3
        assert m1 != m4

        # numeric
        assert Monomial(3) == 3
        assert Monomial(3) == Monomial(3)
        assert Monomial(3) != 2
        assert Variable("x") != 3
        assert Monomial(3) != Variable("x")

    def test_div(self):
        "Test Monomial division"
        x = Variable("x")
        y = Variable("y")
        z = Variable("z")
        t = Variable("t")
        a = 36 * x / y
        # sanity check
        assert a == Monomial({"x": 1, "y": -1}, 36)
        # divide by scalar
        assert a / 9 == 4 * x / y
        # divide by Monomial
        b = a / z
        assert b == 36 * x / y / z
        # make sure x unchanged
        assert a == Monomial({"x": 1, "y": -1}, 36)
        # mixed new and old vars
        c = a / (0.5 * t**2 / x)
        assert c == Monomial({"x": 2, "y": -1, "t": -2}, 72)

    def test_mul(self):
        "Test monomial multiplication"
        x = Monomial({"x": 1, "y": -1}, 4)
        # test integer division
        assert x / 5 == Monomial({"x": 1, "y": -1}, 0.8)
        # divide by scalar
        assert x * 9 == Monomial({"x": 1, "y": -1}, 36)
        # divide by Monomial
        y = x * Variable("z")
        assert y == Monomial({"x": 1, "y": -1, "z": 1}, 4)
        # make sure x unchanged
        assert x == Monomial({"x": 1, "y": -1}, 4)
        # mixed new and old vars
        z = x * Monomial({"x": -1, "t": 2}, 0.5)
        assert z == Monomial({"x": 0, "y": -1, "t": 2}, 2)

        x0 = Variable("x0")
        assert 0.0 == 0.0 * x0
        x1 = Variable("x1")
        n_hat = [1, 0]
        p = n_hat[0] * x0 + n_hat[1] * x1
        assert p == x0

        assert (x + 1) != (x + 1) * gpkit.units("m")

    def test_pow(self):
        "Test Monomial exponentiation"
        x = Monomial({"x": 1, "y": -1}, 4)
        assert x == Monomial({"x": 1, "y": -1}, 4)
        # identity
        assert x / x == Monomial({}, 1)
        # square
        assert x * x == x**2
        # divide
        y = Monomial({"x": 2, "y": 3}, 5)
        assert x / y == x * y**-1
        # make sure x unchanged
        assert x == Monomial({"x": 1, "y": -1}, 4)

    def test_numerical_precision(self):
        "not sure what to test here, placeholder for now"
        c1, c2 = 1 / 700, 123e8
        m1 = Monomial({"x": 2, "y": 1}, c1)
        m2 = Monomial({"y": -1, "z": 3 / 2}, c2)
        assert np.log((m1**4 * m2**3).c) == 4 * np.log(c1) + 3 * np.log(c2)

    def test_units(self):
        "make sure multiplication with units works (issue 492)"
        # have had issues where Quantity.__mul__ causes wrong return type
        m = 1.2 * gpkit.units.ft * Variable("x", "m") ** 2
        assert isinstance(m, Monomial)
        if m.units:
            assert m.units == 1 * gpkit.ureg.ft * gpkit.ureg.m**2
        # also multiply at the end, though this has not been a problem
        m = 0.5 * Variable("x", "m") ** 2 * gpkit.units.kg
        assert isinstance(m, Monomial)
        if m.units:
            assert m.units == 1 * gpkit.ureg.kg * gpkit.ureg.m**2
        # and with vectors...
        v = 0.5 * VectorVariable(3, "x", "m") ** 2 * gpkit.units.kg
        assert isinstance(v, NomialArray)
        assert v[0].units == 1 * gpkit.ureg.kg * gpkit.ureg.m**2
        v = 0.5 * gpkit.units.kg * VectorVariable(3, "x", "m") ** 2
        assert isinstance(v, NomialArray)
        assert v[0].units == 1 * gpkit.ureg.kg * gpkit.ureg.m**2


class TestSignomial:
    """TestCase for the Signomial class"""

    def test_init(self):
        "Test Signomial construction"
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            if sys.platform[:3] != "win":
                assert str(1 - x - y**2 - 1) == "1 - x - y² - 1"
            assert render(1 - x / y**2, LATEX) == "1 - \\frac{x}{y^{2}}"
            _ = hash(1 - x / y**2)
        with pytest.raises(TypeError):
            _ = x - y

    def test_negation_raises_without_signomials(self):
        "Negating fails at the minus sign rather than returning NotImplemented"
        x = Variable("x")
        v = VectorVariable(3, "v")
        with pytest.raises(TypeError, match="other side of the constraint"):
            _ = -x
        with pytest.raises(TypeError, match="other side of the constraint"):
            _ = -v

    def test_chop(self):
        "Test Signomial deconstruction"
        x = Variable("x")
        y = Variable("y")
        with SignomialsEnabled():
            c = x + 5 * y**2 - 0.2 * x * y**0.78
            monomials = c.chop()
        with pytest.raises(InvalidPosynomial):
            c.chop()
        with SignomialsEnabled():
            assert -0.2 * x * y**0.78 in monomials

    def test_mult(self):
        "Test Signomial multiplication"
        x = Variable("x")
        with SignomialsEnabled():
            assert (x + 1) * (x - 1) == x**2 - 1

    def test_eq_ne(self):
        "Test Signomial equality and inequality operators"
        x = Variable("x")
        with SignomialsEnabled():
            assert x - x**2 == -(x**2) + x
            assert -x != x
            # numeric
            assert Signomial(0) == 0
            assert Signomial(0) != 1
            assert Signomial(-3) == -3
            assert Signomial(-3) != 3


class TestPi:
    """Tests for gpkit.pi"""

    def test_pi_is_not_variable(self):
        assert not isinstance(gpkit.pi, gpkit.Variable)
        assert not hasattr(gpkit.pi, "key")

    def test_pi_str(self):
        s = render(gpkit.pi, TEXT)
        assert s in ("π", "PI")  # platform-dependent

    def test_pi_latex(self):
        assert render(gpkit.pi, LATEX) == r"\pi"

    def test_pi_value(self):
        assert float(gpkit.pi.c) == pytest.approx(np.pi)

    def test_pi_in_expression(self):
        r = Variable("r")
        expr = gpkit.pi * r**2
        assert isinstance(expr, Monomial)
        assert float(expr.c) == pytest.approx(np.pi)

    def test_pi_expression_latex(self):
        r = Variable("r")
        latex = render(gpkit.pi * r**2, LATEX, ["units"])
        assert r"\pi" in latex

    def test_pi_model_solves_correctly(self):
        r = Variable("r", "m")
        A = Variable("A", "m^2")
        m = Model(A, [A >= gpkit.pi * r**2, r >= 1 * units("m"), r <= 1 * units("m")])
        sol = m.solve(verbosity=0)
        assert sol[A] / A.units == pytest.approx(np.pi, rel=1e-4)


class TestTo:
    "The same quantity in other units"

    def test_it_is_still_written_as_it_was(self):
        a, b = Variable("a", "in"), Variable("b", "ft")
        area = (a * b).to("ft^2")
        assert area.hmap[area.exps[0]] == pytest.approx(1 / 12)
        assert area.ast == (a * b).ast
        assert render(a.to("ft"), TEXT) == "a [ft]"

    def test_a_ratio_made_dimensionless_adds_to_a_number(self):
        a, b = Variable("a", "in"), Variable("b", "ft")
        total = 1 + (a / b).to("dimensionless")
        assert sorted(total.hmap.values()) == pytest.approx([1 / 12, 1])

    def test_an_array(self):
        "Its zeros, which have no units, stay zero."
        x = Variable("x", "ft") * np.array([0, 1])
        assert x.to("in")[0] == 0
        assert x.to("in")[1].hmap.units == gpkit.units.inch.units


class TestPosynomial:
    """TestCase for the Posynomial class"""

    def test_init(self):
        "Test Posynomial construction"
        x = Variable("x")
        y = Variable("y")
        ms = [
            Monomial({"x": 1, "y": 2}, 3.14),
            0.5 * Variable("y"),
            Monomial({"x": 3, "y": 1}, 6),
            Monomial(2),
        ]
        exps, cs = [], []
        for m in ms:
            cs += m.cs.tolist()
            exps += m.exps
        hmap = NomialMap(zip(exps, cs))
        hmap.units_of_product(None)
        p = Posynomial(hmap)
        # check arithmetic
        p2 = 3.14 * x * y**2 + y / 2 + x**3 * 6 * y + 2
        assert p == p2
        assert p == sum(ms)
        _ = hash(p2)

        exp1 = Monomial({"m": 1, "v": 2}).exp
        exp2 = Monomial({"m": 1, "g": 1, "h": 1}).exp
        hmap = NomialMap({exp1: 0.5, exp2: 1})
        hmap.units_of_product(None)
        p = Posynomial(hmap)
        m, g, h, v = (VarKey(s) for s in ("m", "g", "h", "v"))
        assert all(isinstance(x, float) for x in p.cs)
        assert len(p.exps) == 2
        assert set(p.vks) == {m, g, h, v}

    def test_eq(self):
        """Test Posynomial __eq__"""
        x = Variable("x")
        y = Variable("y")
        assert (1 + x) == (1 + x)
        assert not (1 + x) == 2 * (1 + x)
        assert not (1 + x) == 0.5 * (1 + x)
        assert not (1 + x) == (1 + y)
        x = Variable("x", value=3)
        y = Variable("y", value=2)
        assert (1 + x**2).value == (4 + y + y**2).value

    def test_eq_units(self):
        p1 = Variable("x") + Variable("y")
        p2 = Variable("x") + Variable("y")
        p1u = Variable("x", "m") + Variable("y", "m")
        p2u = Variable("x", "m") + Variable("y", "m")
        assert p1 == p2
        assert p1u == p2u
        with pytest.raises(DuplicatePath):
            _ = p1 == p1u

    def test_simplification(self):
        "Make sure like monomial terms get automatically combined"
        x = Variable("x")
        y = Variable("y")
        p1 = x + y + y + (x + y) + (y + x**2) + 3 * x
        p2 = 4 * y + x**2 + 5 * x
        # ps1 = [list(exp.keys())for exp in p1.exps]
        # ps2 = [list(exp.keys())for exp in p2.exps]
        # print("%s, %s" % (ps1, ps2))  # python 3 dict reordering
        assert p1 == p2

    def test_posyposy_mult(self):
        "Test multiplication of Posynomial with Posynomial"
        x = Variable("x")
        y = Variable("y")
        p1 = x**2 + 2 * y * x + y**2
        p2 = (x + y) ** 2
        # ps1 = [list(exp.keys())for exp in p1.exps]
        # ps2 = [list(exp.keys())for exp in p2.exps]
        # print("%s, %s" % (ps1, ps2))  # python 3 dict reordering
        assert p1 == p2
        p1 = (x + y) * (2 * x + y**2)
        p2 = 2 * x**2 + 2 * y * x + y**2 * x + y**3
        # ps1 = [list(exp.keys())for exp in p1.exps]
        # ps2 = [list(exp.keys())for exp in p2.exps]
        # print("%s, %s" % (ps1, ps2))  # python 3 dict reordering
        assert p1 == p2

    def test_constraint_gen(self):
        "Test creation of Constraints via operator overloading"
        x = Variable("x")
        y = Variable("y")
        p = x**2 + 2 * y * x + y**2
        assert (p <= 1).as_hmapslt1({}) == [p.hmap]
        assert (p <= x).as_hmapslt1({}) == [(p / x).hmap]

    def test_integer_division(self):
        "Make sure division by integer doesn't use Python integer division"
        x = Variable("x")
        y = Variable("y")
        p = 4 * x + y
        assert p / 3 == p / 3
        equiv1 = all((p / 3).cs == [1 / 3, 4 / 3])
        equiv2 = all((p / 3).cs == [4 / 3, 1 / 3])
        assert equiv1 or equiv2

    def test_diff(self):
        "Test differentiation (!!)"
        x = Variable("x")
        y = Variable("y")
        assert x.diff(x) == 1
        assert x.diff(y) == 0
        assert (y**2).diff(y) == 2 * y
        assert (x + y**2).diff(y) == 2 * y
        assert (x + y**2).diff(x.key) == 1
        assert (x + x * y**2).diff(y) == 2 * x * y
        assert (2 * y).diff(y) == 2
        # test with units
        x = Variable("x", "ft")
        d = (3 * x**2).diff(x)
        assert d == 6 * x
        # test negative exponent
        d = (1 + 1 / y).diff(y)
        with SignomialsEnabled():
            expected = -(y**-2)
        assert d == expected

    def test_mono_lower_bound(self):
        "Test monomial approximation"
        x = Variable("x")
        y = Variable("y")
        p = y**2 + 1

        def same(mon, expected):
            "Same monomial, to within rounding"
            return (mon / expected).value == pytest.approx(1)

        assert same(y.mono_lower_bound({y: 1}), y)
        assert same(p.mono_lower_bound({y: 1}), 2 * y)
        assert same(p.mono_lower_bound({y: 0}), 1)
        assert same((x * y**2 + 1).mono_lower_bound({y: 1, x: 1}), 2 * y * x**0.5)
        # test with units
        d = Variable("d", "ft")
        h = Variable("h", "ft")
        p = d * h**2 + h * d**2
        m = p.mono_lower_bound({d: 1, h: 1})
        assert same(m, 2 * (d * h) ** 1.5)
