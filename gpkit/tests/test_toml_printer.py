"Tests for the TOML printer (AST → expression strings, Model → TOML)."

import tomllib
from pathlib import Path

import numpy as np
import pytest

from gpkit import Model, Variable, Vectorize, VectorVariable, guess, units
from gpkit.ast_nodes import ConstNode, ExprNode, UnitsNode, VarNode
from gpkit.constraints.set import fixed_values
from gpkit.display.render import exact_number
from gpkit.examples.uav import UAV
from gpkit.exceptions import InvalidGPConstraint
from gpkit.tests.test_printing import Opaque
from gpkit.toml import load_toml
from gpkit.toml._printer import ast_to_expr, to_toml
from gpkit.util.globals import NamedVariables
from gpkit.util.small_scripts import mag
from gpkit.varkey import VarKey

# The documents literalincluded by docs/source/tomlmodels.rst
TOML_EXAMPLES = Path(__file__).parents[2] / "docs" / "source" / "examples" / "toml"

# What the IR's variable entries would name these refs
_NAMES = {"x": "x", "y": "y", "h|ft": "h", "w|ft": "w"}


def _expr(node):
    "node in TOML syntax, each variable named as its entry names it."
    return ast_to_expr(node, _NAMES.__getitem__)


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------


class TestNumberFormatting:
    """to_toml output is parser input, so a number has to survive being read back."""

    @pytest.mark.parametrize(
        "value", [0.1, 1 / 3, 1.23456789, 1.2345678901234e-7, 6.02214076e23, 2.5]
    )
    def test_exact(self, value):
        assert float(exact_number(value)) == value

    @pytest.mark.parametrize("value", [2, 2.0, -3.0, 0])
    def test_integral_values_stay_readable(self, value):
        "An integral number reads as an integer, so exponents print as x**2."
        assert exact_number(value) == str(int(value))


# ---------------------------------------------------------------------------
# AST → expression string
# ---------------------------------------------------------------------------


class TestAstToExpr:
    """AST node rendering to plain expression strings."""

    def test_var_node(self):
        assert _expr(VarNode(VarKey(name="x").ref)) == "x"

    def test_var_node_with_units(self):
        assert _expr(VarNode(VarKey(name="h", units="ft").ref)) == "h"

    def test_const_node(self):
        assert _expr(ConstNode(2.0)) == "2"
        assert _expr(ConstNode(3.14)) == "3.14"

    def test_raw_number(self):
        assert _expr(42) == "42"
        assert _expr(2.5) == "2.5"

    def test_add(self):
        a = ConstNode(1.0)
        b = ConstNode(2.0)
        node = ExprNode("add", (a, b))
        assert _expr(node) == "1 + 2"

    def test_mul(self):
        node = ExprNode("mul", (VarNode("x"), VarNode("y")))
        assert _expr(node) == "x*y"

    def test_mul_drops_1(self):
        node = ExprNode("mul", (ConstNode(1.0), VarNode("x")))
        assert _expr(node) == "x"

    def test_div(self):
        node = ExprNode("div", (VarNode("x"), VarNode("y")))
        assert _expr(node) == "x/y"

    def test_pow(self):
        node = ExprNode("pow", (VarNode("x"), 2))
        assert _expr(node) == "x**2"

    def test_neg(self):
        node = ExprNode("neg", (ConstNode(3.0),))
        assert _expr(node) == "-3"

    def test_parenthesization(self):
        """Mul of add should parenthesize the add."""
        a = ConstNode(1.0)
        b = ConstNode(2.0)
        c = ConstNode(3.0)
        add_node = ExprNode("add", (a, b))
        mul_node = ExprNode("mul", (add_node, c))
        assert _expr(mul_node) == "(1 + 2)*3"

    def test_ir_dict(self):
        """IR dicts (from to_ir() JSON) should render correctly."""
        ir = {
            "node": "expr",
            "op": "mul",
            "children": [
                {"node": "var", "ref": "h|ft"},
                {"node": "var", "ref": "w|ft"},
            ],
        }
        assert _expr(ir) == "h*w"

    def test_units_node(self):
        """UnitsNode (e.g. `1 * units("W")`) must round-trip as a real unit
        literal: dropping it (rendering "1") would silently change a
        round-tripped model's solved values whenever it's combined with an
        operand of different unit scale (see test_units_only_constant_in_constraint)."""
        node = UnitsNode(units("W").hmap.units)
        assert _expr(node) == "units('W')"

    def test_div_by_units_node_preserves_literal(self):
        """x / (1*units.W) must keep the units() literal, not simplify it
        away — the division may carry a real unit-conversion factor."""
        node = ExprNode("div", (VarNode("x"), UnitsNode(units("W").hmap.units)))
        assert _expr(node) == "x/units('W')"


# ---------------------------------------------------------------------------
# to_toml: Python Model → TOML string
# ---------------------------------------------------------------------------


class TestToToml:
    """Python Model to TOML string generation."""

    def test_simple_model(self):
        h = Variable("h", "ft")
        w = Variable("w", "ft")
        d = Variable("d", "ft")
        m = Model(1 / (h * w * d), [d / w >= 2])
        toml_str = to_toml(m)

        assert "[vars]" in toml_str
        assert "[model]" in toml_str
        assert 'objective = "max: h*w*d"' in toml_str
        assert "d/w >= 2" in toml_str

    def test_vector_model(self):
        d = VectorVariable(3, "d", "m", "dimensions")
        A = Variable("A", "m^2")
        m = Model(A, [A >= 2 * (d[0] * d[1] + d[0] * d[2] + d[1] * d[2])])
        toml_str = to_toml(m)

        assert "[vectors.3]" in toml_str
        assert 'd = ["m", "dimensions"]' in toml_str

    def test_write_to_file(self, tmp_path):
        x = Variable("x")
        m = Model(x, [x >= 1])
        path = tmp_path / "test.toml"
        to_toml(m, path=path)

        assert path.exists()
        content = path.read_text()
        assert "[model]" in content

    def test_units_only_constant_in_constraint(self):
        """Regression test: a bare `1 * units(...)` normalization constant
        (e.g. used to non-dimensionalize before a fractional power, as in
        gpkit.examples.uav.Engine) produced a UnitsNode in the AST that
        crashed to_toml() with 'Cannot render AST node: UnitsNode'.

        P is declared in kW while P_ref is exactly 1 W, so the (P/P_ref)
        normalization carries a real x1000 conversion factor before the
        fractional power — dropping it (rendering "1") would silently
        change the solved values on reload instead of just losing display
        units, since P**0.803 has different units *and* magnitude than
        (P/P_ref)**0.803.
        """
        P = Variable("P", "kW", "power")
        P_min = Variable("P_min", "kW", value=3)
        P_ref = 1 * units("W")
        W = Variable("W", "N", "weight")
        m = Model(
            W,
            [
                W >= (P / P_ref) ** 0.803 * Variable("W_coeff", "N", value=1),
                P >= P_min,
            ],
        )
        sol1 = m.solve(verbosity=0)

        toml_str = to_toml(m)
        assert "UnitsNode" not in toml_str
        assert "units('W')" in toml_str

        toml_model = load_toml(toml_str)
        sol2 = toml_model.solve(verbosity=0)
        assert mag(sol1["W"]) == pytest.approx(mag(sol2["W"]), rel=1e-5)

    def test_python_model_to_loadable_toml(self):
        """A Python Model produces TOML that loads and solves identically."""
        x = Variable("x", "m", "length")
        y = Variable("y", "m", "width")
        a_min = Variable("A_min", "m^2", "minimum area", value=100)

        py_model = Model(x + y, [x * y >= a_min])
        py_sol = py_model.solve(verbosity=0)

        toml_str = to_toml(py_model)
        toml_model = load_toml(toml_str)
        toml_sol = toml_model.solve(verbosity=0)

        assert mag(py_sol["x"]) == pytest.approx(mag(toml_sol["x"]), rel=1e-5)
        assert mag(py_sol["y"]) == pytest.approx(mag(toml_sol["y"]), rel=1e-5)


# ---------------------------------------------------------------------------
# Round-trip tests: TOML → Model → TOML → Model → solve
# ---------------------------------------------------------------------------


class TestRoundTrip:
    """Round-trip: TOML file → Model → TOML string → Model → solve."""

    @staticmethod
    def _solve(model):
        "solve a GP; localsolve a signomial program"
        try:
            return model.solve(verbosity=0)
        except InvalidGPConstraint:
            return model.localsolve(verbosity=0)

    def _round_trip(self, toml_path):
        """Load a TOML, solve, generate TOML, load again, solve, compare."""
        m1 = load_toml(toml_path)
        sol1 = self._solve(m1)

        toml_str = to_toml(m1)
        m2 = load_toml(toml_str)
        sol2 = self._solve(m2)

        return sol1, sol2

    def test_guess_round_trips(self):
        "Each share comes back with its term, normalized; printing is then a fixed point"
        m1 = load_toml(TOML_EXAMPLES / "pressure_vessel.toml")
        toml_str = to_toml(m1)
        assert "guess({m: 1, 6.2832*rho_c*r**2*t: 0}) >= " in toml_str
        assert to_toml(load_toml(toml_str)) == toml_str
        x, y, z = Variable("x"), Variable("y"), Variable("z")
        m = Model(1 / (x * y), [guess({x: 1, 2 * y: 3}) >= z + 1, x <= 2, y <= 2])
        assert "guess({x: 0.25, 2*y: 0.75}) >= " in to_toml(m)

    @pytest.mark.parametrize("path", sorted(TOML_EXAMPLES.glob("*.toml")), ids=str)
    def test_every_documented_example_round_trips(self, path):
        """Every file in docs/source/examples/toml, so a new one can't go untested.

        These back the literalincludes in docs/source/tomlmodels.rst: the page
        can only show a document that loads, solves, and survives to_toml.
        """
        sol1, sol2 = self._round_trip(path)
        assert mag(sol1.cost) == pytest.approx(mag(sol2.cost), rel=1e-5)

    def test_simple_box_round_trip(self):
        sol1, sol2 = self._round_trip("docs/source/examples/toml/simple_box.toml")
        assert mag(sol1["h"]) == pytest.approx(mag(sol2["h"]), rel=1e-5)
        assert mag(sol1["w"]) == pytest.approx(mag(sol2["w"]), rel=1e-5)
        assert mag(sol1["d"]) == pytest.approx(mag(sol2["d"]), rel=1e-5)

    def test_constant_precision_survives_round_trip(self):
        """A stored constant reads back as the number it was (#296).

        to_toml output is parser input, not a printed table, so rounding it to a
        readable number of digits silently changes the model.  Asserted on the
        substitution rather than the solved cost, since the solver's own tolerance
        is around 1e-9 and would hide a loss this size.
        """
        x = Variable("x", "m")
        c = Variable("c", "m", value=1.23456789)
        m2 = load_toml(to_toml(Model(x, [x >= c])))
        assert {k.ref: v for k, v in fixed_values(m2).items()} == {"c|m": 1.23456789}

    @pytest.mark.xfail(
        reason="load_toml builds models without setup(), so a declared variable no"
        " constraint uses belongs to none; fixed when it declares through setup() (#298)",
        strict=True,
    )
    def test_unreferenced_constant_survives_round_trip(self):
        """A declared constant no constraint uses is still written back out (#214).

        Losing it would silently delete a line the user wrote -- a material
        property declared before anything consumes it, say.
        """
        toml_str = """
        [vars]
        h = ["2 m", "height"]
        w = ["3 m", "width"]
        rho = ["1600 kg/m^3", "material density, referenced by nothing"]
        V = ["m^3", "volume"]

        [model]
        objective = "max: V"
        constraints = ["V <= h*w*h"]
        """
        assert 'rho = ["1600 kg/m^3"' in to_toml(load_toml(toml_str))

    def test_water_tank_round_trip(self):
        sol1, sol2 = self._round_trip("docs/source/examples/toml/water_tank.toml")
        assert mag(sol1["A"]) == pytest.approx(mag(sol2["A"]), rel=1e-5)

    def test_simpleflight_round_trip(self):
        sol1, sol2 = self._round_trip("docs/source/examples/toml/simpleflight.toml")
        assert mag(sol1["D"]) == pytest.approx(mag(sol2["D"]), rel=1e-5)
        assert mag(sol1["W"]) == pytest.approx(mag(sol2["W"]), rel=1e-5)

    def test_uav_round_trip(self):
        """gpkit.examples.uav.UAV: a modular multi-model example whose
        Mission submodel instantiates AircraftPerf (and its own children,
        FlightState/WingAero/PropulsionPerf) three times over — once per
        named flight condition (Outbound, Return, SprintCondition) — and
        whose Aircraft model references child variables like
        self.engine.W across model boundaries. Regression test for the
        combination of every multi-model to_toml/load_toml fix above."""
        m1 = UAV()
        sol1 = m1.solve(verbosity=0)

        toml_str = to_toml(m1)
        m2 = load_toml(toml_str)
        sol2 = m2.solve(verbosity=0)

        assert mag(sol1.cost) == pytest.approx(mag(sol2.cost), rel=1e-3)


# ---------------------------------------------------------------------------
# Multi-instance models: a class instantiated more than once in the tree,
# and constraints that reference a *different* model's variable.
# ---------------------------------------------------------------------------


class TestMultiInstanceModels:
    """to_toml/load_toml when the same Model class is instantiated more
    than once (previously: duplicate [models.X] TOML headers, or silently
    merged variables from different instances) and when a constraint
    references a variable owned by a different model than the one it lives
    in (previously: printed as a bare, ambiguous name)."""

    def _repeated_leg_model(self):
        # Model instance numbering is a global counter keyed by (lineage,
        # class name); reset so each call gets deterministic "Leg"/"Leg1"
        # ids regardless of what other tests constructed earlier.
        NamedVariables.reset_modelnumbers()

        class Leg(Model):
            def setup(self):
                self.x = Variable("x", "m")
                xmin = Variable("xmin", "m", value=1)
                return [self.x >= xmin]

        class Top(Model):
            def setup(self):
                self.a = Leg()
                self.b = Leg()
                self.cost = self.a.x + self.b.x
                return [self.a, self.b]

        return Top()

    def test_repeated_class_gets_disambiguated_sections(self):
        toml_str = to_toml(self._repeated_leg_model())
        assert "[models.Leg]" in toml_str
        assert "[models.Leg1]" in toml_str

    def test_repeated_class_round_trip(self):
        m1 = self._repeated_leg_model()
        sol1 = m1.solve(verbosity=0)

        toml_str = to_toml(m1)
        m2 = load_toml(toml_str)
        sol2 = m2.solve(verbosity=0)

        assert mag(sol1.cost) == pytest.approx(mag(sol2.cost), rel=1e-5)

    def _cross_referencing_aircraft_model(self):
        NamedVariables.reset_modelnumbers()

        class Engine(Model):
            def setup(self):
                self.W = Variable("W", "N", "engine weight")
                w_min = Variable("Wmin", "N", value=5)
                return [self.W >= w_min]

        class Wing(Model):
            def setup(self):
                self.W = Variable("W", "N", "wing weight")
                w_min = Variable("Wmin", "N", value=3)
                return [self.W >= w_min]

        class Aircraft(Model):
            def setup(self):
                self.engine = Engine()
                self.wing = Wing()
                self.W_total = Variable("W_total", "N")
                self.cost = self.W_total
                return [
                    self.engine,
                    self.wing,
                    self.W_total >= self.engine.W + self.wing.W,
                ]

        return Aircraft()

    def test_cross_model_reference_is_qualified(self):
        """Aircraft's constraint references self.engine.W and self.wing.W —
        both named "W", like Aircraft's own W_total is unrelated to either.
        Each must print qualified ("Engine.W", "Wing.W"), not bare "W"."""
        toml_str = to_toml(self._cross_referencing_aircraft_model())
        aircraft_section = toml_str.split("[models.Aircraft]")[1]
        assert "Engine.W" in aircraft_section
        assert "Wing.W" in aircraft_section

    def test_cross_model_reference_round_trip(self):
        m1 = self._cross_referencing_aircraft_model()
        sol1 = m1.solve(verbosity=0)

        toml_str = to_toml(m1)
        m2 = load_toml(toml_str)
        sol2 = m2.solve(verbosity=0)

        assert mag(sol1.cost) == pytest.approx(mag(sol2.cost), rel=1e-5)


# ---------------------------------------------------------------------------
# Vectorized submodels: one component exercised at several conditions
# ---------------------------------------------------------------------------


class TestVectorizedSubmodel:
    """A submodel built under Vectorize owns vector elements, so its section
    has to declare the vector its parent model never wrote down (#295)."""

    def _duty_model(self):
        NamedVariables.reset_modelnumbers()

        class Condition(Model):
            def setup(self):
                self.P = Variable("P", "W")
                self.Q = Variable("Q", "m^3/s", value=2)
                return [self.P >= self.Q * Variable("k", "Pa", value=3)]

        class Duty(Model):
            def setup(self, n=3):
                self.P_rated = Variable("P_rated", "W")
                with Vectorize(n):
                    self.cond = Condition()
                self.cost = self.P_rated
                return [self.cond, self.P_rated >= self.cond.P]

        return Duty()

    def test_emits_the_vector_in_its_owning_section(self):
        toml_str = to_toml(self._duty_model())
        assert "[models.Condition.vectors.3]" in toml_str
        assert 'P = "W"' in toml_str

    def test_section_keys_are_not_swallowed_by_the_vectors_subtable(self):
        """objective/submodels/constraints must not land inside [.vectors.N].

        TOML has no close-table, so a sub-table has to be emitted after the
        section's own keys or they are parsed as belonging to it.
        """
        doc = tomllib.loads(to_toml(self._duty_model()))
        assert "constraints" in doc["models"]["Condition"]
        assert "constraints" not in doc["models"]["Condition"]["vectors"]["3"]
        assert doc["models"]["Duty"]["objective"] == "min: P_rated"

    def test_round_trip(self):
        m1 = self._duty_model()
        m2 = load_toml(to_toml(m1))
        assert mag(m2.solve(verbosity=0).cost) == pytest.approx(
            mag(m1.solve(verbosity=0).cost), rel=1e-5
        )

    def test_a_constraint_written_once_is_written_back_once(self):
        "Vectorize makes it a vector constraint; it is still one relation (#141)."
        doc = tomllib.loads(to_toml(self._duty_model()))
        assert doc["models"]["Condition"]["constraints"] == ["P >= Q*k"]


class TestVectorConstraints:
    """A vector constraint is written back as written, not as its elements (#141)."""

    def _model(self):
        q = VectorVariable(3, "q", "m")
        c = VectorVariable(3, "c", "m", value=[1, 2, 3])
        W = Variable("W", "m")
        return Model(W, [W >= q.sum(), q >= c])

    def test_is_one_line(self):
        doc = tomllib.loads(to_toml(self._model()))
        assert doc["model"]["constraints"] == ["W >= sum(q)", "q >= c"]

    def test_round_trip_keeps_every_constraint_key(self):
        m1 = self._model()
        m2 = load_toml(to_toml(m1))
        assert set(m2.to_ir()["constraints"]) == set(m1.to_ir()["constraints"])

    def test_a_2d_vector_is_named_by_its_entry(self):
        """Its ref spells the shape #2,3; the name comes from the variable's entry.

        Checked in the text: the document's [vectors.(2, 3)] header does not
        parse yet (#317).
        """
        a = VectorVariable((2, 3), "a", "m")
        text = to_toml(Model(a.prod(), [a >= 1 * units("m")]))
        assert "\"a >= units('m')\"," in text
        assert "#" not in text


class TestUnwritableConstraints:
    "A constraint with no written form has no TOML spelling, and says so."

    def test_raises_naming_its_type(self):
        x, y = Variable("x"), Variable("y")
        m = Model(y, [Opaque(x, y), x >= 1])
        with pytest.raises(ValueError, match="Opaque"):
            to_toml(m)


# ---------------------------------------------------------------------------
# Vector constant values
# ---------------------------------------------------------------------------


class TestVectorValues:
    """A vector constant's elements need not share one value (#307)."""

    @staticmethod
    def _model(values, n=3):
        x = Variable("x", "m")
        q = VectorVariable(n, "q", "m", "per-element demand")
        m = Model(x, [x >= q.sum()])
        if values is not None:
            m.substitutions[q] = values
        return m

    def test_per_element_values_are_all_written(self):
        toml_str = to_toml(self._model([0.1, 0.25, 0.4]))
        assert 'q = ["[0.1, 0.25, 0.4] m", "per-element demand"]' in toml_str

    def test_uniform_vector_keeps_the_scalar_form(self):
        "No output churn for the common case."
        assert 'q = ["0.2 m", "per-element demand"]' in to_toml(
            self._model([0.2, 0.2, 0.2])
        )

    def test_free_vector_declares_units_only(self):
        assert 'q = ["m", "per-element demand"]' in to_toml(self._model(None))

    def test_round_trip_preserves_each_element(self):
        m2 = load_toml(to_toml(self._model([0.1, 0.25, 0.4])))
        assert [float(v) for v in fixed_values(m2)["q"]] == [0.1, 0.25, 0.4]

    def test_order_survives_double_digit_indices(self):
        """Element order is the vector's, not its refs' -- "q[10]" < "q[2]"."""
        values = [float(i) + 0.5 for i in range(12)]
        m2 = load_toml(to_toml(self._model(values, n=12)))
        assert [float(v) for v in fixed_values(m2)["q"]] == values

    def test_partly_fixed_vector_maps_its_fixed_elements(self):
        x = Variable("x", "m")
        q = VectorVariable(3, "q", "m", value={-1: 0.4})
        m2 = load_toml(to_toml(Model(x, [x >= q.sum()])))
        assert 'q = "{2: 0.4} m"' in to_toml(m2)
        assert np.isnan(fixed_values(m2)["q"][:2]).all()
        assert fixed_values(m2)["q"][2] == 0.4

    def test_partly_fixed_2d_vector_is_refused(self):
        "The map has no spelling for a tuple index."
        x = Variable("x", "m")
        q = VectorVariable((2, 2), "q", "m", value={0: 0.1})
        with pytest.raises(ValueError, match="2 dimensions"):
            to_toml(Model(x, [x >= q.sum()]))


# ---------------------------------------------------------------------------
# String escaping
# ---------------------------------------------------------------------------


class TestStringEscaping:
    """Emitted strings are TOML basic strings, so their content is escaped (#309)."""

    @pytest.mark.parametrize(
        "label",
        [
            r"\Delta (2y/b)",  # gassolar's LaTeX label, the case that found this
            'a "quoted" word',
            'back\\slash and "quote"',
            "two\nlines",
            "a\ttab",
            "ends with a backslash\\",
        ],
    )
    def test_label_survives_whatever_it_holds(self, label):
        x = Variable("x", "m", label)
        toml_str = to_toml(Model(x, [x >= 1 * units("m")]))
        assert tomllib.loads(toml_str)["vars"]["x"][1] == label

    def test_name_and_description_are_escaped(self):
        "Both are read from a document rather than emitted by Model.to_ir()."
        x = Variable("x", "m")
        ir = Model(x, [x >= 1 * units("m")]).to_ir()
        ir["name"], ir["description"] = 'a "name"', "a \\ description"
        doc = tomllib.loads(to_toml(ir))
        assert (doc["name"], doc["description"]) == ('a "name"', "a \\ description")

    def test_label_round_trips_through_gpkit(self):
        label = r"\Delta (2y/b)"
        x = Variable("x", "m", label)
        m2 = load_toml(to_toml(Model(x, [x >= 1 * units("m")])))
        assert m2.vks.resolve("x").label == label
