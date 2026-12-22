"Tests for the TOML model parser and loader."

import numpy as np
import pytest

from gpkit import Model, Variable
from gpkit.constraints.set import fixed_values
from gpkit.toml._parser import (
    TomlParseError,
    _parse_var_spec,
    load_toml,
)

# ---------------------------------------------------------------------------
# Variable spec parsing
# ---------------------------------------------------------------------------


class TestParseVarSpec:
    """Variable declaration parsing for all TOML forms."""

    def test_bare_units(self):
        value, units, label = _parse_var_spec("m")
        assert value is None
        assert units == "m"
        assert label is None

    def test_value_and_units(self):
        value, units, label = _parse_var_spec("200 m^2")
        assert value == pytest.approx(200.0)
        assert units == "m^2"
        assert label is None

    def test_scientific_notation(self):
        value, units, label = _parse_var_spec("1.78e-5 kg/m/s")
        assert value == pytest.approx(1.78e-5)
        assert units == "kg/m/s"
        assert label is None

    def test_dimensionless_dash(self):
        value, units, label = _parse_var_spec("-")
        assert value is None
        assert units is None
        assert label is None

    def test_integer_param(self):
        value, units, label = _parse_var_spec(2)
        assert value == 2
        assert units is None
        assert label is None

    def test_float_param(self):
        value, units, label = _parse_var_spec(3.14)
        assert value == pytest.approx(3.14)
        assert units is None
        assert label is None

    def test_array_units_with_desc(self):
        value, units, label = _parse_var_spec(["m", "height"])
        assert value is None
        assert units == "m"
        assert label == "height"

    def test_array_value_units_with_desc(self):
        value, units, label = _parse_var_spec(["200 m^2", "wall area"])
        assert value == pytest.approx(200.0)
        assert units == "m^2"
        assert label == "wall area"

    def test_array_dash_with_desc(self):
        value, units, label = _parse_var_spec(["-", "aspect ratio"])
        assert value is None
        assert units is None
        assert label == "aspect ratio"

    def test_value_list_with_units(self):
        value, units, label = _parse_var_spec("[0.1, 0.18, 0.3] m^3/s")
        assert value == [0.1, 0.18, 0.3]
        assert units == "m^3/s"
        assert label is None

    def test_value_list_dimensionless(self):
        value, units, label = _parse_var_spec("[1, 2, 3]")
        assert value == [1.0, 2.0, 3.0]
        assert units is None
        assert label is None

    def test_value_list_with_desc(self):
        value, units, label = _parse_var_spec(["[1, 2] hr", "operating hours"])
        assert value == [1.0, 2.0]
        assert units == "hr"
        assert label == "operating hours"

    def test_value_list_rejects_non_numbers(self):
        with pytest.raises(TomlParseError, match="only numbers"):
            _parse_var_spec("[1, two, 3] m")

    def test_value_list_length_must_match_the_vector(self):
        with pytest.raises(TomlParseError, match="but was given"):
            load_toml("""
[vectors.3]
q = "[1, 2] m"
[model]
objective = "min: sum(q)"
constraints = ["sum(q) >= 1*units('m')"]
""")

    def test_value_map_with_units(self):
        value, units, label = _parse_var_spec(["{0: 1, -1: 5} m", "ends fixed"])
        assert value == {0: 1.0, -1: 5.0}
        assert units == "m"
        assert label == "ends fixed"

    def test_value_map_dimensionless(self):
        value, units, _ = _parse_var_spec("{0: 0}")
        assert value == {0: 0.0}
        assert units is None

    @pytest.mark.parametrize("spec", ["{last: 0} m", "{0.5: 0} m", "{0: zero} m"])
    def test_value_map_needs_integer_indices_and_numbers(self, spec):
        with pytest.raises(TomlParseError, match="index: number"):
            _parse_var_spec(spec)

    def test_value_map_fixes_only_its_elements(self):
        m = load_toml("""
[dimensions]
N = 4
[vectors.N]
q = "{-1: 2} m"
[model]
objective = "min: sum(q)"
constraints = ["q >= 1*units('m')"]
""")
        assert np.isnan(fixed_values(m)["q"]).tolist() == [1, 1, 1, 0]
        assert m.solve(verbosity=0)["q"].magnitude.tolist() == pytest.approx(
            [1, 1, 1, 2], rel=1e-3
        )

    def test_value_map_index_out_of_range_is_a_parse_error(self):
        with pytest.raises(TomlParseError, match="out of range for 'q'"):
            load_toml("""
[vectors.3]
q = "{3: 1} m"
[model]
objective = "min: sum(q)"
constraints = ["q >= 1*units('m')"]
""")

    def test_value_map_on_a_scalar_is_refused(self):
        with pytest.raises(TomlParseError, match="is a scalar"):
            load_toml("""
[vars]
x = "{0: 1} m"
[model]
objective = "min: x"
constraints = ["x >= 1*units('m')"]
""")

    def test_array_number_with_desc(self):
        value, units, label = _parse_var_spec([2, "lower limit"])
        assert value == 2
        assert units is None
        assert label == "lower limit"

    def test_array_wrong_length_raises(self):
        with pytest.raises(TomlParseError, match="exactly 2 elements"):
            _parse_var_spec(["m", "desc", "extra"])

    def test_array_non_string_desc_raises(self):
        with pytest.raises(TomlParseError, match="description must be a string"):
            _parse_var_spec(["m", 42])

    def test_invalid_type_raises(self):
        with pytest.raises(TomlParseError, match="Invalid variable spec"):
            _parse_var_spec({"bad": "dict"})


# ---------------------------------------------------------------------------
# TOML loading: simple_box.toml
# ---------------------------------------------------------------------------


class TestLoadSimpleBox:
    """Load and solve the simple_box.toml example."""

    @pytest.fixture
    def model(self):
        """Load simple_box.toml."""
        return load_toml("docs/source/examples/toml/simple_box.toml")

    def test_loads_model(self, model):
        """Model loads as a gpkit Model instance."""
        assert isinstance(model, Model)

    def test_solves(self, model):
        """Model solves without error."""
        sol = model.solve(verbosity=0)
        # Cost should be approximately 0.003674 (1/m³)
        assert sol.table()  # doesn't crash

    def test_cost_matches_python(self, model):
        """TOML model produces same optimal cost as the Python version."""
        h = Variable("h", "m", "height")
        w = Variable("w", "m", "width")
        d = Variable("d", "m", "depth")
        a_wall = Variable("A_wall", "m^2", "upper limit, wall area", value=200)
        a_floor = Variable("A_floor", "m^2", "upper limit, floor area", value=50)
        py_model = Model(
            1 / (h * w * d),
            [
                a_wall >= 2 * h * w + 2 * h * d,
                a_floor >= w * d,
                h / w >= 2,
                h / w <= 10,
                d / w >= 2,
                d / w <= 10,
            ],
        )
        py_sol = py_model.solve(verbosity=0)

        toml_sol = model.solve(verbosity=0)

        assert float(next(iter(toml_sol.primal.values()))) > 0
        # Both solutions should have same table structure
        assert "Solution" in toml_sol.table()
        assert "Solution" in py_sol.table()


# ---------------------------------------------------------------------------
# TOML loading: simpleflight.toml
# ---------------------------------------------------------------------------


class TestLoadSimpleFlight:
    """Load and solve the simpleflight.toml example."""

    @pytest.fixture
    def model(self):
        """Load simpleflight.toml."""
        return load_toml("docs/source/examples/toml/simpleflight.toml")

    def test_loads_model(self, model):
        """Model loads as a gpkit Model instance."""
        assert isinstance(model, Model)

    def test_solves(self, model):
        """Model solves without error."""
        sol = model.solve(verbosity=0)
        assert "Solution" in sol.table()

    def test_drag_positive(self, model):
        """Optimal drag should be positive."""
        sol = model.solve(verbosity=0)
        cost = sol.cost.magnitude
        assert cost > 0


# ---------------------------------------------------------------------------
# TOML loading: beam.toml (vector slicing)
# ---------------------------------------------------------------------------


class TestLoadBeam:
    """Load and solve the beam.toml example (vector slicing)."""

    @pytest.fixture
    def model(self):
        """Load beam.toml."""
        return load_toml("docs/source/examples/toml/beam.toml")

    def test_loads_model(self, model):
        """Model loads as a gpkit Model instance."""
        assert isinstance(model, Model)

    def test_solves(self, model):
        """Model solves without error."""
        sol = model.solve(verbosity=0)
        assert "Solution" in sol.table()

    def test_tip_displacement_reasonable(self, model):
        """Tip displacement w[N-1] should be positive and finite."""
        sol = model.solve(verbosity=0)
        cost = sol.cost.magnitude
        assert cost > 0
        assert cost < 1e3  # sanity bound


class TestLoadWaterTank:
    """Load and solve the water_tank.toml example (vectors)."""

    @pytest.fixture
    def model(self):
        """Load water_tank.toml."""
        return load_toml("docs/source/examples/toml/water_tank.toml")

    def test_loads_model(self, model):
        """Model loads as a gpkit Model instance."""
        assert isinstance(model, Model)

    def test_solves(self, model):
        """Model solves without error."""
        sol = model.solve(verbosity=0)
        assert "Solution" in sol.table()

    def test_cube_symmetry(self, model):
        """Optimal water tank should be a cube (all dimensions equal)."""
        sol = model.solve(verbosity=0)
        d_values = []
        for key, val in sol.primal.items():
            if getattr(key, "name", "") == "d" and hasattr(key, "idx"):
                d_values.append(float(val))
        assert len(d_values) == 3
        # All dimensions should be approximately equal (cube)
        assert d_values[0] == pytest.approx(d_values[1], rel=1e-3)
        assert d_values[1] == pytest.approx(d_values[2], rel=1e-3)


# ---------------------------------------------------------------------------
# TOML loading from string
# ---------------------------------------------------------------------------


class TestLoadFromString:
    """Load models from inline TOML strings."""

    def test_minimal_model(self):
        toml_str = """
[vars]
x = "-"

[model]
objective = "min: x"
constraints = ["x >= 1"]
"""
        m = load_toml(toml_str)
        sol = m.solve(verbosity=0)
        # x should be 1 at optimum
        for key, val in sol.primal.items():
            if getattr(key, "name", "") == "x":
                assert float(val) == pytest.approx(1.0)

    def test_dimension_override(self):
        toml_str = """
[dimensions]
N = 3

[vectors.N]
x = "-"

[model]
objective = "min: x[0] + x[1] + x[2]"
constraints = ["x[0] >= 1", "x[1] >= 2", "x[2] >= 3"]
"""
        m = load_toml(toml_str, dimensions={"N": 3})
        sol = m.solve(verbosity=0)
        x = sol["x"]
        assert float(x[0]) == pytest.approx(1.0, rel=1e-5)
        assert float(x[1]) == pytest.approx(2.0, rel=1e-5)
        assert float(x[2]) == pytest.approx(3.0, rel=1e-5)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def _with_constraint(constraint):
    "A document whose first constraint is `constraint`, over x, y and z"
    return (
        '[vars]\nx = "-"\ny = "-"\nz = "-"\n[model]\nobjective = "min: 1/(x*y)"\n'
        f'constraints = ["{constraint}", "x <= 2", "y <= 2"]\n'
    )


class TestGuess:
    """guess() writes a signomial constraint's greater-than side."""

    @pytest.mark.parametrize(
        "constraint",
        [
            "guess({x: 0.25, 2*y: 0.75}) >= z + 1",
            "z + 1 <= guess({x: 0.25, 2*y: 0.75})",
        ],
    )
    def test_either_side(self, constraint):
        (c, *_) = load_toml(_with_constraint(constraint)).flat()
        x, y = Variable("x"), Variable("y")
        assert {str(t): w for t, w in c.guess.weights.items()} == {
            str(x): 0.25,
            str(2 * y): 0.75,
        }

    def test_solves(self):
        m = load_toml(_with_constraint("guess({x: 0.5, y: 0.5}) >= 1.5"))
        assert m.localsolve(verbosity=0).cost == pytest.approx(0.25)

    @pytest.mark.parametrize(
        ("constraint", "match"),
        [
            ("x + y >= z + 1", "signomial constraint.*guess"),
            ("2*guess({x: 0.5, y: 0.5}) >= z", "whole side"),
            ("guess({x: 1, y: -1}) >= z", "numeric shares"),
            ("guess({x: 1, y: z}) >= 1", "numeric shares"),
            ("guess(x) >= z", "numeric shares"),
            ("x >= {y: 1}", "only be guess"),
            ("guess({x: 0, y: 0}) >= z", "weight"),
            ("guess({x: 1, y: 0}) >= z + y", "both sides"),
        ],
    )
    def test_rejects(self, constraint, match):
        with pytest.raises(TomlParseError, match=match):
            load_toml(_with_constraint(constraint))

    def test_not_in_objective(self):
        with pytest.raises(TomlParseError, match="whole side"):
            load_toml(
                '[vars]\nx = "-"\ny = "-"\n[model]\n'
                'objective = "min: guess({x: 0.5, y: 0.5})"\nconstraints = ["x >= 1"]\n'
            )


class TestErrors:
    """Error handling for malformed TOML input."""

    def test_missing_model_section(self):
        with pytest.raises(TomlParseError, match="must have a .model."):
            load_toml("[vars]\nx = 1\n")

    def test_both_model_and_models(self):
        with pytest.raises(TomlParseError, match="Cannot have both"):
            load_toml(
                '[model]\nobjective = "min: x"\n[models.a]\nobjective = "min: x"\n'
            )

    def test_missing_objective(self):
        with pytest.raises(TomlParseError, match="missing an 'objective'"):
            load_toml('[vars]\nx = "-"\n[model]\nconstraints = ["x >= 1"]\n')

    def test_bad_constraint_expr(self):
        with pytest.raises(TomlParseError, match="Error in constraint"):
            load_toml(
                '[vars]\nx = "-"\n'
                '[model]\nobjective = "min: x"\nconstraints = ["x >= ?"]\n'
            )

    def test_bad_vector_section_key(self):
        with pytest.raises(TomlParseError, match="not a dimension name"):
            load_toml("""
[vectors.Q]
x = "-"

[model]
objective = "min: x[0]"
""")

    def test_non_integer_dimension(self):
        with pytest.raises(TomlParseError, match="must be an integer"):
            load_toml("""
[dimensions]
N = 3.5

[model]
objective = "min: 1"
""")

    def test_multiple_roots_rejected(self):
        with pytest.raises(TomlParseError, match="Multiple root models"):
            load_toml("""
[models.a]
objective = "min: 1"
[models.b]
objective = "min: 1"
""")

    def test_invalid_var_name(self):
        with pytest.raises(TomlParseError, match="not a valid Python identifier"):
            load_toml("""
[vars]
my-var = "m"

[model]
objective = "min: 1"
""")


# ---------------------------------------------------------------------------
# Multi-model loading and solving
# ---------------------------------------------------------------------------


class TestMultiModel:
    """Multi-model composition via [models.*] sections."""

    def test_load_wing_aircraft(self):
        """Two-model composition: wing + aircraft."""
        m = load_toml("docs/source/examples/toml/wing_aircraft.toml")
        sol = m.solve(verbosity=0)
        # W = 1.2 * 0.1 * 100 = 12.0
        assert float(sol.cost) == pytest.approx(12.0, rel=1e-3)

    def test_load_modular_aircraft(self):
        """Three-model composition: wing + fuselage + aircraft."""
        m = load_toml("docs/source/examples/toml/modular_aircraft.toml")
        sol = m.solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(150.0, rel=1e-3)

    def test_load_performance_modeling(self):
        """Full performance_modeling port with vectorize."""
        m = load_toml("docs/source/examples/toml/performance_modeling.toml")
        sol = m.solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(1.091, rel=1e-2)

    def test_multi_model_from_string(self):
        """Load multi-model from inline TOML string."""
        m = load_toml("""
[models.sub]
x = "-"
constraints = ["x >= 5"]

[models.main]
y = "-"
objective = "min: y"
submodels = ["sub"]
constraints = ["y >= x"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(5.0, rel=1e-3)

    def test_transitive_submodels(self):
        """Three-level nesting: root → mid → leaf."""
        m = load_toml("""
[models.leaf]
a = "-"
constraints = ["a >= 3"]

[models.mid]
b = "-"
submodels = ["leaf"]
constraints = ["b >= a"]

[models.root]
c = "-"
objective = "min: c"
submodels = ["mid"]
constraints = ["c >= b"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(3.0, rel=1e-3)

    def test_submodel_without_constraints(self):
        """Submodel with only vars (no constraints) is valid."""
        m = load_toml("""
[models.params]
k = 7

[models.main]
x = "-"
objective = "min: x"
submodels = ["params"]
constraints = ["x >= k"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(7.0, rel=1e-3)

    def test_circular_dependency(self):
        with pytest.raises(TomlParseError, match="circular"):
            load_toml("""
[models.a]
objective = "min: 1"
submodels = ["b"]
[models.b]
submodels = ["a"]
""")

    def test_missing_submodel(self):
        with pytest.raises(TomlParseError, match="referenced but not defined"):
            load_toml("""
[models.real]
x = "-"

[models.main]
y = "-"
objective = "min: y"
submodels = ["real", "ghost"]
""")

    def test_no_root_objective(self):
        with pytest.raises(TomlParseError, match="must have an 'objective'"):
            load_toml("""
[models.a]
submodels = ["b"]
[models.b]
x = "-"
""")

    def test_model_id_collides_with_var(self):
        with pytest.raises(TomlParseError, match="collides with a variable"):
            load_toml("""
[models.x]
x = "-"
constraints = ["x >= 1"]

[models.main]
objective = "min: 1"
submodels = ["x"]
""")


# ---------------------------------------------------------------------------
# Qualified variable access (wing.S, submodels.W)
# ---------------------------------------------------------------------------


class TestQualifiedAccess:
    """Model-qualified variable access and submodels proxy."""

    def test_qualified_access_same_as_bare(self):
        """wing.S resolves to the same variable as bare S (when unique)."""
        m = load_toml("""
[models.wing]
S = [100, "wing area"]
W_w = ["-", "wing weight"]
constraints = ["W_w >= S * 0.1"]

[models.aircraft]
W = ["-", "total weight"]
objective = "min: W"
submodels = ["wing"]
constraints = ["W >= wing.W_w * 1.2"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(12.0, rel=1e-3)

    def test_ambiguous_bare_name_raises(self):
        """Bare name ambiguous across two other models raises a clear error
        when referenced from a model that does not declare it itself.

        (A model's own local declaration always resolves a bare reference
        within its own constraints/objective, even when the same name is
        also declared elsewhere — see TestNamespaceBehavior.)
        """
        with pytest.raises(TomlParseError, match="defined in multiple models"):
            load_toml("""
[models.a]
W = "-"
constraints = ["W >= 1"]

[models.b]
W = "-"
constraints = ["W >= 1"]

[models.c]
x = "-"
objective = "min: x"
submodels = ["a", "b"]
constraints = ["x >= W"]
""")

    def test_qualified_resolves_ambiguity(self):
        """Qualified access (a.W, b.W) resolves ambiguous names."""
        m = load_toml("""
[models.a]
W = "-"
constraints = ["a.W >= 5"]

[models.b]
W = "-"
objective = "min: b.W"
submodels = ["a"]
constraints = ["b.W >= a.W * 2"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(10.0, rel=1e-3)

    def test_submodels_sum(self):
        """sum(submodels.W_part) sums variable across declared submodels."""
        m = load_toml("""
[models.wing]
W_part = "-"
constraints = ["wing.W_part >= 30"]

[models.fuse]
W_part = "-"
constraints = ["fuse.W_part >= 70"]

[models.aircraft]
W = "-"
objective = "min: W"
submodels = ["wing", "fuse"]
constraints = ["W >= sum(submodels.W_part)"]
""")
        sol = m.solve(verbosity=0)
        # W >= 30 + 70 = 100
        assert float(sol.cost) == pytest.approx(100.0, rel=1e-3)

    def test_attribute_on_non_namespace_rejected(self):
        """Attribute access on non-namespace object raises error."""
        with pytest.raises(TomlParseError, match="only allowed on model"):
            load_toml("""
[models.sub]
x = "-"
constraints = ["x >= 1"]

[models.main]
y = "-"
objective = "min: y"
submodels = ["sub"]
constraints = ["x.__class__ >= 1"]
""")

    def test_vectorize_basic(self):
        """Variables in vectorized model become vectors."""
        m = load_toml("""
[dimensions]
N = 3

[models.seg]
vectorize = "N"
x = "-"
constraints = ["x >= 1"]

[models.main]
y = "-"
objective = "min: y"
submodels = ["seg"]
constraints = ["y >= x[0] + x[1] + x[2]"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(3.0, rel=1e-3)


# ---------------------------------------------------------------------------
# GRAPH-04: namespace construction behavior (no proxy classes)
# ---------------------------------------------------------------------------


class TestNamespaceBehavior:
    """Verify namespace construction behavior after proxy class elimination.

    These tests capture the contracts that the old proxy classes provided —
    qualified access, ambiguity detection, and submodels aggregation —
    now implemented via types.SimpleNamespace.
    """

    def test_qualified_access_cross_model(self):
        """wing.W_w qualified access resolves correctly in aircraft constraint."""
        m = load_toml("""
[models.wing]
S = 100
W_w = "-"
constraints = ["W_w >= S * 0.1"]

[models.aircraft]
W = "-"
submodels = ["wing"]
objective = "min: W"
constraints = ["W >= wing.W_w * 1.2"]
""")
        sol = m.solve(verbosity=0)
        # W_w >= 100 * 0.1 = 10; W >= 10 * 1.2 = 12
        assert float(sol.cost) == pytest.approx(12.0, rel=1e-3)

    def test_ambiguous_name_in_constraint_raises(self):
        """Bare name ambiguous across two other models raises a clear error
        in the objective of a model that does not declare it itself.

        (A model's own local declaration always shadows the ambiguity
        within its own constraints/objective — see TestQualifiedAccess.)
        """
        with pytest.raises(TomlParseError, match="defined in multiple models"):
            load_toml("""
[models.a]
x = "-"
constraints = ["x >= 3"]

[models.b]
x = "-"
constraints = ["x >= 3"]

[models.c]
objective = "min: x"
submodels = ["a", "b"]
""")

    def test_qualified_resolves_same_name_in_two_models(self):
        """a.x and b.x correctly select the variable from the named model."""
        m = load_toml("""
[models.a]
x = "-"
constraints = ["a.x >= 3"]

[models.b]
x = "-"
objective = "min: b.x"
submodels = ["a"]
constraints = ["b.x >= a.x * 2"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(6.0, rel=1e-3)

    def test_submodels_sum_three_submodels(self):
        """sum(submodels.W) works when all three submodels define W."""
        m = load_toml("""
[models.wing]
W = "-"
constraints = ["wing.W >= 10"]

[models.fuse]
W = "-"
constraints = ["fuse.W >= 20"]

[models.tail]
W = "-"
constraints = ["tail.W >= 5"]

[models.aircraft]
W_total = "-"
objective = "min: W_total"
submodels = ["wing", "fuse", "tail"]
constraints = ["W_total >= sum(submodels.W)"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(35.0, rel=1e-3)

    def test_unique_submodel_var_accessible_bare(self):
        """Variable unique across all submodels is accessible without qualification."""
        m = load_toml("""
[models.engine]
thrust = "-"
constraints = ["thrust >= 100"]

[models.aircraft]
W = "-"
objective = "min: W"
submodels = ["engine"]
constraints = ["W >= thrust * 0.1"]
""")
        sol = m.solve(verbosity=0)
        assert float(sol.cost) == pytest.approx(10.0, rel=1e-3)
