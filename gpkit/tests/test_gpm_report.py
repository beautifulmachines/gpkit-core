"A GPM model's report section reads as its source does, in the names it writes."

import pytest

from gpkit.tests.conftest import load_example
from gpkit.tests.test_gpm_build import build

CRATE = """\
model Lid "A flat lid."
  uses Q: area "area covered"
  uses t: length "thickness"
  V [m^3] "volume of material"
  volume: V >= Q*t


model Box "A box with a lid."
  uses Q: area "base area"
  uses H: length "height"
  uses t: length "lid thickness"
  V [L] = Q*H "volume held"
  V_min = 6000 [L] "volume required"
  V_spare [m^3] = 0.1*V_min "volume the lid may take"
  lid = Lid(Q = Q, t = t)
  holds: V >= V_min
  thin: lid.V <= V_spare


model Crate "A box, and the space it is stored in."
  minimize S*h + box.lid.V
  a [m] "length"
  b [m] "width"
  h [m] "inside height"
  S [m^2] "floor space"
  t_lid = 10 [mm] "lid stock"
  box = Box(Q = a*b, H = h, t = t_lid)
  square: a == b
  tall: h == 2*a
  room: S*h >= box.V
"""

SIDE = 3 ** (1 / 3)  # a = b and h = 2*a hold 6 m^3


@pytest.fixture(name="crate")
def fixture_crate(tmp_path):
    return build(tmp_path, CRATE)


@pytest.fixture(name="solved")
def fixture_solved(crate):
    "The solved report's sections, by path."
    return sections(crate.report(crate.solve(verbosity=0), fmt="dict"))


def sections(report):
    "Each section of a report, by its lineage path."
    found = {report["lineage_path"]: report}
    for child in report["children"]:
        found.update(sections(child))
    return found


def rows(section, table):
    "A variable table's rows, by name."
    return {row["name"]: row for row in section[f"{table}_variables"]}


def constraints(section, form=None):
    "Each constraint's text, by key: as the section writes it, or in another form."
    return {
        c["key"]: (c[form] if form else c)["str"]
        for group in section["constraint_groups"]
        for c in group["constraints"]
    }


class TestUses:
    def test_one_bound_to_an_expression_shows_it(self, solved):
        row = rows(solved["box"], "free")["Q"]
        assert row["value"] == pytest.approx(SIDE**2, rel=1e-3)
        assert (row["units"], row["label"]) == ("m²", "base area")
        assert row["formula"]["str"] == "a⋅b"
        assert row["ref"] is None

    def test_a_renamed_one_says_what_it_is_bound_to(self, solved):
        free = rows(solved["box"], "free")
        assert free["H"]["value"] == pytest.approx(2 * SIDE, rel=1e-3)
        assert (free["H"]["source"], free["H"]["ref"]) == ("h", "h")
        assert free["H"]["label"] == "height"
        assert "h" not in free

    def test_one_only_passed_on_is_listed(self, solved):
        row = rows(solved["box"], "fixed")["t"]
        assert (row["value"], row["source"]) == (10, "t_lid")


PARTLY_FIXED = """\
model Part "A part."
  uses R(3): power "power at each point"
  uses P: power "power at the first"
  y [W] "total"
  z(3) [W] "its own"
  z[0] = 2 [W]
  total: y >= sum(R) + sum(z) + P
  least: z >= 1 [W]


model Whole "What places it."
  minimize part.y
  x(3) [W] "given"
  x[0] = 2 [W]
  part = Part(R = x, P = x[0])
  least: x >= 1 [W]
"""


def test_a_partly_fixed_vector_reads_the_same_owned_or_given(tmp_path):
    "One free row for the vector, and a fixed one for its fixed element."
    model = build(tmp_path, PARTLY_FIXED)
    part = sections(model.report(model.solve(verbosity=0), fmt="dict"))["part"]
    free, fixed = rows(part, "free"), rows(part, "fixed")
    assert set(free) == {"y", "z[:]", "R[:]"}
    assert set(fixed) == {"z[0]", "R[0]", "P"}
    for own, given in ((free["z[:]"], free["R[:]"]), (fixed["z[0]"], fixed["R[0]"])):
        assert own["value"] == given["value"]
    # y is 10: z[0] is 2 of it, and x[0] is 2 of it twice
    assert fixed["z[0]"]["sensitivity"] == pytest.approx(0.2, abs=1e-3)
    assert fixed["R[0]"]["sensitivity"] == pytest.approx(0.4, abs=1e-3)
    assert (free["R[:]"]["source"], fixed["R[0]"]["source"]) == ("x", "x[0]")
    assert (fixed["P"]["source"], fixed["P"]["value"]) == ("x[0]", 2)


class TestNamedExpressions:
    def test_one_shows_its_formula_and_value_in_its_stated_units(self, solved):
        row = rows(solved["box"], "free")["V"]
        assert row["value"] == pytest.approx(6000, rel=1e-3)
        assert (row["units"], row["label"]) == ("l", "volume held")
        assert row["formula"]["str"] == "Q⋅H"
        assert row["ref"] is None

    def test_one_of_fixed_values_is_fixed_with_no_sensitivity(self, solved):
        row = rows(solved["box"], "fixed")["V_spare"]
        assert row["value"] == pytest.approx(0.6)
        assert row["sensitivity"] is None

    def test_another_name_for_a_variable_says_which(self):
        found = sections(load_example("uav").report(fmt="dict"))
        free = rows(found["mission.outbound.aero"], "free")
        assert free["tau"]["source"] == free["tau"]["ref"] == "aircraft.wing.tau"
        assert "wing.tau" not in free


GROWN = """\
model Part "Bounds a mass it is given."
  uses M: mass "mass"
  m0 = 2 [kg] "bare mass"
  c: M >= m0


model Reader "Only reads one."
  uses M: mass "mass"
  y [kg] "twice it"
  c: y >= 2*M


model Whole "Owns the mass and its allowance."
  minimize reader.y
  m [kg] growth 0.1 "mass"
  part = Part(M = m)
  reader = Reader(M = m)
"""


def test_an_allowance_shows_where_a_use_is_bounded(tmp_path):
    "As it would for the model's own variable, and only where it applies."
    model = build(tmp_path, GROWN)
    found = sections(model.report(model.solve(verbosity=0), fmt="dict"))
    assert constraints(found["part"]) == {"part.c": "M ≥ m0⋅(1 + f_growth_M)"}
    row = rows(found["part"], "fixed")["f_growth_M"]
    assert (row["value"], row["source"], row["ref"]) == (0.1, *["f_growth_m"] * 2)
    assert row["sensitivity"] == pytest.approx(0.1 / 1.1, rel=1e-3)
    assert not rows(found["reader"], "fixed")


class TestConstraints:
    def test_they_print_the_names_their_section_lists(self, crate):
        found = sections(crate.report(fmt="dict"))
        assert constraints(found["box.lid"]) == {"box.lid.volume": "V ≥ Q⋅t"}
        assert constraints(found["box"]) == {
            "box.holds": "V ≥ V_min",
            "box.thin": "lid.V ≤ V_spare",  # not V, which is the box's own
        }

    def test_another_models_named_expression_prints_expanded(self, crate):
        found = sections(crate.report(fmt="dict"))
        assert constraints(found[""])["room"] == "S⋅h ≥ a⋅b⋅h"

    def test_the_expanded_form_names_only_variables(self, crate):
        found = sections(crate.report(fmt="dict"))
        assert constraints(found["box.lid"], "expanded") == {
            "box.lid.volume": "V ≥ a⋅b⋅t_lid"
        }

    def test_a_growth_allowance_shows_where_the_math_applies_it(self):
        found = sections(load_example("air_tank").report(fmt="dict"))
        assert constraints(found["tank"])["tank.mass"].endswith("⋅(1 + f_growth_m)")

    def test_one_model_reads_the_same_wherever_it_is_placed(self):
        found = sections(load_example("uav").report(fmt="dict"))
        out, back = (
            {key.rpartition(".")[2]: text for key, text in constraints(s).items()}
            for s in (found["mission.outbound"], found["mission.inbound"])
        )
        assert out == back
        assert out["lift"].startswith("W ≤ q⋅")


@pytest.mark.parametrize("name", ["a", "d"], ids=["same name", "another name"])
def test_builds_whose_units_differ_both_report(tmp_path, name):
    "A name's units may change from one build to the next in a long-lived process."
    text = """\
    model Part
      uses Q: length
      y [m]
      c: y >= Q

    model Whole
      minimize part.y
      {0} [{1}]
      part = Part(Q = {0})
      least: {0} >= 2 [{1}]
    """
    for var, units in (("a", "m"), (name, "ft")):
        report = build(tmp_path, text.format(var, units)).report(fmt="dict")
        assert rows(sections(report)["part"], "free")["Q"]["units"] == units


def test_an_expression_dividing_by_zero_has_no_value(tmp_path):
    text = """\
    model Unused
      minimize x
      x [m]
      z = 0 [s]
      v [m/s] = x/z
      least: x >= 2 [m]
    """
    model = build(tmp_path, text)
    report = model.report(model.solve(verbosity=0), fmt="dict")
    assert rows(report, "free")["v"]["value"] is None


def test_the_text_report_marks_local_names(crate):
    text = crate.report(crate.solve(verbosity=0))
    assert "H [h]" in text
    assert "volume held  = Q⋅H" in text


def test_the_ir_holds_only_variables(crate):
    ir = crate.to_ir()
    assert not {"box.Q", "box.H", "box.t", "box.V", "box.V_spare"} & set(
        ir["variables"]
    )
    assert "'box.V'" not in str(ir["constraints"])
