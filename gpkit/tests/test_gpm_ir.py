"What a GPM model's IR says about its source: definitions, choices and positions."

import json

import pytest

from gpkit import Model, Var, units
from gpkit.gpm import load
from gpkit.tests.test_catalog import load_catalog
from gpkit.tests.test_gpm_build import MATERIALS, build
from gpkit.tests.test_gpm_parse import FIRST_LOOK

GPM_EXAMPLES = [entry for entry in load_catalog(__file__) if "gpm" in entry]


def line_of(text, written):
    "The line of text that starts with written, counted from 1."
    lines = [line.strip() for line in text.splitlines()]
    return next(i for i, line in enumerate(lines, 1) if line.startswith(written))


def names(gpm, key):
    "A definition's names, its parents' merged in: the join a reader makes."
    entry = gpm["definitions"][key]
    inherited = names(gpm, entry["extends"]) if "extends" in entry else {}
    return {**inherited, **entry["names"]}


def nodes(tree):
    yield tree
    for child in tree["children"]:
        yield from nodes(child)


@pytest.fixture(name="ir")
def fixture_ir(tmp_path):
    "The spec's first example."
    return build(tmp_path, FIRST_LOOK, materials=MATERIALS).to_ir()


@pytest.mark.parametrize("entry", GPM_EXAMPLES, ids=[e["id"] for e in GPM_EXAMPLES])
def test_every_ref_joins_a_written_name(entry):
    """A node's instance_id and a name its definition writes give each ref it holds,
    a vector's with its shape after #."""
    ir = load(entry["gpm"], entry.get("model")).to_ir()
    gpm = ir["gpm"]
    for node in nodes(ir["model_tree"]):
        iid = node["instance_id"]
        written = names(gpm, node["definition"])
        refs = [ir["variables"][r].get("veckey_ref", r) for r in node["variables"]]
        for ref in refs + node["constraints"]:
            name = (ref[len(iid) + 1 :] if iid else ref).partition("#")[0]
            assert name in written or (not iid and name in gpm.get("consts", {}))


class TestDefinitions:
    def test_files_relative_to_the_loaded_files_first(self, ir):
        assert ir["gpm"]["files"] == ["main.gpm", "materials.gpm"]

    def test_the_root_is_a_definition_like_any_other(self, ir):
        assert ir["model_tree"]["definition"] == "main::AirStore"
        store = ir["gpm"]["definitions"]["main::AirStore"]
        assert store["lines"][0] == line_of(FIRST_LOOK, "model AirStore")

    def test_each_name_by_kind_and_line(self, ir):
        tank = ir["gpm"]["definitions"]["main::SphericalTank"]
        store = ir["gpm"]["definitions"]["main::AirStore"]
        assert tank["lines"] == [
            line_of(FIRST_LOOK, "model SphericalTank"),
            line_of(FIRST_LOOK, "mass: m >= wall.rho"),
        ]
        assert tank["description"] == "A spherical pressure vessel."
        assert [tank["names"][k][0] for k in ("V", "r", "SF", "wall")] == [
            "use",
            "free",
            "data",
            "submodel",
        ]
        assert [store["names"][k][0] for k in ("Tank", "m_air", "V")] == [
            "param",
            "data",
            "expression",
        ]
        assert tank["names"]["asme_range"] == ["group", line_of(FIRST_LOOK, "loose")]
        assert tank["names"]["asme_range[1]"] == [
            "constraint",
            line_of(FIRST_LOOK, "p <= 0.665"),
        ]

    def test_only_what_the_root_reaches(self, tmp_path):
        text = FIRST_LOOK.replace(
            "model AirStore", "model Unused\n  x [m]\n\nmodel AirStore"
        )
        gpm = build(tmp_path, text, materials=MATERIALS).to_ir()["gpm"]
        assert "main::Unused" not in gpm["definitions"]

    def test_a_computed_values_inputs(self, tmp_path):
        computed = "  computed RT [J/kg] = R_air*T\n  rho [kg/m^3] = p"
        text = FIRST_LOOK.replace("  rho [kg/m^3] = p", computed)
        store = build(tmp_path, text, materials=MATERIALS).to_ir()["gpm"]
        store = store["definitions"]["main::AirStore"]
        assert store["names"]["RT"][0] == "computed"
        assert store["inputs"] == {"RT": ["R_air", "T"]}

    def test_a_computed_values_const_is_named_by_its_ref(self, tmp_path):
        "not by what the file that reads it calls the import"
        main = 'import "moon.gpm" as luna\nconst t = 2 [s]\nmodel A\n  minimize v\n'
        main += "  v [m/s]\n  computed k [m/s] = luna::g*t\n  c: v >= k\n"
        gpm = build(tmp_path, main, moon="const g = 2 [m/s^2]\n").to_ir()["gpm"]
        assert gpm["definitions"]["main::A"]["inputs"] == {"k": ["moon::g", "main::t"]}
        assert set(gpm["consts"]) == {"moon::g", "main::t"}

    def test_a_child_writes_only_its_own_names(self, tmp_path):
        text = FIRST_LOOK.replace(
            "model AirStore",
            "model Welded extends SphericalTank\n"
            "  override asme_range.wide: t <= r\n"
            "  e = 0.8\n\n"
            "model AirStore",
        ).replace(
            "  loose asme_range:\n", "  loose asme_range:\n    wide: t <= 0.5*r\n"
        )
        text = text.replace(
            "param Tank: SphericalTank = SphericalTank",
            "param Tank: SphericalTank = Welded",
        )
        ir = build(tmp_path, text, materials=MATERIALS).to_ir()
        welded = ir["gpm"]["definitions"]["main::Welded"]
        assert welded["extends"] == "main::SphericalTank"
        assert set(welded["names"]) == {"asme_range.wide", "e"}
        assert "tank.asme_range.wide" in ir["constraints"]

    def test_an_objective_is_no_name(self, tmp_path):
        text = """\
            model Aircraft
              W [N]
              floor: W >= 100 [N]
            model Top
              minimize aircraft.W
              aircraft = Aircraft()
            """
        ir = build(tmp_path, text).to_ir()
        assert ir["gpm"]["definitions"]["main::Top"]["names"] == {
            "aircraft": ["submodel", 6]
        }

    def test_a_python_model_has_none(self):
        "even with a variable named gpm"

        class Pump(Model):
            gpm = Var("gal/min", "flow")

            def setup(self):
                return [self.gpm >= 1 * units("gal/min")]

        assert "gpm" not in Pump().to_ir()

    def test_each_ir_is_its_own(self, ir, tmp_path):
        model = build(tmp_path, FIRST_LOOK, materials=MATERIALS)
        first = model.to_ir()
        first["gpm"]["definitions"].clear()
        first["model_tree"]["children"][0]["bindings"]["V"] = "changed"
        second = model.to_ir()
        assert second["gpm"] == ir["gpm"]
        assert second["model_tree"]["children"][0]["bindings"]["V"] == "V"


class TestParams:
    TANKS = """\
        model Vessel
          uses V: volume
          m [kg]
        model Spherical extends Vessel
          mass: m >= 1 [kg/m^3]*V
        model Cylindrical extends Vessel
          L [m]
          mass: m >= 2 [kg/m^3]*V
          long: L >= 1 [m]
        model Payload
          uses V: volume
          m [kg]
        model Store
          minimize tank.m
          param Tank: Vessel = Spherical
          param N: integer = 2
          V = 1 [m^3]
          tank = Tank(V = V)
          total: tank.m <= 10 [kg]
        """

    def test_every_model_of_its_type_default_first(self, tmp_path):
        ir = build(tmp_path, self.TANKS).to_ir()
        store = ir["gpm"]["definitions"]["main::Store"]
        assert store["params"] == {
            "Tank": ["main::Spherical", "main::Vessel", "main::Cylindrical"]
        }  # the base is listed though nothing bounds its m
        # Payload has every name Store uses, but it is no Vessel: a choice is a variant
        assert ir["model_tree"]["params"] == {"Tank": "main::Spherical"}
        assert "main::Cylindrical" in ir["gpm"]["definitions"]

    def test_no_model_its_type_extends(self, tmp_path):
        "The type is where the choices start, whatever it extends."
        text = """\
            model Spherical
              uses V: volume
              m [kg]
              mass: m >= 1 [kg/m^3]*V
            model Welded extends Spherical
              override mass: m >= 1.2 [kg/m^3]*V
            model Strapped extends Welded
              override mass: m >= 1.1 [kg/m^3]*V
            model Store
              minimize tank.m
              param Tank: Welded = Strapped
              V = 1 [m^3]
              tank = Tank(V = V)
            """
        store = build(tmp_path, text).to_ir()["gpm"]["definitions"]["main::Store"]
        assert store["params"] == {"Tank": ["main::Strapped", "main::Welded"]}

    def test_a_param_nothing_places(self, tmp_path):
        "A choice not taken still lists its own params' choices: what it would bring."
        text = """\
            model Fixed
              D [N]
              drag: D >= 1 [N]
            model Lumped
              param Aero: Fixed = Fixed
              W [N]
              weight: W >= 1 [N]
            model Boom extends Lumped
              override weight: W >= 2 [N]
            model Gas
              minimize W
              param Tail: Lumped = Boom
              tail = Tail()
              W [N]
              total: W >= tail.W
            """
        defs = build(tmp_path, text).to_ir()["gpm"]["definitions"]
        assert defs["main::Lumped"]["params"] == {"Aero": ["main::Fixed"]}

    def test_a_model_never_fills_its_own_param(self, tmp_path):
        "The owner declares the name its param is read for, but isn't a variant."
        text = """\
            model Lumped
              W [N]
              floor: W >= 1 [N]
            model Gas
              minimize W
              param Tail: Lumped = Lumped
              tail = Tail()
              W [N]
              total: W >= tail.W
            """
        gas = build(tmp_path, text).to_ir()["gpm"]["definitions"]["main::Gas"]
        assert gas["params"] == {"Tail": ["main::Lumped"]}

    def test_only_models_are_chosen(self, tmp_path):
        "A param that is a number shows in what it shapes."
        ir = build(tmp_path, self.TANKS).to_ir()
        assert ir["model_tree"]["params"] == {"Tank": "main::Spherical"}
        json.dumps(ir)

    def test_placed_through_a_path(self, tmp_path):
        "A param placed by another model, as wing.Aero(...), is read there."
        text = """\
            model Drag
              uses S: area
              D [N]
              drag: D >= 1 [N/m^2]*S
            model Lift
              uses S: area
            model Wing
              param Aero: Drag = Drag
              S = 2 [m^2]
            model Flight
              uses wing: Wing
              aero = wing.Aero(S = wing.S)
              D [N]
              drag: D >= aero.D
            model Top
              minimize flight.D
              wing = Wing()
              flight = Flight(wing = wing)
            """
        ir = build(tmp_path, text).to_ir()
        wing = ir["gpm"]["definitions"]["main::Wing"]
        assert wing["params"] == {"Aero": ["main::Drag"]}  # Flight reads D
        flight = ir["model_tree"]["children"][1]
        assert flight["bindings"] == {"wing": "wing"}
        assert flight["children"][0]["bindings"] == {"S": "wing.S"}

    def test_chosen_from_above_is_a_setting(self, tmp_path):
        text = self.TANKS.replace("          minimize tank.m\n", "").rstrip(" ") + (
            "        model Top\n"
            "          minimize store.tank.m\n"
            "          store = Store()\n"
            "          store.Tank = Cylindrical\n"
        )
        ir = build(tmp_path, text).to_ir()
        assert ir["model_tree"]["children"][0]["params"]["Tank"] == (
            "main::Cylindrical"
        )
        line = line_of(text, "store.Tank = Cylindrical")
        assert ir["gpm"]["settings"]["store.Tank"] == ["main.gpm", line]


class TestSettingsAndBindings:
    def test_a_use_bound_to_an_expression_and_a_variable(self, ir):
        (tank,) = ir["model_tree"]["children"]
        assert tank["definition"] == "main::SphericalTank"
        assert tank["bindings"] == {"V": "V", "p": "p"}  # V is an expression
        assert "V" not in ir["variables"] and "p" in ir["variables"]

    def test_a_default_is_no_setting(self, ir):
        assert "settings" not in ir["gpm"]

    def test_the_outermost_setting_wins(self, tmp_path):
        text = FIRST_LOOK.replace(
            "  tank = Tank(V = V, p = p)\n",
            "  tank = Tank(V = V, p = p)\n  tank.SF = 1.4\n",
        )
        settings = build(tmp_path, text, materials=MATERIALS).to_ir()["gpm"]["settings"]
        assert settings["tank.SF"] == ["main.gpm", line_of(text, "tank.SF = 1.4")]
        text += "model Top\n  minimize store.m\n  store = AirStore()\n"
        text += "  store.tank.SF = 1.6\n"
        model = build(tmp_path, text, "Top", materials=MATERIALS)
        settings = model.to_ir()["gpm"]["settings"]
        assert settings["store.tank.SF"] == ["main.gpm", line_of(text, "store.tank")]

    def test_an_element_set_above_its_vector(self, tmp_path):
        text = "model A\n  x(2)\n  y\n  c: y >= sum(x)\n"
        text += "model B\n  a = A()\n  a.x = [1, 2]\n"
        text += "model C\n  b = B()\n  b.a.x[0] = 3\n  minimize b.a.y\n"
        settings = build(tmp_path, text).to_ir()["gpm"]["settings"]
        assert settings == {
            "b.a.x[0]#2": ["main.gpm", line_of(text, "b.a.x[0]")],
            "b.a.x#2": ["main.gpm", line_of(text, "a.x = [1, 2]")],
        }

    def test_an_imported_file_outside_the_loaded_files_folder(self, tmp_path):
        (tmp_path / "lib").mkdir()
        (tmp_path / "lib" / "materials.gpm").write_text(MATERIALS)
        (tmp_path / "app").mkdir()
        text = FIRST_LOOK.replace('"materials.gpm"', '"../lib/materials.gpm"')
        (tmp_path / "app" / "main.gpm").write_text(text)
        gpm = load(tmp_path / "app" / "main.gpm").to_ir()["gpm"]
        assert gpm["files"] == ["main.gpm", "../lib/materials.gpm"]
        assert "../lib/materials::Aluminum" in gpm["definitions"]


def test_each_element_of_an_array():
    pipeline = next(e for e in GPM_EXAMPLES if e["id"] == "pipeline")
    ir = load(pipeline["gpm"]).to_ir()
    points = [n for n in ir["model_tree"]["children"] if "array" in n]
    assert [p["instance_id"] for p in points] == ["points[0]", "points[1]", "points[2]"]
    assert all(p["array"] == ["points", 3] for p in points)
    assert points[0]["bindings"] == {"pipe": "pipe", "pump": "pump", "fluid": "water"}
    line = ir["gpm"]["definitions"]["gpkit/examples/pipeline::Pipeline"]["names"][
        "points"
    ][1]
    assert ir["gpm"]["settings"]["points[1].Q"] == ["gpkit/examples/pipeline.gpm", line]
