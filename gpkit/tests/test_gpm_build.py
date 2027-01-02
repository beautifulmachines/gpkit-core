"GPM files to solvable Models: paths, values from above, and build errors."

import textwrap

import pytest

from gpkit.exceptions import VariableNotFound
from gpkit.gpm import GPMError, load
from gpkit.tests.test_gpm_parse import FIRST_LOOK

MATERIALS = """\
model Aluminum "6061-T6 aluminum."
  sigma = 240 [MPa] "yield strength"
  rho = 2700 [kg/m^3] "density"
"""


def build(tmp_path, text, model=None, settings=None, **files):
    """The Model text describes, the one named or its one with an objective, with
    files it may import written beside it."""
    for name, body in {"main": text, **files}.items():
        (tmp_path / f"{name}.gpm").write_text(textwrap.dedent(body))
    return load(tmp_path / "main.gpm", model, settings=settings)


def cost(model):
    return model.solve(verbosity=0).cost.magnitude


@pytest.fixture(name="store")
def fixture_store(tmp_path):
    "The spec's first example."
    return build(tmp_path, FIRST_LOOK, materials=MATERIALS)


class TestFirstLook:
    def test_it_solves(self, store):
        "V = m_air/rho, a sphere holds V, and its wall carries p at SF."
        assert cost(store) == pytest.approx(31.226, rel=1e-3)

    def test_refs_are_paths(self, store):
        ir = store.to_ir()
        assert {"m", "m_air", "tank.r", "tank.SF", "tank.wall.rho"} <= set(
            ir["variables"]
        )
        assert set(ir["constraints"]) == {
            "mass",
            "tank.volume",
            "tank.stress",
            "tank.asme_range[0]",
            "tank.asme_range[1]",
            "tank.gauge",
            "tank.mean_radius",
            "tank.mass",
        }

    def test_the_tree_keeps_each_model_and_its_description(self, store):
        tree = store.to_ir()["model_tree"]
        (tank,) = tree["children"]
        assert (tree["class"], tank["class"], tank["children"][0]["class"]) == (
            "AirStore",
            "SphericalTank",
            "Aluminum",
        )
        report = store.report(fmt="dict")
        assert report["children"][0]["description"] == "A spherical pressure vessel."

    def test_a_literal_is_a_constant_with_a_sensitivity(self, store):
        sol = store.solve(verbosity=0)
        assert sol.sens.variables["tank.SF"] == pytest.approx(0.685, rel=1e-3)
        # a thin wall's mass doesn't depend on pressure; the thick-wall term adds a little
        assert 0 < sol.sens.variables["p"] < 0.01


class TestValues:
    def test_a_model_sets_a_value_inside_a_submodel(self, tmp_path):
        text = FIRST_LOOK + "  tank.SF = 3\n"
        stricter = build(tmp_path, text, materials=MATERIALS)
        assert cost(stricter) == pytest.approx(52.77, rel=1e-3)

    def test_an_argument_sets_an_owned_variable(self, tmp_path):
        text = FIRST_LOOK.replace("Tank(V = V, p = p)", "Tank(V = V, p = p, SF = 3)")
        assert cost(build(tmp_path, text, materials=MATERIALS)) == pytest.approx(
            52.77, rel=1e-3
        )

    def test_a_setting_chooses_a_model_param(self, tmp_path):
        "A tank whose wall weighs half as much: its 21.23 kg becomes 10.61."
        light = """\
            model LightTank extends SphericalTank
              override mass: m >= 0.5*wall.rho*(4*pi*r_m^2*t + pi*t^3/3)
            """
        text = FIRST_LOOK + textwrap.dedent(light)
        settings = {"Tank": "LightTank"}
        model = build(tmp_path, text, settings=settings, materials=MATERIALS)
        assert cost(model) == pytest.approx(20.613, rel=1e-3)
        assert model.to_ir()["model_tree"]["children"][0]["class"] == "LightTank"


class TestDeclarations:
    def test_declarations_are_order_independent(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model M
              floor: x >= k*y
              k = 2
              y = 3 [m]
              x [m]
              minimize x
            """,
        )
        assert cost(model) == pytest.approx(6, rel=1e-4)

    def test_a_list_literal_is_vector_data(self, tmp_path):
        text = "model M\n  minimize y\n  x = [1, 2] [m]\n  y [m]\n  c: y >= sum(x)\n"
        assert cost(build(tmp_path, text)) == pytest.approx(3)

    @pytest.mark.parametrize(
        ("expr", "value"),
        [
            ("3/2", 1.5),
            ("2*400 [m]", 800),
            ("2*pi", 6.28319),
            ("N/2", 2),
            ("N*3 [m]", 12),
        ],
    )
    def test_numbers_and_params_are_data(self, tmp_path, expr, value):
        "It has its value until one is set from above, as k = 1.5 does."
        units = "[m]" if "[m]" in expr else ""
        text = (
            f"model M\n  param N: integer = 4\n  L = {expr}\n  x {units}\n  c: x >= L\n"
        )
        text += "  minimize x\n"
        model = build(tmp_path, text)
        assert model.to_ir()["variables"]["L"]["kind"] == "fixed"
        assert cost(model) == pytest.approx(value, rel=1e-4)
        assert cost(
            build(tmp_path, text, settings={"L": f"5 {units}"})
        ) == pytest.approx(5)

    @pytest.mark.parametrize("name", ["sum", "linspace"])
    def test_a_built_ins_name_may_be_a_variables(self, tmp_path, name):
        text = f"model M\n  {name} [m]\n  y [m] = 2*{name}\n  lo: {name} >= 3 [m]\n"
        text += "  x [m]\n  c: x >= y\n  minimize x\n"
        assert cost(build(tmp_path, text)) == pytest.approx(6, rel=1e-4)

    def test_a_param_may_be_an_exponent_or_written_with_pi(self, tmp_path):
        text = "model M\n  param e: number = 2/3\n  param a: number = 2*pi\n  k = 8^e*a\n  x\n"
        text += "  c: x >= k\n  minimize x\n"
        assert cost(build(tmp_path, text)) == pytest.approx(25.1327, rel=1e-4)

    def test_a_size_may_come_from_a_list(self, tmp_path):
        for size in ("sum([1, 2])", "[3, 4][0]"):
            text = f"model M\n  x({size}) [m]\n  c: x >= 1 [m]\n  minimize sum(x)\n"
            assert cost(build(tmp_path, text)) == pytest.approx(3, rel=1e-4)

    @pytest.mark.parametrize("given", ["g", "v", "4 [m]"])
    def test_a_number_param_takes_only_a_number(self, tmp_path, given):
        text = f"""\
            const g = 10
            model Part
              param k: integer = 3
              w = 2*k
              x
              c: x >= w
            model M
              v = 5
              part = Part(k = {given})
              minimize part.x
            """
        with pytest.raises(GPMError, match="param k has type integer, and") as err:
            build(tmp_path, text, "M")
        assert err.value.line == 9

    def test_what_reads_a_const_is_an_expression(self, tmp_path):
        text = "const g = 10 [m/s^2]\nmodel M\n  w [N] = 2 [kg]*g\n  x [N]\n"
        text += "  c: x >= w\n  minimize x\n"
        assert cost(build(tmp_path, text)) == pytest.approx(20, rel=1e-4)
        with pytest.raises(GPMError, match="w is an expression: set its inputs"):
            build(tmp_path, text, settings={"w": "5 [N]"})

    def test_a_vector_sized_by_a_param(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model Legs
              minimize total
              param N: integer = 3
              d(N) [m]
              total [m]
              each: d >= 2 [m]
              sum: total >= sum(d)
            """,
        )
        assert cost(model) == pytest.approx(6, rel=1e-4)

    def test_one_element_given_a_value_and_a_zero_drops_its_terms(self, tmp_path):
        "A boundary value: the chain starts from x[0] = 0, so x[3] is 3 steps."
        model = build(
            tmp_path,
            """\
            model Chain
              minimize x[-1]
              x(4) [m]
              x[0] = 0 [m]
              step: x[1:] >= x[:-1] + 1 [m]
            """,
        )
        assert cost(model) == pytest.approx(3, rel=1e-4)

    def test_an_element_value_may_call_a_built_in(self, tmp_path):
        "A call on the right of x[i] = sets a value; only name(N) = places an array."
        text = "model M\n  minimize sum(x)\n  x(2) [m]\n  x[0] = sum([1, 2] [m])\n"
        text += "  floor: x >= 1 [m]\n"
        assert cost(build(tmp_path, text)) == pytest.approx(4, rel=1e-4)

    @pytest.mark.parametrize(
        ("inner", "path", "value", "total"),
        [
            ("x = [5, 5, 5] [m]", "x[0]", "1 [m]", 14),
            ("x = [5, 5, 5] [m]", "x[-1]", "1 [m]", 14),
            ("x = [5, 5, 5] [m]", "x", "2 [m]", 9),
            ("x[0] = 1 [m]", "x", "[5, 5, 5] [m]", 18),
        ],
    )
    def test_each_element_takes_its_outermost_value(
        self, tmp_path, inner, path, value, total
    ):
        text = "model Chain\n  x(3) [m]\n  y(3) [m]\n  step: y >= x + 1 [m]\n"
        text += f"model Holder\n  chain = Chain()\n  chain.{inner}\n"
        text += "model Top\n  holder = Holder()\n  minimize sum(holder.chain.y)\n"
        path = f"holder.chain.{path}"
        given = build(tmp_path, text, settings={path: value})
        assert cost(given) == pytest.approx(total, rel=1e-4)
        written = build(tmp_path, text + f"  {path} = {value}\n")
        assert cost(written) == pytest.approx(total, rel=1e-4)

    @pytest.mark.parametrize(
        ("k", "value", "match"),
        [
            ("k(3) [m]", "[1, 2] [m]", r"k has shape \(3,\), not \(2,\)"),
            ("k(3) [m]", "[1, 2, 3, 4] [m]", r"k has shape \(3,\), not \(4,\)"),
            ("k = 1 [m]", "[1, 2] [m]", r"k has shape \(\), not \(2,\)"),
        ],
    )
    def test_a_value_has_its_variables_shape(self, tmp_path, k, value, match):
        text = f"model M\n  {k}\n  D [m]\n  c: D >= k\n  minimize D\n"
        assert cost(build(tmp_path, text, settings={"k": "5 [m]"})) == pytest.approx(5)
        with pytest.raises(GPMError, match=rf"settings\['k'\]: {match}"):
            build(tmp_path, text, settings={"k": value})

    @pytest.mark.parametrize("route", ["argument", "line", "setting"])
    @pytest.mark.parametrize(
        ("path", "value", "result"),
        [
            ("L", "50 [cm]", 6.5),
            ("L", "0 [cm]", 6),
            ("L", "5", "L must have the dimensions"),
            ("L", "0", "L must have the dimensions"),
            ("L", "0 [kg]", "L must have the dimensions"),
            ("v", "[10, 20, 30] [cm]", 1.6),
            ("v", "[1, 2, 3]", "v must have the dimensions"),
            ("v", "[1 [m], 50 [cm], 2 [m]]", "a list's units follow it"),
            ("v", "2 [kg]", "v must have the dimensions"),
            ("v[0]", "50 [cm]", 6.5),
            ("v[0]", "5", "v must have the dimensions"),
            ("v[0]", "0 [kg]", "v must have the dimensions"),
            ("n", "2", 8),
            ("n", "50 [cm/m]", 6.5),
            ("n", "0 [m]", "n must have the dimensions"),
            ("n", "b/b*(50 [cm])", "made of numbers, not b"),
        ],
    )
    def test_a_value_has_its_variables_dimensions(
        self, tmp_path, route, path, value, result
    ):
        "in any units, and reads no variable: result is the cost, or the error."
        if route == "argument" and path == "v[0]":
            pytest.skip("an argument sets a whole vector")
        text = "model A\n  L = 1 [m]\n  v = [1, 2, 3] [m]\n  n = 1\n  y [m]\n"
        text += "  c: y >= n*L + sum(v)\nmodel Top\n  minimize a.y\n  b = 1 [m]\n"
        given = f"{path} = {value}" if route == "argument" else ""
        text += f"  a = A({given})\n"
        text += f"  a.{path} = {value}\n" if route == "line" else ""
        settings = {f"a.{path}": value} if route == "setting" else None
        if not isinstance(result, str):
            model = build(tmp_path, text, settings=settings)
            assert cost(model) == pytest.approx(result, rel=1e-4)
            return
        with pytest.raises(GPMError, match=result) as err:
            build(tmp_path, text, settings=settings)
        assert err.value.line == {"argument": 10, "line": 11}.get(route)
        if route == "setting":
            assert f"settings['a.{path}']" in str(err.value)

    def test_groups_key_members_by_label_or_position(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model M
              minimize x
              x [m]
              bounds:
                x >= 1 [m]
                tight floor: x >= 2 [m]
            """,
        )
        assert set(model.to_ir()["constraints"]) == {"bounds[0]", "bounds.floor"}
        assert cost(model) == pytest.approx(2)

    def test_a_const_from_an_import(self, tmp_path):
        model = build(
            tmp_path,
            """\
            import "consts.gpm" as c
            model Drop
              minimize h
              h [m]
              t = 2 [s]
              fall: h >= c::g*t^2
            """,
            consts='const g = 9.81 [m/s^2] "gravity"\n',
        )
        assert cost(model) == pytest.approx(4 * 9.81)

    def test_two_files_may_each_define_a_const_of_one_name(self, tmp_path):
        "Each ref holds its file's name, whatever the import is called."
        model = build(
            tmp_path,
            """\
            import "earth.gpm"
            import "moon.gpm" as luna
            model Drop
              minimize h
              h [m]
              t = 2 [s]
              here: h >= earth::g*t^2
              there: h >= luna::g*t^2
            """,
            earth="const g = 10 [m/s^2]\n",
            moon="const g = 2 [m/s^2]\n",
        )
        assert cost(model) == pytest.approx(40)
        assert {"earth::g", "moon::g"} <= set(model.to_ir()["variables"])
        table = model.table(model.solve(verbosity=0))
        assert "earth::g" in table and "moon::g" in table
        assert "earth::g" in str(model)

    def test_a_const_is_shown_by_its_name_alone(self, tmp_path):
        text = "const g = 10 [m/s^2]\nmodel A\n  minimize h\n  h [m]\n"
        model = build(tmp_path, text + "  t = 2 [s]\n  c: h >= g*t^2\n")
        assert "main::g" in model.to_ir()["variables"]
        assert "::" not in model.table(model.solve(verbosity=0))
        assert "::" not in model.report()

    @pytest.mark.parametrize(
        ("main", "part", "where"),
        [
            ("  g [m]\n  c: x >= g\n", "", "main.gpm:7"),
            ("  c: x >= g\n", "  g = 1 [m]\n", "main.gpm:6"),
            ("  g = 1 [m]\n", "  c: x >= g\n", "main.gpm:6"),
            ("  b:\n    x >= g\n", "  g = 1 [m]\n", "main.gpm:7"),
            ("  c: x >= g*f_growth_x\n", "", "main.gpm:6"),
        ],
    )
    def test_a_name_that_is_also_a_const_is_refused(self, tmp_path, main, part, where):
        "Whichever file declares it, and in the child's file, where it can be fixed."
        consts = "const g = 10 [m]\nconst f_growth_x = 2\n"
        main = (
            f'import "part.gpm"\n{consts}model A extends part::P\n  minimize x\n{main}'
        )
        part = f"const g = 10 [m]\nmodel P\n  x [m] growth 0.1\n{part}"
        with pytest.raises(GPMError, match=f"{where}: .* is a const in .* and a name"):
            build(tmp_path, main, part=part)

    def test_an_unread_const_claims_no_name(self, tmp_path):
        "so a library that adds a const can't break a model that extends its own"
        part = "const g = 10 [m]\nmodel P\n  x [m]\n"
        main = 'import "part.gpm"\nmodel A extends part::P\n  minimize x\n'
        model = build(tmp_path, main + "  g = 1 [m]\n  c: x >= g\n", part=part)
        assert cost(model) == pytest.approx(1)

    def test_a_const_is_shown_with_its_file_beside_a_submodels_name(self, tmp_path):
        main = "const g = 2 [m]\nmodel A\n  minimize s.g\n  s = S()\n"
        main += "  c: s.g >= g\nmodel S\n  g [m]\n"
        model = build(tmp_path, main)
        assert "≥ main::g" in model.table(model.solve(verbosity=0))
        assert "≥ main::g" in str(model)


class TestImports:
    "file::Name is another file's definition; nothing else crosses between files."

    def test_a_missing_file_names_the_import_that_needs_it(self, tmp_path):
        part = '# the import is on line 2\nimport "gone.gpm" as p\n'
        with pytest.raises(GPMError) as err:
            build(tmp_path, 'import "part.gpm"\n', part=part)
        assert str(err.value) == "part.gpm:2: can't find gone.gpm"

    def test_an_import_that_names_no_file(self, tmp_path):
        (tmp_path / "folder.gpm").mkdir()
        for path in ("folder.gpm", "part.gpm/gone.gpm"):
            with pytest.raises(GPMError) as err:
                build(tmp_path, f'import "{path}" as p\n', part="# a file\n")
            assert str(err.value).endswith(f"main.gpm:1: can't find {path}")

    def test_a_missing_file_given_to_load(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "gone.gpm")

    @pytest.mark.parametrize("imported", [False, True])
    def test_a_file_that_isnt_utf8(self, tmp_path, imported):
        path = tmp_path / "bad.gpm"
        path.write_bytes(b"# \xff\n")
        if imported:
            path = tmp_path / "main.gpm"
            path.write_text('import "bad.gpm"\n')
        with pytest.raises(GPMError, match="UTF-8") as err:
            load(path)
        assert err.value.file == "bad.gpm"
        assert err.value.line is None

    def test_files_may_import_each_other(self, tmp_path):
        main = """\
            import "part.gpm"
            const rho = 2 [kg/m^3]
            model Shape
              V [m^3]
              size: V >= 3 [m^3]
            model Whole
              minimize part.m
              part = part::Part()
            """
        part = """\
            import "main.gpm"
            model Part
              m [kg]
              shape = main::Shape()
              mass: m >= main::rho*shape.V
            """
        assert cost(build(tmp_path, main, part=part)) == pytest.approx(6)

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("wall = Steel()", "Steel isn't defined: write tanks::Steel"),
            ("wall = tanks.Steel()", "tanks isn't defined: it is a file, whose"),
            ("wall = tanks::Iron()", "tanks::Iron isn't defined$"),
            ("wall = tank::Steel()", "tank::Steel isn't defined: write tanks::Steel"),
            ("rho = metals::rho", "metals::rho isn't defined$"),  # tanks imports it
        ],
    )
    def test_a_name_that_isnt_there(self, tmp_path, line, match):
        main = f'import "tanks.gpm"\nmodel A\n  minimize x\n  x [m]\n  {line}\n'
        tanks = 'import "metals.gpm"\n' + TANKS
        with pytest.raises(GPMError, match=match):
            build(tmp_path, main, tanks=tanks, metals="const rho = 1 [kg]\n")

    def test_two_imports_of_one_name(self, tmp_path):
        (tmp_path / "parts").mkdir()
        (tmp_path / "parts" / "a.gpm").write_text("const h = 1\n")
        main = 'import "a.gpm"\nimport "parts/a.gpm"{}\nmodel M\n  minimize x\n'
        main += "  x [-]\n  c: x >= {}\n"
        with pytest.raises(GPMError, match="main.gpm:2: two imports are named a"):
            build(tmp_path, main.format("", "a::g"), a="const g = 1\n")
        model = build(tmp_path, main.format(" as b", "a::g + b::h"), a="const g = 1\n")
        assert {"a::g", "parts/a::h"} <= set(model.to_ir()["variables"])


HEATER = """\
model Heater
  minimize P
  T_hot = 300 [K]
  T_cold = 290 [K]
  h = 2 [W/K] "conductance"
  computed dT [K] = T_hot - T_cold "temperature rise"
  P [W]
  loss: P >= h*dT
"""


class TestComputedValues:
    def test_it_is_evaluated_and_its_inputs_get_its_sensitivities(self, tmp_path):
        "dlog P/dlog T_hot = T_hot/dT = 30, and T_cold gets -29"
        model = build(tmp_path, HEATER)
        sol = model.solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(20)
        assert sol.sens.variables["T_hot"] == pytest.approx(30, rel=1e-6)
        assert sol.sens.variables["T_cold"] == pytest.approx(-29, rel=1e-6)
        dT = model.to_ir()["variables"]["dT"]
        assert (dT["kind"], dT["formula"]["op"]) == ("computed", "sub")

    def test_a_const_only_it_reads(self, tmp_path):
        part = "  k = 2\n  computed y = k*g\n  x\n  c: x >= y\n"
        text = f"const g = 10\nmodel A\n  minimize x\n{part}"
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(20)
        assert sol.sens.variables["g"] == pytest.approx(1)
        model.substitutions["g"] = 5
        assert cost(model) == pytest.approx(10)

        text = f"const g = 10\nmodel A\n  minimize b.x\n  b = B()\nmodel B\n{part}"
        model = build(tmp_path, text)
        assert cost(model) == pytest.approx(20)
        assert model.to_ir()["model_tree"]["variables"] == ["main::g"]

    def test_a_vector_only_it_reads_adds_no_free_variable(self, tmp_path):
        text = "model A\n  minimize x\n  v = [1, 2, 3]\n  computed y = sum(v)\n"
        model = build(tmp_path, text + "  x\n  c: x >= y\n")
        assert model.n_free == 1

    def test_the_report_lists_what_its_formula_reads(self, tmp_path):
        text = 'import "p.gpm"\nconst g = 10\nmodel A\n  minimize x\n'
        text += "  computed y = g*p::g\n  x\n  c: x >= y\n"
        model = build(tmp_path, text, p="const g = 3\n")
        y, *consts = model.report(model.solve(verbosity=0), "dict")["fixed_variables"]
        assert y["formula"]["str"] == "main::g⋅p::g"
        assert [c["name"] for c in consts] == ["main::g", "p::g"]
        assert [c["sensitivity"] for c in consts] == pytest.approx([1, 1])

    def test_the_report_prints_its_formula_in_its_models_names(self, tmp_path):
        text = "model A\n  minimize b.x\n  h = 3\n  b = B(q = h, u = 2*h)\n"
        text += "model B\n  uses q: dimensionless\n  uses u: dimensionless\n"
        text += "  computed y = q - u/4\n  x\n  c: x >= y\n"
        (b,) = build(tmp_path, text).report(fmt="dict")["children"]
        entries = {e["name"]: e for e in b["fixed_variables"]}
        assert entries["y"]["formula"]["str"] == "q - u/4"
        assert set(entries) == {"y", "q", "u"}

    def test_its_report_entry_shows_its_formula(self, tmp_path):
        "naming its inputs as their own entries do; no other entry has one"
        entries = build(tmp_path, HEATER).report(fmt="dict")["fixed_variables"]
        latex = {e["name"]: e["latex"] for e in entries}
        formulas = {e["name"]: e.get("formula") for e in entries}
        assert formulas.pop("dT") == {
            "str": "T_hot - T_cold",
            "latex": f"{latex['T_hot']} - {latex['T_cold']}",
        }
        assert set(formulas.values()) == {None}

    @pytest.mark.parametrize("change", ["given", "freed"])
    def test_its_formula_is_gone_once_it_no_longer_sets_the_value(
        self, tmp_path, change
    ):
        model = build(tmp_path, HEATER)
        dT = model.varkeys.resolve("dT")
        if change == "given":
            model.substitutions[dT] = 5
        else:
            model.free(dT)
        report = model.report(fmt="dict")
        entries = report["free_variables"] + report["fixed_variables"]
        (entry,) = [e for e in entries if e["name"] == "dT"]
        assert "formula" not in entry

    def test_one_computed_value_reads_another(self, tmp_path):
        "sqrt(dT*T_hot): dlog/dlog T_hot = (T_hot/dT + 1)/2 = 15.5"
        text = HEATER.replace(
            "loss: P >= h*dT", "computed g [K] = sqrt(dT*T_hot)\n  loss: P >= h*g"
        )
        sol = build(tmp_path, text).solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(2 * 3000**0.5)
        assert sol.sens.variables["T_hot"] == pytest.approx(15.5, rel=1e-6)

    @pytest.mark.parametrize(("start", "total"), [(1, 6), (0, 4.5)])
    def test_a_vector_from_linspace(self, tmp_path, start, total):
        model = build(
            tmp_path,
            f"""\
            model Rail
              minimize total
              param N: integer = 3
              L = 1 [m]
              x [ft] = L*linspace({start}, 3, N)
              total [m]
              sum: total >= sum(x)
            """,
        )
        assert cost(model) == pytest.approx(total)

    def test_a_setting_changes_it(self, tmp_path):
        model = build(tmp_path, HEATER, settings={"T_hot": "310 [K]"})
        assert cost(model) == pytest.approx(40)

    def test_one_that_isnt_positive_is_an_error_at_solve(self, tmp_path):
        model = build(tmp_path, HEATER, settings={"T_cold": "310 [K]"})
        with pytest.raises(ValueError, match="dT is -10 kelvin, which isn't positive"):
            model.solve(verbosity=0)

    def test_it_cant_be_set(self, tmp_path):
        with pytest.raises(GPMError, match="dT is computed: set its inputs"):
            build(tmp_path, HEATER, settings={"dT": "5 [K]"})

    def test_nor_can_one_element_of_a_computed_vector(self, tmp_path):
        text = """\
            model Rod
              x(3) [m]
              computed L [m] = diff(x)
              total [m]
              sum: total >= sum(L)
            model Top
              minimize rod.total
              rod = Rod()
              rod.x = [1, 2, 4] [m]
              rod.L[0] = 5 [m]
            """
        with pytest.raises(GPMError, match="L is computed: set its inputs"):
            build(tmp_path, text)

    def test_its_inputs_may_be_a_vector_given_whole(self, tmp_path):
        text = """\
            model Rod
              minimize total
              uses x(3): length
              computed L [m] = diff(x)
              total [m]
              sum: total >= sum(L)
            """
        model = build(tmp_path, text, settings={"x": "[1, 2, 4] [m]"})
        assert cost(model) == pytest.approx(3)

    def test_its_inputs_may_be_dimensionless(self, tmp_path):
        text = HEATER.replace('h = 2 [W/K] "conductance"', "k = 4\n  h = 1 [W/K]")
        text = text.replace("P >= h*dT", "P >= h*dT*s\n  computed s = sqrt(k)")
        assert cost(build(tmp_path, text)) == pytest.approx(20)


LAYERS = """\
model Rod
  param N: integer = 2
  x(N) [m]
  each: x >= 1 [m]
model A
  x [m]
  lo: x >= 1 [m]
model B extends A
  override lo: x >= 2 [m]
model Store
  param M: A = A
  part = M()
  rod = Rod()
model Top
  minimize total
  store = Store()
  total [m]
  sum: total >= store.part.x + sum(store.rod.x)
"""


RODS = """\
model Rod
  param N: integer = 1
  k = [1, 1]
  x
  c: x >= N*sum(k)
model Rack
  rods(2) = Rod()
  minimize sum(rods.x)
"""


class TestWhichSettingWins:
    "One model sets a thing once; a child's stands over its parent's, then outermost"

    @pytest.mark.parametrize(
        ("lines", "what"),
        [
            (["rods[0].N = 2", "rods[0].N = 3"], r"rods\[0\].N"),
            (["rods[0].k = 2", "rods[0].k = 3"], r"rods\[0\].k"),
            (["rods[0].k = [2, 2]", "rods[0].k[1] = 3"], r"rods\[0\].k\[1\]"),
            (["rods[0].k[1] = 2", "rods[0].k[-1] = 3"], r"rods\[0\].k\[1\]"),
            (["rods[1].k = 2", "rods[-1].k = 3"], r"rods\[1\].k"),
        ],
    )
    def test_a_model_sets_a_thing_once(self, tmp_path, lines, what):
        text = RODS + "".join(f"  {line}\n" for line in lines)
        with pytest.raises(GPMError, match=f"{what}.* is set twice: line 9") as err:
            build(tmp_path, text)
        assert err.value.line == 10

    @pytest.mark.parametrize("name", ["N", "k"])
    def test_an_argument_is_a_setting(self, tmp_path, name):
        text = RODS.replace("= Rod()", f"= Rod({name} = 2)")
        text += f"  rods[0].{name} = 3\n"
        with pytest.raises(GPMError, match=rf"rods\[0\].{name}.* is set twice"):
            build(tmp_path, text)

    def test_the_caller_sets_a_thing_once(self, tmp_path):
        given = {"rods[0].k": "2", "rods[0].k[0]": "3"}
        with pytest.raises(GPMError, match="is set twice: settings") as err:
            build(tmp_path, RODS, settings=given)
        assert "settings['rods[0].k[0]']" in str(err.value)

    def test_a_model_nothing_places_is_checked(self, tmp_path):
        text = RODS + "model Other\n  rod = Rod()\n  rod.N = 2\n  rod.N = 3\n"
        with pytest.raises(GPMError, match="rod.N is set twice"):
            build(tmp_path, text, "Rack")

    @pytest.mark.parametrize("name", ["N", "k"])
    @pytest.mark.parametrize("parent", ["Rod({} = 2)", "Rod()\n  rod.{} = 2"])
    @pytest.mark.parametrize("child", ["rod.{} = 3", "override rod = Rod({} = 3)"])
    def test_a_childs_setting_replaces_its_parents(self, tmp_path, name, parent, child):
        text = RODS + f"model P\n  rod = {parent.format(name)}\n"
        text += f"model C extends P\n  {child.format(name)}\n  minimize rod.x\n"
        assert cost(build(tmp_path, text, "C")) == pytest.approx(6)

    def test_a_placing_model_stands_over_a_child(self, tmp_path):
        text = RODS + "model P\n  rod = Rod()\n  rod.k = 2\n"
        text += "model C extends P\n  rod.k = 3\n"
        text += "model Top\n  c = C()\n  c.rod.k[0] = 5\n  minimize c.rod.x\n"
        assert cost(build(tmp_path, text, "Top")) == pytest.approx(8)


class TestSettingThroughAUse:
    "A model sets values only inside what it places."

    TEXT = """\
        model Wing
          param N: integer = 1
          S = 2
        model Drag
          uses wing: Wing
          uses d: dimensionless
          F
          c: F >= wing.S*wing.N*d
        model Top
          wing = Wing()
          d = 3
          drag = Drag(wing = wing, d = d)
          minimize drag.F
        """

    @pytest.mark.parametrize(
        ("path", "use"),
        [
            ("drag.d", "drag.d"),
            ("drag.wing.S", "drag.wing"),
            ("drag.wing.N", "drag.wing"),
        ],
    )
    def test_from_above(self, tmp_path, path, use):
        text = textwrap.dedent(self.TEXT)
        assert cost(build(tmp_path, text)) == pytest.approx(6)
        with pytest.raises(GPMError, match=f"{use} is a use: set what is bound"):
            build(tmp_path, text + f"  {path} = 5\n")
        with pytest.raises(GPMError, match=f"{use} is a use: set what is bound"):
            build(tmp_path, text, settings={path: "5"})

    def test_a_model_nothing_places_is_checked(self, tmp_path):
        text = textwrap.dedent(self.TEXT)
        text += "model Other\n  uses wing: Wing\n  wing.S = 5\n"
        with pytest.raises(GPMError, match="wing is a use: set what is bound"):
            build(tmp_path, text, "Top")

    @pytest.mark.parametrize(
        ("path", "why"),
        [("ps.d[0]", "ps.d is a use"), ("ps.j[0]", "j is an expression")],
    )
    def test_across_an_array(self, tmp_path, path, why):
        text = "model P\n  uses d: dimensionless\n  k = 1\n  j [-] = k\n  x\n"
        text += "  c: x >= d*j\nmodel Top\n  d = 3\n  ps(2) = P(d = d)\n"
        text += "  minimize sum(ps.x)\n"
        assert cost(build(tmp_path, text)) == pytest.approx(6)
        with pytest.raises(GPMError, match=why):
            build(tmp_path, text, settings={path: "5"})

    def test_a_part_by_another_name(self, tmp_path):
        text = textwrap.dedent(self.TEXT) + "  same = wing\n  same.S = 5\n"
        with pytest.raises(GPMError, match="same is another name for a part"):
            build(tmp_path, text)


class TestPaths:
    "A path reads only what a scope declares; a param is set by path from above"

    def test_a_path_never_falls_through_to_the_files_names(self, tmp_path):
        with pytest.raises(GPMError, match="store has no Rod"):
            build(tmp_path, LAYERS.replace("store.part.x +", "store.Rod.x +"))

    def test_the_default_choices(self, tmp_path):
        assert cost(build(tmp_path, LAYERS)) == pytest.approx(3)

    def test_a_model_param_chosen_two_levels_down(self, tmp_path):
        assert cost(build(tmp_path, LAYERS + "  store.M = B\n")) == pytest.approx(4)

    def test_an_integer_param_resizes_a_vector(self, tmp_path):
        text = LAYERS + "  store.rod.N = 4\n"
        assert cost(build(tmp_path, text)) == pytest.approx(5)

    def test_the_outermost_setter_wins(self, tmp_path):
        text = LAYERS.replace("  rod = Rod()", "  rod = Rod()\n  rod.N = 3")
        assert cost(build(tmp_path, text)) == pytest.approx(4)
        assert cost(build(tmp_path, text + "  store.rod.N = 5\n")) == pytest.approx(6)
        given = build(tmp_path, text, settings={"store.rod.N": "6"})
        assert cost(given) == pytest.approx(7)

    def test_setting_a_path_that_doesnt_exist(self, tmp_path):
        with pytest.raises(GPMError, match="store has no Q"):
            build(tmp_path, LAYERS + "  store.Q = 3\n")

    def test_the_outermost_value_wins(self, tmp_path):
        text = """\
            model Q
              x = 1 [m]
            model P
              q = Q()
              q.x = 2 [m]
            model Top
              minimize y
              p = P()
              p.q.x = 3 [m]
              y [m]
              c: y >= p.q.x
            """
        assert cost(build(tmp_path, text)) == pytest.approx(3)

    def test_a_param_is_set_by_the_path_it_is_placed_at(self, tmp_path):
        text = LAYERS.replace("rod = Rod()", "rods(2) = Rod()\n  rod = rods[1]")
        with pytest.raises(
            GPMError, match=r"set param N by its path: store\.rods\[1\]\.N"
        ):
            build(tmp_path, text + "  store.rods[-1].N = 4\n")

    def test_a_placed_submodel_takes_no_argument(self, tmp_path):
        text = LAYERS.replace("store = Store()", "store = Store(rod = 3)")
        with pytest.raises(GPMError, match="rod is placed in Store: it takes no value"):
            build(tmp_path, text)


class TestSubmodelTypes:
    "Each model is checked on its own, by the types it states, before any is built"

    MODELS = """\
model Pipe
  D = 0.1 [m]
model Lined extends Pipe
  t = 1 [mm]
model Pump
  P = 5 [W]
model Good
  minimize x
  x
  c: x >= 1
model Flow
  uses pipe: Pipe
  uses d: length
  v [m/s]
  speed: v >= 1 [m^3/s]/(pipe.D*d)
"""

    def raises(self, tmp_path, text, match, line):
        "A model Good doesn't place, added after MODELS, errs at its line."
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, self.MODELS + text, "Good")
        assert err.value.line == 15 + line

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("c: 1 >= pipe.Dia", "pipe has no Dia: its type is Pipe"),
            ("c: 1 >= pipe.t", "pipe has no t: its type is Pipe"),  # a Lined has
            ("y = (2*pipe.D)*pipe.Dia", "pipe has no Dia"),
            ("computed y = log(pipe.Dia)", "pipe has no Dia"),
            ("y(pipe.N) [m]", "pipe has no N"),
            ("pipe.Dia = 3 [m]", "pipe has no Dia"),
            ("minimize pipe.Dia", "pipe has no Dia"),
            ("c: 1 >= pipe.D.x", "pipe.D has no parts"),
            ("c: 1 >= nothing", "nothing isn't defined"),
            ("group:\n    pipe.Dia >= 1 [m]", "pipe has no Dia"),
        ],
    )
    def test_a_line_reads_what_a_parts_type_declares(self, tmp_path, line, match):
        at = 3 if line.startswith("group") else 2
        text = f"model Unused\n  uses pipe: Pipe\n  {line}\n"
        self.raises(tmp_path, text, match, at + 1)

    @pytest.mark.parametrize(
        ("given", "match"),
        [
            ("pipe = pipe", "uses d is never bound: Flow needs it"),
            ("pipe = pump, d = d", "pipe has type Pipe, and pump has type Pump"),
            ("pipe = Pipe, d = d", "pipe has type Pipe, and Pipe isn't one"),
            ("pipe = 2*d, d = d", r"pipe has type Pipe, and 2 \* d isn't one"),
            ("pipe = pipe, d = pump.P", r"dimensions of length, not \[W\]"),
            ("pipe = pipe, d = pump", "uses d takes a value, not pump"),
            ("pipe = pipe, d = d, e = d", "Flow has no e to set"),
            ("pipe, d = d", "arguments to a submodel are named"),
        ],
    )
    def test_a_placement_gives_each_use_what_it_needs(self, tmp_path, given, match):
        text = "model Unused\n  d = 1 [m]\n  pipe = Lined()\n  pump = Pump()\n"
        text += f"  flow = Flow({given})\n"
        self.raises(tmp_path, text, match, 5)

    def test_what_fits(self, tmp_path):
        "The type or what extends it, by any name for it, one per element or for all."
        text = "model Top\n  minimize sum(a.v) + b.v\n  pipes(2) = Lined()\n"
        text += "  first = pipes[0]\n  a(2) = Flow(pipe = pipes, d = pipes.D)\n"
        text += "  b = Flow(pipe = first, d = first.D)\n"
        model = build(tmp_path, self.MODELS + text, "Top")
        assert cost(model) == pytest.approx(300, rel=1e-4)

    @pytest.mark.parametrize(
        ("kind", "match"),
        [
            ("Tube", "Tube isn't defined"),
            ("lbf", "lbf is a unit: write its dimension, force"),
        ],
    )
    def test_a_type_that_names_nothing(self, tmp_path, kind, match):
        self.raises(tmp_path, f"model Unused\n  uses pipe: {kind}\n", match, 2)

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("override uses pipe: Lined", None),
            ("override uses pipe: Pump", "pipe must have type Pipe, or a narrower one"),
            ("override uses pipe: length", "pipe must have type Pipe"),
            ("override uses d: Pipe", "d must have the dimensions of length"),
            ("uses pump: Pump", "uses pump isn't in Flow: .* adds none"),
        ],
    )
    def test_a_child_narrows_a_use_and_never_adds_one(self, tmp_path, line, match):
        text = f"model Child extends Flow\n  {line}\n"
        if match is None:
            text += "  thick: v >= pipe.t/(1 [s])\n"
            assert cost(build(tmp_path, self.MODELS + text, "Good")) == pytest.approx(1)
        else:
            self.raises(tmp_path, text, match, 2)

    @pytest.mark.parametrize("pipe", ["Lined", "Pipe"])
    def test_a_choice_that_narrows_a_use_fits_what_it_is_given(self, tmp_path, pipe):
        "Every line fits the types it states; which models are chosen decides."
        text = "model LinedFlow extends Flow\n  override uses pipe: Lined\n"
        text += "model Plant\n  minimize flow.v\n  param Kind: Flow = LinedFlow\n"
        text += f"  param Of: Pipe = {pipe}\n  pipe = Of()\n"
        text += "  flow = Kind(pipe = pipe, d = pipe.D)\n"
        if pipe == "Lined":
            model = build(tmp_path, self.MODELS + text, "Plant")
            assert cost(model) == pytest.approx(100)
            return
        match = "LinedFlow needs pipe: Lined; Plant gives Pipe"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, self.MODELS + text, "Plant")
        assert err.value.line == 23

    @pytest.mark.parametrize(
        ("text", "names"),
        [
            ("model A\n  a = A()\n", "A -> A"),
            ("model A\n  b(2) = B()\n", "A -> B -> A"),
            ("model A\n  param K: B = B\n  b = K()\n", "A -> B -> A"),
        ],
    )
    def test_a_model_never_places_itself(self, tmp_path, text, names):
        "directly or through its submodels, whatever its params choose"
        text += "model B\n  a = A()\n"
        with pytest.raises(GPMError, match=f"A places itself: {names}"):
            build(tmp_path, self.MODELS + text, "Good")

    @pytest.mark.parametrize(
        ("default", "given", "settings", "loops"),
        [
            ("Leaf", "", {}, False),
            ("A", "K = Leaf", {}, False),
            ("A", "", {}, True),
            ("Leaf", "K = A", {}, True),
            ("Leaf", "", {"b.K": "A"}, True),
        ],
    )
    def test_a_choice_may_make_a_loop(self, tmp_path, default, given, settings, loops):
        "by default, by argument or by setting: what is chosen decides, not a default"
        text = f"""\
            model Base
            model Leaf extends Base
            model B
              param K: Base = {default}
              k = K()
            model A extends Base
              minimize x
              x
              c: x >= 1
              b = B({given})
            """
        if not loops:
            assert cost(build(tmp_path, text, "A", settings)) == pytest.approx(1)
            return
        with pytest.raises(GPMError, match=r"5: A places itself: A -> B -> A \(in b\)"):
            build(tmp_path, text, "A", settings)

    @pytest.mark.parametrize("kind", ["P", "Q"])
    def test_a_default_that_reads_itself_through_a_use(self, tmp_path, kind):
        text = f"model P\n  uses q: {kind}\n  param N: integer = q.N\n"
        text += "model Q\n  uses p: P\n  param N: integer = p.N\n"
        self.raises(tmp_path, text, "N depends on itself", 3)

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            ("2*5", "const k is a number, with its units"),
            ("(1/0) [m]", "division by zero"),
            ("[1, 2] [m]", "value is one number"),
        ],
    )
    def test_a_const_nothing_reads_is_checked(self, tmp_path, value, match):
        self.raises(tmp_path, f"const k = {value}\n", match, 1)

    @pytest.mark.parametrize(
        ("line", "fits"),
        [
            ("override pipe = Lined()", True),
            ("override pipe = Pump()", False),
            ("override same = lined", True),
            ("override same = pump", False),
            ("override same = d", False),
        ],
    )
    def test_an_override_keeps_a_parts_type_or_narrows_it(self, tmp_path, line, fits):
        text = "model Holder\n  pipe = Pipe()\n  lined = Lined()\n  pump = Pump()\n"
        text += "  d = 2\n  same = pipe\n"
        text += f"model Child extends Holder\n  {line}\n"
        if fits:
            assert cost(build(tmp_path, self.MODELS + text, "Good")) == pytest.approx(1)
        else:
            match = "must have type Pipe, or a narrower one"
            self.raises(tmp_path, text, match, 8)

    @pytest.mark.parametrize("line", ["pipes = Pipe()", "pipes(3) = Pipe()"])
    def test_an_override_keeps_how_many_parts(self, tmp_path, line):
        text = "model Holder\n  pipes(2) = Pipe()\n  y [m] = pipes[1].D\n"
        text += f"model Child extends Holder\n  override {line}\n"
        self.raises(tmp_path, text, "override pipes must have the same shape", 5)

    @pytest.mark.parametrize("old", ["s", "s = 3", "s [-] = x + 1", "computed s = n"])
    def test_a_value_never_becomes_a_part(self, tmp_path, old):
        text = f"model Holder\n  pipe = Pipe()\n  n = 2\n  x\n  {old}\n"
        text += "model Child extends Holder\n  override s = pipe\n"
        self.raises(tmp_path, text, "override s must be a variable", 7)

    def test_a_choice_whose_use_its_type_lacks(self, tmp_path):
        "The placement is named, not a line inside the choice."
        text = "interface Runs\n  uses pipe: Pipe\n  v: speed\n"
        text += "model Hot implements Runs\n  uses pipe: Pipe\n  uses T: temperature\n"
        text += "  v [m/s]\n  c: v >= 1 [m/s/K]*T\n"
        text += "model Plant\n  minimize flow.v\n  param Kind: Runs = Hot\n"
        text += "  pipe = Pipe()\n  flow = Kind(pipe = pipe)\n"
        match = "Hot needs T: temperature; Plant doesn't give it"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, self.MODELS + text, "Plant")
        assert err.value.line == 15 + 13

    def test_a_model_may_be_placed_in_many_places(self, tmp_path):
        text = "model Two\n  a = Pipe()\n  b = Pipe()\nmodel Three\n  c = Two()\n"
        text += "  d = Pipe()\n"
        assert cost(build(tmp_path, self.MODELS + text, "Good")) == pytest.approx(1)


class TestObjectives:
    "A model states one, as a default; only the root's counts"

    TEXT = """\
        model Aircraft
          minimize W
          W [N]
          floor: W >= 100 [N]
        model Mission
          uses aircraft: Aircraft
          fuel [N]
          burn: fuel >= 0.2*aircraft.W
        model Flight
          minimize mission.fuel
          aircraft = Aircraft()
          mission = Mission(aircraft = aircraft)
        """

    def test_a_root_of_parts_side_by_side(self, tmp_path):
        "as atop a component and performance split; Aircraft's objective is ignored"
        model = build(tmp_path, self.TEXT, "Flight")
        assert cost(model) == pytest.approx(20)
        assert type(model).__name__ == "Flight"
        assert set(model.to_ir()["constraints"]) == {
            "aircraft.floor",
            "mission.burn",
        }

    def test_values_are_set_by_path(self, tmp_path):
        model = build(tmp_path, self.TEXT + "  aircraft.W = 200 [N]\n", "Flight")
        assert cost(model) == pytest.approx(40)

    def test_a_child_inherits_it_or_states_its_own(self, tmp_path):
        text = textwrap.dedent(self.TEXT)
        text += "model Heavy extends Flight\n  aircraft.W = 200 [N]\n"
        assert cost(build(tmp_path, text, "Heavy")) == pytest.approx(40)
        text += "model Total extends Flight\n  minimize aircraft.W + mission.fuel\n"
        assert cost(build(tmp_path, text, "Total")) == pytest.approx(120)

    def test_one_per_model(self, tmp_path):
        text = self.TEXT + "  minimize aircraft.W\n"
        with pytest.raises(GPMError, match="a model has one minimize or maximize"):
            build(tmp_path, text, "Flight")

    def test_a_root_with_none(self, tmp_path):
        with pytest.raises(GPMError, match="Mission has no objective"):
            build(tmp_path, self.TEXT, "Mission")
        with pytest.raises(GPMError, match="expected one model with an objective"):
            build(tmp_path, "model M\n  x [m]\n")

    def test_an_inherited_objective_counts_toward_the_default_root(self, tmp_path):
        parent = "model A\n  minimize x\n  x [m]\n  c: x >= 1 [m]\n"
        child = 'import "a.gpm" as a\nmodel B extends a::A\n'
        assert cost(build(tmp_path, child, a=parent)) == pytest.approx(1)
        with pytest.raises(GPMError, match="found A, B: name one"):
            build(tmp_path, parent + "model B extends A\n")


class TestMargin:
    "maximize margin A - B minimizes B under a fixed A, and reports A - B"

    TEXT = """\
        model M
          maximize margin A - B
          A = 100 [kg]
          c = 0.8
          B [kg]
          mass: B >= c*A
        """

    def test_it_reports_the_margin_and_its_sensitivities(self, tmp_path):
        derived = build(tmp_path, self.TEXT).solve(verbosity=0).derived
        assert (derived.name, derived.units) == ("A - B", "kg")
        assert derived.value == pytest.approx(20)
        senss = {vk.name: s for vk, s in derived.sensitivities.items()}
        assert senss == pytest.approx({"A": 0.2, "c": -100})

    def test_a_is_one_element_of_a_vector(self, tmp_path):
        text = """\
            model M
              maximize margin A[0] - B
              A = [100, 90] [kg]
              B [kg]
              mass: B >= 0.8*A[0]
            """
        derived = build(tmp_path, text).solve(verbosity=0).derived
        assert derived.value == pytest.approx(20)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("B [kg]", "B [g]"),  # rescaled into A's units
            ("A - B", "A - B/2 - B/2"),
            ("A - B", "A - (B/2 + B/2)"),
        ],
    )
    def test_b_is_a_posynomial(self, tmp_path, old, new):
        derived = build(tmp_path, self.TEXT.replace(old, new)).solve(verbosity=0)
        assert derived.derived.value == pytest.approx(20)

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            ("A - B", "A / B", "written maximize margin A - B"),
            ("A - B", "A - B + c*A", "written maximize margin A - B"),
            ("A - B", "c*A - B", "taken from one variable, A"),
            ("A - B", "A - B*(c - c/2)", "subtraction isn't GP-compatible"),
            ("A = 100 [kg]", "A [kg]", "from a fixed value: fix A"),
            ("A - B", "A - B * 1 [s/kg]", "doesn't share A's units"),
        ],
    )
    def test_errors(self, tmp_path, old, new, match):
        with pytest.raises(GPMError, match=match):
            build(tmp_path, self.TEXT.replace(old, new))


PUMPS = """\
model Point
  uses Q: volume/time
  k = 2 [W*s/m^3]
  P [W]
  power: P >= k*Q
model Pumps
  minimize total
  param N: integer = 3
  Q = [2, 5, 8] [m^3/s]
  points(N) = Point(Q = Q)
  total [W]
  sum: total >= sum(points.P)
"""


class TestArrays:
    "Each element is a scope; an argument broadcasts, the array's axis first"

    def test_free_by_ref(self, tmp_path):
        text = PUMPS.replace("  sum: total >= ", "  k = 1\n  sum: total >= k*")
        model = build(tmp_path, text)
        for i in range(3):
            model.substitutions[f"points[{i}].k"] = 4
        model.substitutions["k"] = 3
        assert model.substitutions["k"] == 3
        model.free("k")
        assert "k" not in model.substitutions
        for i in range(3):
            assert model.substitutions[f"points[{i}].k"] == 4

    def test_ambiguous_name(self, tmp_path):
        model = build(tmp_path, PUMPS)
        with pytest.raises(KeyError, match="multiple keys"):
            model.substitutions["k"] = 3
        with pytest.raises(KeyError, match="multiple keys") as exc:
            model.free("k")
        for i in range(3):
            assert f"points[{i}].k" in str(exc.value)

    def test_ambiguous_solution_name(self, tmp_path):
        model = build(tmp_path, PUMPS, settings={"points[1].P": "15 [W]"})
        sol = model.solve(verbosity=0)
        with pytest.raises(KeyError, match="multiple keys") as exc:
            _ = sol["P"]
        for i in range(3):
            assert f"points[{i}].P" in str(exc.value)

    def test_solution_membership(self, tmp_path):
        sol = build(tmp_path, PUMPS).solve(verbosity=0)
        assert "total" in sol
        assert "points[0].k" in sol
        assert "missing" not in sol
        assert "P" not in sol

    def test_autosweep_across_an_array(self, tmp_path):
        model = build(tmp_path, PUMPS)
        with pytest.raises(TypeError, match="one variable"):
            model.autosweep({"points.k": (1, 2)})

    def test_a_solution_across_an_array(self, tmp_path):
        model = build(tmp_path, PUMPS, settings={"points[1].P": "15 [W]"})
        sol = model.solve(verbosity=0)
        P = sol[model.get_var("points.P")]
        assert P.to("W").magnitude == pytest.approx([4, 15, 16], rel=1e-4)
        assert sol["points[1].P"].magnitude == pytest.approx(15)
        with pytest.raises(VariableNotFound, match="missing"):
            model.get_var("points.missing")
        with pytest.raises(KeyError, match="get_var"):  # a solution has no structure
            _ = sol["points.P"]

    def test_a_path_through_each_element(self, tmp_path):
        text = """\
        model Pump
          eta = 0.5
          P [W]
          power: P >= 1 [W]/eta
        model Point
          pump = Pump()
        model Plant
          minimize sum(points.pump.P)
          points(3) = Point()
          points[0].pump.eta = 0.25
          points[2].pump.eta = 1
        """
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        P, eta = (sol[model.get_var(f"points.pump.{name}")] for name in ("P", "eta"))
        assert P.to("W").magnitude == pytest.approx([4, 2, 1], rel=1e-4)
        assert eta.magnitude == pytest.approx([0.25, 0.5, 1])

    @pytest.mark.parametrize("odd_one", [0, 1, 2])
    def test_a_path_that_one_element_lacks(self, tmp_path, odd_one):
        text = f"""\
        interface Pump
          P: power
        model Motor
          P = 2 [W]
        model Driven implements Pump
          P [W]
          motor = Motor()
          c: P >= motor.P
        model Plain implements Pump
          P [W]
          c: P >= 1 [W]
        model Point
          param Kind: Pump = Driven
          pump = Kind()
        model Plant
          minimize sum(points.pump.P)
          points(3) = Point()
          points[{odd_one}].Kind = Plain
        """
        model = build(tmp_path, text)
        assert model.get_var("points.pump.P").shape == (3,)
        with pytest.raises(VariableNotFound, match="motor"):
            model.get_var("points.pump.motor.P")

    def test_an_element_without_constraints_still_counts(self, tmp_path):
        text = """\
        model Load
          P = 2 [W]
        model Plant
          minimize total
          loads(3) = Load()
          total [W]
          sum: total >= sum(loads.P)
        """
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        assert sol[model.get_var("loads.P")].magnitude.tolist() == [2, 2, 2]

    def test_the_order_is_numeric(self, tmp_path):
        text = PUMPS.replace("N: integer = 3", "N: integer = 12").replace(
            "[2, 5, 8]", str(list(range(1, 13)))
        )
        model = build(tmp_path, text)
        P = model.solve(verbosity=0)[model.get_var("points.P")]
        assert P.magnitude == pytest.approx(range(2, 25, 2), rel=1e-4)

    def test_arrays_of_arrays_and_vectors_keep_their_axes(self, tmp_path):
        text = """\
        model Cell
          x(2)
          c: x >= [2, 3]
        model Panel
          cells(3) = Cell()
        model Board
          minimize sum(panels.cells.x)
          panels(4) = Panel()
        """
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        x = sol[model.get_var("panels.cells.x")].magnitude
        assert x.shape == (4, 3, 2)
        assert x[3, 2] == pytest.approx([2, 3], rel=1e-4)
        assert sol[model.get_var("panels[1].cells.x")].shape == (3, 2)

    def test_vectors_of_different_lengths_need_a_path_per_element(self, tmp_path):
        text = """\
        model Rod
          param N: integer = 2
          x(N) [m]
          bound: x >= 1 [m]
        model Rack
          rods(2) = Rod(N = [2, 3])
          minimize sum(rods[0].x) + sum(rods[1].x)
        """
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        with pytest.raises(ValueError, match=r"different shape.*rods\[0\]\.x"):
            model.get_var("rods.x")
        assert sol[model.get_var("rods[0].x")].shape == (2,)
        assert sol[model.get_var("rods[1].x")].shape == (3,)

    def test_set_each_element_by_index(self, tmp_path):
        with pytest.raises(GPMError, match=r"points\.k.*set each element by index"):
            build(tmp_path, PUMPS + "  points.k = 3 [W*s/m^3]\n")
        with pytest.raises(GPMError, match=r"points\.k.*set each element by index"):
            build(tmp_path, PUMPS, settings={"points.k": "[1, 2, 3] [W*s/m^3]"})

    def test_an_argument_per_element(self, tmp_path):
        model = build(tmp_path, PUMPS)
        assert cost(model) == pytest.approx(2 * 15)
        assert {"points[0].power", "points[2].power", "sum"} <= set(
            model.to_ir()["constraints"]
        )

    def test_an_argument_for_every_element(self, tmp_path):
        text = PUMPS.replace("Q = [2, 5, 8] [m^3/s]", "Q = 1 [m^3/s]")
        assert cost(build(tmp_path, text)) == pytest.approx(2 * 3, rel=1e-4)

    def test_one_element_by_path(self, tmp_path):
        text = PUMPS + "  points[1].k = 4 [W*s/m^3]\n"
        assert cost(build(tmp_path, text)) == pytest.approx(2 * 2 + 4 * 5 + 2 * 8)
        floor = PUMPS.replace(
            "  total [W]", "  floor: points[2].P >= 20 [W]\n  total [W]"
        )
        assert cost(build(tmp_path, floor)) == pytest.approx(2 * 2 + 2 * 5 + 20)

    def test_neighbors_couple_through_a_vector_owned_above(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model Segment
              uses T_in: temperature
              uses T_out: temperature
              rise: T_out >= 1.1*T_in
            model Chain
              minimize T[3]
              param N: integer = 3
              T(N + 1) [K]
              segments(N) = Segment(T_in = T[:-1], T_out = T[1:])
              start: T[0] >= 300 [K]
            """,
        )
        assert cost(model) == pytest.approx(300 * 1.1**3)

    def test_a_vector_across_an_array_and_a_size_from_a_param(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model Pack
              param N: integer = 2
            model Cell
              x(2) [kg]
              each: x >= 1 [kg]
            model Battery
              minimize total
              pack = Pack()
              cells(pack.N) = Cell()
              total [kg]
              sum: total >= sum(cells.x)
            """,
        )
        assert cost(model) == pytest.approx(4)

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            ("[2, 5, 8] [m^3/s]", "[2, 5] [m^3/s]", "3 elements, but Q has 2 values"),
            ("points(N)", "points(1.5)", "size must be a whole number"),
            (
                "uses Q: volume/time",
                "uses Q(2): volume/time",
                r"Q has shape \(2,\), but is",
            ),
        ],
    )
    def test_errors(self, tmp_path, old, new, match):
        with pytest.raises(GPMError, match=match):
            build(tmp_path, PUMPS.replace(old, new))


TANKS = """\
model Steel
  sigma = 200 [MPa]
model Tank
  p = 2 [MPa]
  r [m]
  t [m]
  m [kg]
  rho = 8000 [kg/m^3]
  wall = Steel()
  geometry:
    volume: r >= 1 [m]
    thick: t >= 0.001 [m]
  stress: p*r <= 2*t*wall.sigma
  mass: m >= 12.57*r^2*t*rho
"""


def tank_cost(tmp_path, child):
    "The cost of Welded, a model extending tanks.gpm's Tank, child's last."
    main = 'import "tanks.gpm" as tanks\n' + child + "  minimize m\n"
    return cost(build(tmp_path, main, tanks=TANKS))


class TestExtends:
    "Merged by name before names resolve; free names read the file a line is in"

    plain = 12.57 * 1 * 2 / (2 * 200) * 8000  # r = 1 m, t = p*r/(2*sigma)
    store = (
        TANKS + "model Store\n  minimize tank.m\n  param T: Tank = Tank\n  tank = T()\n"
    )

    def test_a_childs_override_is_seen_by_the_parents_lines(self, tmp_path):
        child = (
            "model Welded extends tanks::Tank\n"
            '  e = 0.8 "weld efficiency"\n'
            "  override stress: p*r <= 2*t*wall.sigma*e\n"
        )
        assert tank_cost(tmp_path, child) == pytest.approx(self.plain / 0.8)
        child = "model Welded extends tanks::Tank\n  override rho = 4000 [kg/m^3]\n"
        assert tank_cost(tmp_path, child) == pytest.approx(self.plain / 2)

    def test_one_member_of_a_group(self, tmp_path):
        child = (
            "model Welded extends tanks::Tank\n  override geometry.volume: r >= 2 [m]\n"
        )
        assert tank_cost(tmp_path, child) == pytest.approx(self.plain * 8, rel=1e-4)

    def test_a_parents_free_names_read_its_own_file(self, tmp_path):
        "This file's Steel is weaker, but Tank's wall reads tanks.gpm's"
        child = "model Steel\n  sigma = 1 [MPa]\nmodel Welded extends tanks::Tank\n  e = 1\n"
        assert tank_cost(tmp_path, child) == pytest.approx(self.plain)

    def test_the_root_may_be_an_imported_model(self, tmp_path):
        "and a setting chooses a model param there, by a name in the loaded file"
        main = (
            'import "tanks.gpm" as tanks\n'
            "model Welded extends tanks::Tank\n  override rho = 4000 [kg/m^3]\n"
        )
        model = build(tmp_path, main, "tanks::Store", {"T": "Welded"}, tanks=self.store)
        assert cost(model) == pytest.approx(self.plain / 2)

    def test_a_qualified_name_chooses_between_models_of_one_name(self, tmp_path):
        main = (
            'import "tanks.gpm" as tanks\n'
            "model Store extends tanks::Tank\n  minimize m\n"
            "  override rho = 4000 [kg/m^3]\n"
        )
        mine = build(tmp_path, main, "Store", tanks=self.store)
        assert cost(mine) == pytest.approx(self.plain / 2)
        theirs = build(tmp_path, main, "tanks::Store", tanks=self.store)
        assert cost(theirs) == pytest.approx(self.plain)

    def test_a_param_may_share_the_name_of_another_files_model(self, tmp_path):
        "but not of a model in its own file, where the name would mean either"
        store = "model Store\n  minimize tank.m\n  param Tank: {0}Tank = {0}Tank\n"
        store += "  tank = Tank()\n"
        main = 'import "tanks.gpm" as tanks\n' + store.format("tanks::")
        assert cost(build(tmp_path, main, tanks=TANKS)) == pytest.approx(self.plain)
        with pytest.raises(GPMError, match="Tank is defined in this file: name the"):
            build(tmp_path, TANKS + store.format(""), "Store")

    def test_a_model_passes_its_param_down_under_the_same_name(self, tmp_path):
        "the name means the setter's param, not the file's model"
        store = TANKS + "model Store\n  param Kind: Tank = Tank\n  tank = Kind()\n"
        main = (
            'import "tanks.gpm" as tanks\n'
            "model Heavy extends tanks::Tank\n  override rho = 16000 [kg/m^3]\n"
            "model Plant\n  minimize store.tank.m\n  param Kind: tanks::Tank = Heavy\n"
            "  store = tanks::Store()\n  store.Kind = Kind\n"
        )
        assert cost(build(tmp_path, main, tanks=store)) == pytest.approx(self.plain * 2)

    def test_a_free_variable_may_get_a_value(self, tmp_path):
        child = "model Welded extends tanks::Tank\n  override r = 2 [m]\n"
        assert tank_cost(tmp_path, child) == pytest.approx(self.plain * 8, rel=1e-4)

    def test_a_parent_reads_nothing_only_its_child_declares(self, tmp_path):
        text = "model Child extends Parent\n  param k: integer = 3\n  x\n  c: x >= L\n"
        text += "  minimize x\nmodel Parent\n  L = 2*k\n"
        with pytest.raises(GPMError, match="k isn't defined") as err:
            build(tmp_path, text)
        assert err.value.line == 7

    def test_an_error_on_a_parents_line_names_its_file_and_the_child(self, tmp_path):
        part = (
            "model Wall\n  s = 1 [MPa]\nmodel Tank\n  wall = Wall()\n  t = wall.sigma\n"
        )
        main = 'import "part.gpm"\nmodel Welded extends part::Tank\n'
        match = r"part\.gpm:5: wall has no sigma.*\(in Welded\)"
        with pytest.raises(GPMError, match=match):
            build(tmp_path, main, part=part)

    def test_an_override_with_an_unlike_part_errs_there(self, tmp_path):
        "not at the parent's line that reads it"
        child = (
            "model Weak\n  s = 1 [MPa]\n"
            "model Welded extends tanks::Tank\n  override wall = Weak()\n"
        )
        match = r"main\.gpm:5: override wall must have type"
        with pytest.raises(GPMError, match=match):
            tank_cost(tmp_path, child)

    def test_its_class_extends_the_parents(self, tmp_path):
        main = 'import "tanks.gpm" as tanks\nmodel Welded extends tanks::Tank\n'
        model = build(tmp_path, main + "  minimize m\n", tanks=TANKS)
        assert [c.__name__ for c in type(model).__mro__[:3]] == [
            "Welded",
            "Tank",
            "Model",
        ]

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("rho = 1 [kg/m^3]", "rho is declared in tanks::Tank: write override"),
            ("override e = 1", "override e matches nothing in tanks::Tank"),
            ("override geometry.area: r >= 1 [m]", "geometry.area matches nothing"),
            ("override rho: r >= 1 [m]", "override rho must be a variable"),
            ("override wall = 3 [MPa]", "override wall must be a submodel"),
            ("override r [s]", r"override r must have the dimensions of \[m\]"),
            (
                "override rho = 8 [kg/m^2]",
                r"override rho must have the dimensions of \[kg/m\^3\]",
            ),
            (
                "override rho = 2*4 [kg/m^2]",
                "override rho must have the dimensions",
            ),
            ("override t(2) [m]", "override t must have the same shape"),
            ("override r [m] growth 0.1", r"override r must keep its growth \(none\)"),
        ],
    )
    def test_override_errors(self, tmp_path, line, match):
        with pytest.raises(GPMError, match=match):
            tank_cost(tmp_path, f"model Welded extends tanks::Tank\n  {line}\n")

    @pytest.mark.parametrize(
        "old", ["A [m]", "A = 2 [m]", "A [m] = D", "computed A [m] = L"]
    )
    @pytest.mark.parametrize(
        "new", ["A [m]", "A = 2 [m]", "A [m] = D", "computed A [m] = L"]
    )
    def test_any_value_may_replace_another(self, tmp_path, old, new):
        text = f"model P\n  L = 2 [m]\n  D [m]\n  floor: D >= L\n  {old}\n"
        text += "  x [m]\n  a: A >= L\n  c: x >= A*D/L\n  minimize x\n"
        text += f"model C extends P\n  override {new}\n"
        assert cost(build(tmp_path, text, "C")) == pytest.approx(2, rel=1e-4)

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            ("A [m] = D", "A [m] = D + L", "override A isn't a monomial: make it"),
            ("A [m]", "A [m] = D + L", "override A isn't a monomial: make it"),
            ("A [m] = D + L", "A [m] = D + 2*L", None),
            ("A [m] = D + L", "A [m]", None),
            ("A [m]", "A = [1, 2] [m]", r"override A has shape \(2,\), not \(\)"),
        ],
    )
    def test_a_monomial_stays_one(self, tmp_path, old, new, match):
        "or a line that reads it could stop being a GP"
        text = f"model P\n  L = 2 [m]\n  D [m]\n  floor: D >= L\n  {old}\n"
        text += f"  x [m]\n  c: x >= A\n  minimize x*D\nmodel C extends P\n  override {new}\n"
        if new == "A [m]":
            text += "  a: A >= L\n"
        if match is None:
            assert cost(build(tmp_path, text, "C")) > 0
            return
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, text, "C")
        assert err.value.line == 10

    @pytest.mark.parametrize("old", ["1/n", "v[n]"])
    def test_a_replaced_line_need_not_hold_in_the_child(self, tmp_path, old):
        text = f"model P\n  param n: integer = 1\n  v = [1, 2]\n  a [-] = {old}\n  x\n"
        text = text.replace("a [-] = 1/n", "a = 1/n")
        text += "  c: x >= a\n  minimize x\nmodel C extends P\n  override a = 4\n"
        n = {"1/n": 0, "v[n]": 5}[old]
        text += f"  override param n: integer = {n}\n"
        assert cost(build(tmp_path, text, "C")) == pytest.approx(4)

    def test_an_index_out_of_bounds_names_its_line(self, tmp_path):
        text = "model A\n  v = [1, 2]\n  x\n  c: x >= v[5]\n  minimize x\n"
        with pytest.raises(GPMError, match="main.gpm:4: index 5 is out of bounds"):
            build(tmp_path, text)

    @pytest.mark.parametrize("path", ["sub.A", "subs[0].A", "sub.B[0]"])
    def test_a_set_never_reaches_a_variable_by_its_other_name(self, tmp_path, path):
        text = "model S\n  D(2) [m]\n  A [m]\n  a: A >= 1 [m]\n  d: D >= A\n"
        text += "  B [m] = D\n  E [m]\n  e: E >= A\n"
        text += "model T extends S\n  override A [m] = E\n  override e: E >= 1 [m]\n"
        text += "model C\n  sub = T()\n  subs(2) = T()\n  minimize sub.E\n"
        text += f"  {path} = 5 [m]\n"
        with pytest.raises(GPMError, match="is an expression: set its inputs") as err:
            build(tmp_path, text, "C")
        assert err.value.line == 16

    def test_a_name_that_is_also_an_interface_is_refused(self, tmp_path):
        text = "interface Skin\n  W: force\nmodel A\n  Skin [N]\n"
        text += "  c: Skin >= 1 [N]\n  minimize Skin\n"
        with pytest.raises(GPMError, match="Skin is an interface in main.gpm and a"):
            build(tmp_path, text, "A")

    def test_a_child_takes_no_name_its_parents_lines_read_as_a_model(self, tmp_path):
        part = "model Skin\n  W [N]\n  c: W >= 1 [N]\n"
        part += "model Wing\n  skin = Skin()\n  minimize skin.W\n"
        main = 'import "part.gpm"\nmodel Child extends part::Wing\n  Skin [N]\n'
        with pytest.raises(GPMError, match="3: Skin is a model in part.gpm and a name"):
            build(tmp_path, main, part=part)

    def test_an_override_converts_units_of_the_same_dimensions(self, tmp_path):
        assert tank_cost(
            tmp_path, "model Welded extends tanks::Tank\n  override r [ft]\n"
        )

    def test_a_cycle_and_a_parent_that_isnt_a_model(self, tmp_path):
        text = "model A extends B\n  x [m]\nmodel B extends A\n  y [m]\n"
        with pytest.raises(GPMError, match="A extends itself: A -> B -> A"):
            build(tmp_path, text + "  minimize x\n")
        text = "const g = 9.8 [m/s^2]\nmodel A extends g\n  x [m]\n"
        with pytest.raises(GPMError, match="g isn't a model"):
            build(tmp_path, text + "  minimize x\n")


class TestParamTypes:
    "A param states its type, and takes only that type or a narrower one"

    MODELS = """\
model Tank
  m [kg]
  floor: m >= 1 [kg]
model Welded extends Tank
model Strapped extends Welded
model Pump
  P [W]
"""

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("param N: integer = 4/2", "N has type integer, and 2.0 isn't one"),
            ("param N: integer = 2.5", "N has type integer, and 2.5 isn't one"),
            ("param N: integer = Tank", "N has type integer, and Tank isn't one"),
            ("param T: Tank = 2", "T has type Tank, and 2 isn't one"),
            ("param T: Tank = Pump", "T has type Tank, and Pump isn't one"),
            ("param T: Welded = Tank", "T has type Welded, and Tank isn't one"),
            ("param T: Tnak = Tank", "Tnak isn't defined"),
            ("param Tank: Tank = Tank", "Tank is defined in this file"),
        ],
    )
    def test_a_default_is_checked_in_a_model_nothing_places(
        self, tmp_path, line, match
    ):
        text = self.MODELS + f"model Unused\n  {line}\n"
        text += "model M\n  minimize x\n  x\n  c: x >= 1\n"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, text, "M")
        assert err.value.line == 9

    @pytest.mark.parametrize(
        "line",
        [
            "param N: number = 5",
            "param N: integer = 2*3",
            "param T: Tank = Tank",
            "param T: Tank = Strapped",
        ],
    )
    def test_what_fits(self, tmp_path, line):
        text = self.MODELS + f"model M\n  minimize x\n  {line}\n  x\n  c: x >= 1\n"
        assert cost(build(tmp_path, text)) == pytest.approx(1)

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("override param T: Welded = Strapped", None),
            ("override param T: Tank = Welded", None),
            ("override param k: integer = 2", None),
            ("override param T: Pump = Pump", "have type Tank, or a narrower one"),
            ("override param k: Tank = Tank", "have type number, or a narrower one"),
            ("override param N: number = 2", "have type integer, or a narrower one"),
        ],
    )
    def test_an_override_keeps_or_narrows_the_type(self, tmp_path, line, match):
        text = self.MODELS + "model M\n  minimize x\n  param T: Tank = Tank\n"
        text += "  param k: number = 1.5\n  param N: integer = 1\n  x\n  c: x >= 1\n"
        text += f"model Child extends M\n  {line}\n"
        if match is None:
            assert cost(build(tmp_path, text, "Child")) == pytest.approx(1)
            return
        with pytest.raises(GPMError, match=match):
            build(tmp_path, text, "Child")

    @pytest.mark.parametrize("k", ["2", "2.5"])
    def test_a_default_may_read_a_submodel_it_is_given(self, tmp_path, k):
        "itself or through another param; it is checked, and listed, as its type has it"
        text = f"""\
            model Spec
              param k: number = {k}
              param Kind: Tank = Welded
            model Rack
              uses spec: Spec
              param N: integer = spec.k
              param Count: integer = N
              param Kind: Tank = spec.Kind
              tanks(Count) = Kind()
            model M
              minimize sum(rack.tanks.m)
              spec = Spec()
              rack = Rack(spec = spec)
            """
        text = self.MODELS + textwrap.dedent(text)
        if k == "2.5":
            match = "13: param N has type integer, and 2.5 isn't one"
            with pytest.raises(GPMError, match=match):
                build(tmp_path, text, "M")
            return
        model = build(tmp_path, text, "M")
        assert cost(model) == pytest.approx(2)
        rack = model.to_ir()["gpm"]["definitions"]["main::Rack"]
        fits = ["main::Welded", "main::Tank", "main::Strapped"]
        assert rack["params"] == {"Kind": fits}

    def test_a_type_that_isnt_defined_is_an_error_at_its_own_line(self, tmp_path):
        "not at the override of a child written before it"
        text = "model Child extends M\n  override param T: Tank = Tank\n"
        text += "model M\n  minimize x\n  param T: Tnak = Tank\n  x\n  c: x >= 1\n"
        with pytest.raises(GPMError, match="Tnak isn't defined") as err:
            build(tmp_path, text + self.MODELS, "M")
        assert err.value.line == 5

    @pytest.mark.parametrize("kind", ["integer", "number"])
    def test_an_array_takes_an_integer_for_each_element(self, tmp_path, kind):
        text = f"model Part\n  param k: {kind} = 1\n  x\n  c: x >= k\n"
        text += "model M\n  minimize sum(parts.x)\n  parts(2) = Part(k = [2, 3])\n"
        assert cost(build(tmp_path, text, "M")) == pytest.approx(5)

    def test_a_narrowed_type_limits_what_is_chosen_above(self, tmp_path):
        text = self.MODELS + "model M\n  minimize t.m\n  param T: Tank = Tank\n"
        text += "  t = T()\nmodel Child extends M\n"
        text += "  override param T: Welded = Welded\n"
        assert cost(build(tmp_path, text, "M", {"T": "Tank"})) == pytest.approx(1)
        with pytest.raises(GPMError, match="T has type Welded, and Tank isn't one"):
            build(tmp_path, text, "Child", {"T": "Tank"})


class TestReached:
    "A free variable must reach a constraint; a value nothing uses is fine"

    def test_a_free_variable_that_reaches_nothing(self, tmp_path):
        text = "model M\n  minimize x\n  x [m]\n  T_hto [K]\n  c: x >= 1 [m]\n"
        with pytest.raises(GPMError, match="T_hto is free but reaches no constraint"):
            build(tmp_path, text)

    @pytest.mark.parametrize(
        ("line", "given"),
        [
            ("E = 200 [GPa]", None),  # data, as in a material library
            ("computed area [m^2] = x*x", None),  # shown in the solution
            ("y [m]", {"y": "1 [m]"}),  # a free variable given a value from above
        ],
    )
    def test_values_nothing_uses(self, tmp_path, line, given):
        text = f"model M\n  minimize z\n  x = 2 [m]\n  {line}\n  z [m]\n  c: z >= x\n"
        assert cost(build(tmp_path, text, settings=given)) == pytest.approx(2)

    def test_a_library_model_with_properties_its_user_doesnt_read(self, tmp_path):
        main = """\
            import "mat.gpm" as mat
            model Rod
              minimize m
              wall = mat::Steel()
              m [kg]
              mass: m >= 1 [m^3]*wall.rho
            """
        library = "model Steel\n  rho = 8000 [kg/m^3]\n  E = 200 [GPa]\n"
        assert cost(build(tmp_path, main, mat=library)) == pytest.approx(8000)


class TestGrowth:
    "A growth declaration grows the variable's bounds and names its fraction"

    PART = "model Part\n  m [kg] growth 0.1\n  e = 5 [kg]\n  mass: m >= e\n"

    def top(self, place="Part()", sets=""):
        "A model whose cost is the mass of one placed Part."
        return (
            f"{self.PART}model Top\n  minimize M\n  part = {place}\n  M [kg]\n"
            f"  total: M >= part.m\n{sets}"
        )

    @pytest.mark.parametrize(
        ("place", "sets", "expected"),
        [
            ("Part()", "", 5.5),
            ("Part()", "  part.f_growth_m = 0\n", 5),
            ("Part(f_growth_m = 0.5)", "", 7.5),
        ],
    )
    def test_fraction_set_like_any_value(self, tmp_path, place, sets, expected):
        model = build(tmp_path, self.top(place, sets))
        assert cost(model) == pytest.approx(expected, rel=1e-4)

    def test_budget_splits_nominal_and_growth(self, tmp_path):
        model = build(tmp_path, self.PART + "  minimize m\n")
        budget = model.budget(model.solve(verbosity=0), model.get_var("m"))
        assert (budget.cbe_total, budget.ga_total) == pytest.approx((5, 0.5), rel=1e-4)

    def test_a_fraction_for_each_element_of_an_array(self, tmp_path):
        text = "model Part\n  m(2) [kg] growth 0.1\n  c: m >= [1, 2] [kg]\n"
        text += "model Store\n  p(2) = Part(f_growth_m = [0.1, 0.2])\n"
        text += "  minimize sum(p.m)\n"
        model = build(tmp_path, text, "Store")
        assert cost(model) == pytest.approx(3 * 1.1 + 3 * 1.2)

    def test_a_name_taken_by_a_fraction(self, tmp_path):
        text = self.PART + "  f_growth_m = 0.2\n  minimize m\n"
        with pytest.raises(GPMError, match="f_growth_m is m's growth fraction"):
            build(tmp_path, text)

    def test_an_override_keeps_growth(self, tmp_path):
        child = 'model Big extends Part\n  override m [kg] "mass"\n'
        with pytest.raises(GPMError, match=r"must keep its growth \(0.1\)"):
            build(tmp_path, self.PART + child + "  minimize m\n")
        child = child.replace('[kg] "mass"', '[kg] growth 0.1 "mass"')
        assert cost(build(tmp_path, self.PART + child + "  minimize m\n")) == (
            pytest.approx(5.5, rel=1e-4)
        )

    def test_a_refused_form_names_the_variable(self, tmp_path):
        text = self.PART.replace("m >= e", "2*m >= e") + "  minimize m\n"
        with pytest.raises(GPMError, match=":4: m declares growth"):
            build(tmp_path, text)


def warned(sol, category):
    "The refs of the constraints a solution warns about, in one category."
    return [w["subject"].ref for w in sol.meta["warnings"].get(category, ())]


class TestChecks:
    def test_a_tight_constraint_that_isnt_warns(self, tmp_path):
        model = build(
            tmp_path,
            """\
            model M
              minimize x
              x [m]
              tight low: x >= 1 [m]
              floor: x >= 2 [m]
            """,
        )
        sol = model.solve(verbosity=0)
        assert warned(sol, "Unexpectedly Loose Constraints") == ["low"]

    def test_a_loose_fit_range_that_binds_warns(self, tmp_path):
        "Minimizing drag pushes Re up, so the fit's upper bound binds"
        model = build(
            tmp_path,
            """\
            model Drag
              minimize D
              Re [-]
              D [N]
              fit: D >= 1 [N]*(Re/1e5)^-0.5
              loose fit_range:
                Re >= 1e4
                Re <= 1e6
            """,
        )
        sol = model.solve(verbosity=0)
        assert sol.cost.magnitude == pytest.approx(10**-0.5, rel=1e-4)
        assert warned(sol, "Unexpectedly Tight Constraints") == ["fit_range[1]"]


class TestErrors:
    @pytest.mark.parametrize(
        ("body", "match", "line"),
        [
            ("x [m]\n  x [m]", "x is declared twice", 3),
            ("c: x >= y", "y isn't defined", 3),
            ("a = b\n  b = a\n  c: x >= a", r"a depends on itself: a -> b -> a", 3),
            ("c: x >= 3 [m] - 1 [m]", "subtraction isn't GP-compatible", 3),
            ("d = x - 1 [m]\n  c: x >= d", "subtraction isn't GP-compatible", 3),
            ("c: x >= sqrt(x*x)", "sqrt isn't GP-compatible", 3),
            (
                "y [m]\n  computed d [m] = x - y\n  c: x >= d",
                "d is computed from x,",
                4,
            ),
            ("computed d = x - 1 [s]\n  c: x >= d", "Cannot convert", 3),
            ("n = linspace(0, 1 [m], 3)", "linspace takes numbers", 3),
            ("p[3] = 2 [m]", "p isn't defined", 3),
            ("p(3) = sum(x)", "an array places a model", 3),
            ("tight c: x == 2 [m]", "tight on an equality checks nothing", 3),
            ("loose g:\n    tight x >= 1 [m]", "tight or loose, not both", 4),
            ("y [m]\n  c: x + y >= 1 [m]", "a signomial inequality needs a guess", 4),
            ("y [m]\n  c: x + y == 1 [m]", "signomial equalities aren't supported", 4),
            ("c: x >= foo(x)", "foo isn't a GPM function", 3),
            ("y = foo(1)(2)", "foo isn't a GPM function", 3),
            ("param Foo: M = Bar", "Bar isn't defined", 3),
            ("param L: number = 4 [m]", "L has type number, and 4 meter isn't one", 3),
            ("param K: number = [1, 2]", "K has type number, and", 3),
            ("v = [1 [m], 2 [m]]", "a list's units follow it", 3),
            ("e = 2/3\n  c: x >= 8^e*1 [m]", "e is a variable: an exponent is", 4),
            ("e = [2, 3]\n  c: x >= sum(2^e)*1 [m]", "e is a variable: an exponent", 4),
            ("s = 1/3\n  c: guess({x: s, 1 [m]: 1}) >= 2 [m]", "shares are numbers", 4),
            ("k = 1/0", "division by zero", 3),
            ("n = 2*3\n  y(n) [m]", "y's size must be a whole number", 4),
        ],
    )
    def test_build_errors_name_their_line(self, tmp_path, body, match, line):
        text = f"model M\n  x [m]\n  {body}\n  minimize x\n"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, text)
        assert err.value.line == line

    @pytest.mark.parametrize(
        ("unused", "match", "line"),
        [
            ("model U\n  v [m^^3]", r"\[m\^\^3\] isn't units", 2),
            ("model U\n  v [m^]", r"\[m\^\] isn't units", 2),
            ("model U\n  v = 3 [3 m]", r"\[3 m\] isn't units", 2),
            ("model U\n  uses v [flurbs]", r"\[flurbs\] isn't units", 2),
            ("model U\n  c: v >= 1 [m^x]", r"\[m\^x\] isn't units", 2),
            ("model U extends Nowhere", "Nowhere isn't defined", 1),
            ("model U extends M\n  x [m]", "x is declared in M", 2),
        ],
    )
    def test_a_model_nobody_uses_is_still_well_formed(
        self, tmp_path, unused, match, line
    ):
        "Its units read and its structure holds, as a Python class's does on import."
        text = f"{unused}\nmodel M\n  minimize x\n  x [m]\n  lo: x >= 1 [m]\n"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, text, "M")
        assert err.value.line == line

    @pytest.mark.parametrize("volume", ["0 [m^3]", "2 [m^3]"])
    def test_a_use_takes_no_number(self, tmp_path, volume):
        "What a use names is declared somewhere: only a root's use has a value of its own."
        text = FIRST_LOOK.replace("V = V", f"V = {volume}")
        with pytest.raises(GPMError, match="uses V takes a variable .*, not a number"):
            build(tmp_path, text, materials=MATERIALS)

    @pytest.mark.parametrize("guess", ["exp_guess(r, 1)", "guess({r: 0.5, r^2: 0.5})"])
    @pytest.mark.parametrize("given", ["{guess}", "named"])
    def test_a_use_takes_no_guess(self, tmp_path, guess, given):
        "A guess stays in the constraint that needs it."
        text = f"""\
            model Part
              uses q: dimensionless
              x
              c: x*q >= 1
            model M
              r
              cap: r <= 2
              named = {guess}
              part = Part(q = {given.format(guess=guess)})
              minimize part.x
            """
        with pytest.raises(GPMError, match="uses q takes .* or a guess") as err:
            build(tmp_path, text, "M")
        assert err.value.line == 9

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("q", 6),
            ("2*q", 12),
            ("r[1:]", 9),
            ("[a, 2*a]", 3),
            ("a*linspace(0, 1, 2)", None),
            ("[2, 3] [m]", None),
            ("[a, 2 [m]]", None),
            ("linspace(0, 1, 2)", None),
        ],
    )
    def test_a_vector_use(self, tmp_path, given, expected):
        "It takes a vector of variables, whatever they are, and no number in one."
        text = f"""\
            model Part
              uses q(2): length
              x [m]
              c: x >= sum(q)
            model M
              a = 1 [m]
              q(2) [m]
              r = [3, 4, 5] [m]
              lo: q >= 3 [m]
              part = Part(q = {given})
              minimize part.x*sum(q)/(6 [m])
            """
        if expected is None:
            with pytest.raises(GPMError, match="uses q takes a variable") as err:
                build(tmp_path, text, "M")
            assert err.value.line == 10
        else:
            assert cost(build(tmp_path, text, "M")) == pytest.approx(expected, rel=1e-4)

    @pytest.mark.parametrize(
        ("use", "given", "match"),
        [
            ("q: force", "F", None),
            ("q: force", "F + G", None),
            ("q: dimensionless", "F/G", None),
            ("q: mass", "F", r"dimensions of mass, not \[N\]"),
            ("q: mass", "F + G", r"dimensions of mass, not \[N\] \(in part\)"),
            ("q: dimensionless", "F", r"dimensions of dimensionless, not \[N\]"),
            ("q: force", "F/G", r"dimensions of force, not \[-\]"),
            ("q(2): force", "[F, F*L]", r"dimensions of force, not \[m\*N\]"),
            ("q(2): force", "F", r"q has shape \(2,\), but is bound to shape \(\)"),
        ],
    )
    def test_a_use_takes_its_declared_type(self, tmp_path, use, given, match):
        "Its dimensions and shape, in any units; an error is at the line that gives it."
        text = f"""\
            model Part
              uses {use}
              x [m]
              c: x >= 1 [m]
            model M
              F = 3 [N]
              G = 1 [N]
              L = 1 [m]
              part = Part(q = {given})
              minimize part.x
            """
        if match is None:
            assert cost(build(tmp_path, text, "M")) == pytest.approx(1)
        else:
            with pytest.raises(GPMError, match=match) as err:
                build(tmp_path, text, "M")
            assert err.value.line == 9

    @pytest.mark.parametrize(
        ("given", "match"),
        [
            ({}, "uses S is never bound"),
            ({"S": "3 [m]"}, r"uses S must have the dimensions of area, not \[m\]"),
            ({"S": "3"}, r"uses S must have the dimensions of area, not \[-\]"),
            (
                {"S": "2*A_0"},
                r"settings\['S'\]: a fixed value is made of numbers, not A_0",
            ),
            ({"S": "[1, 2] [m^2]"}, r"uses S has shape \(\), but is bound to"),
        ],
    )
    def test_a_model_run_alone_is_given_its_uses(self, tmp_path, given, match):
        text = """\
            const A_0 = 2 [m^2]
            model Skin
              uses S: area
              m [kg]
              mass: m >= 2 [kg/m^2]*S
              minimize m
            """
        model = build(tmp_path, text, settings={"S": "300 [cm^2]"})
        assert cost(model) == pytest.approx(0.06)
        assert model.to_ir()["variables"]["S"]["units"] == "cm^2"
        with pytest.raises(GPMError, match=match):
            build(tmp_path, text, settings=given)

    @pytest.mark.parametrize("word", ["", "computed "])
    def test_an_expression_is_in_its_stated_units(self, tmp_path, word):
        "and dimensions that cancel leave a plain number: r is 1/4, not 3 in/ft."
        text = f"""\
            model M
              a = 3 [in]
              b = 1 [ft]
              {word}area [ft^2] = a*b
              {word}r = a/b
              x [ft^2]
              c: x >= area + (1 + r)*1 [ft^2]
              minimize x
            """
        assert cost(build(tmp_path, text)) == pytest.approx(1.5)

    def test_a_vector_expression_is_converted(self, tmp_path):
        text = """\
            model M
              a = [1, 2] [ft]
              b [in] = 2*a
              x [in]
              c: x >= sum(b)
              minimize x
            """
        model = build(tmp_path, text)
        assert cost(model) == pytest.approx(72)
        report = model.report()
        assert "x ≥ b[:].sum()" in report
        assert "= 2⋅a[:]" in report

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("V [m^2] = a^3", r"V must have the dimensions of \[m\^2\], not \[m\^3\]"),
            ("V = a^3", r"V must have the dimensions of \[-\], not \[m\^3\]"),
            ("computed V [m^2] = a^3", r"V must have the dimensions of \[m\^2\], not"),
            ("V [m] = 2*part.N", r"V must have the dimensions of \[m\], not \[-\]"),
            ("V [m^3] = 5", "units go after its number, not after V"),
            ("V [m] = 2*N", "units go after its number"),
            ("V [-] = 5 [m]", "units go after its number"),
            ("V [m] = Part()", "a submodel has no units"),
            ("V [-] = Part()", "a submodel has no units"),
            ("V [m] = max(a)", "max isn't defined"),
            ("V [m^2] = a^N", "N isn't a plain number"),
            ("computed V [m^2] = a^N", "N isn't a plain number"),
        ],
    )
    def test_stated_units(self, tmp_path, line, match):
        text = "model Part\n  param N: integer = 1\nmodel M\n  param N: integer = 2\n  a = 1 [m]\n  x\n"
        text += f"  {line}\n  part = Part()\n  c: x >= 1\n  minimize x\n"
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, text, "M")
        assert err.value.line == 7

    @pytest.mark.parametrize("given", ["2", "Part"])
    def test_a_setting_gives_no_submodel(self, tmp_path, given):
        text = """\
            model Part
              D = 1 [m]
            model Flow
              uses part: Part
              x
              c: x >= 1
              minimize x
            """
        with pytest.raises(GPMError, match="uses part has type Part, and .* isn't one"):
            build(tmp_path, text, "Flow", settings={"part": given})

    def test_a_submodel_use_takes_one_submodel(self, tmp_path):
        text = """\
            model Part
              D = 1 [m]
            model Flow
              uses part: Part
              x
              c: x >= 1
            model Plant
              parts(2) = Part()
              flow = Flow(part = parts)
              minimize flow.x
            """
        with pytest.raises(
            GPMError, match="Flow needs part: Part; Plant gives an array"
        ):
            build(tmp_path, text, "Plant")

    @pytest.mark.parametrize("word", ["", "computed "])
    def test_an_override_keeps_stated_dimensions(self, tmp_path, word):
        text = f"""\
            model A
              t = 2 [s]
              l = 3 [m]
              {word}c [m] = l
              x [m]
              d: x >= c
              minimize x
            model B extends A
              override {word}c [{{}}] = {{}}
            """
        assert cost(build(tmp_path, text.format("ft", "2*l"), "B")) == pytest.approx(6)
        match = r"override c must have the dimensions of \[m\]"
        with pytest.raises(GPMError, match=match):
            build(tmp_path, text.format("s", "t"), "B")

    @pytest.mark.parametrize("word", ["", "computed "])
    def test_exponents_that_are_allowed(self, tmp_path, word):
        "A plain number on any base, and a param on a dimensionless one."
        text = "model M\n  param N: integer = 2\n  a = 4 [m]\n  b = 2 [m]\n"
        text += f"  {word}s [m] = (a*b*b)^(1/3)*(a/b)^N*1.0\n"
        text += "  x [m]\n  c: x >= s\n  minimize x\n"
        assert cost(build(tmp_path, text)) == pytest.approx(16 ** (1 / 3) * 4)

    def test_a_use_keeps_its_owners_units(self, tmp_path):
        text = """\
            model Wing
              uses W: force
              S [m^2]
              c: S >= W/(1000 [N/m^2])
            model Plane
              W = 9000 [N]
              wing = Wing(W = W)
              minimize wing.S
            """
        model = build(tmp_path, text, "Plane")
        assert cost(model) == pytest.approx(9)
        assert model.to_ir()["variables"]["W"]["units"] == "N"

    def test_an_argument_names_something_declared(self, tmp_path):
        with pytest.raises(GPMError, match="SphericalTank has no q to set"):
            build(
                tmp_path,
                FIRST_LOOK.replace("p = p)", "p = p, q = 1)"),
                materials=MATERIALS,
            )

    def test_an_expression_cant_be_set(self, tmp_path):
        with pytest.raises(GPMError, match="rho is an expression: set its inputs"):
            build(
                tmp_path,
                FIRST_LOOK,
                settings={"rho": "2 [kg/m^3]"},
                materials=MATERIALS,
            )


class TestZeros:
    """Neither side of a constraint may be zero: a zero may drop some of a side's
    terms, never all of them."""

    TEXT = """\
        model M
          {k}
          V = 4 [m]
          D [m]
          floor: D >= 1 [m]
          c: {constraint}
          minimize D
        """

    @pytest.mark.parametrize("k", ["k = 0", "param k: integer = 0"])
    @pytest.mark.parametrize(
        ("constraint", "match"),
        [
            ("D >= k*V", "the right side is zero"),
            ("D >= k*V + k*D", "the right side is zero"),
            ("k*V >= D", "the left side is zero"),
            ("D == k*V", "the right side is zero"),
        ],
    )
    def test_a_zero_side_is_an_error(self, tmp_path, k, constraint, match):
        "Data and params alike."
        with pytest.raises(GPMError, match=match) as err:
            build(tmp_path, self.TEXT.format(k=k, constraint=constraint))
        assert err.value.line == 6

    @pytest.mark.parametrize("k", ["k = 0", "param k: integer = 0"])
    def test_a_zero_drops_some_terms(self, tmp_path, k):
        text = self.TEXT.format(k=k, constraint="D >= 2 [m] + k*V")
        assert cost(build(tmp_path, text)) == pytest.approx(2, rel=1e-4)

    @pytest.mark.parametrize("k", ["k = 1", "param k: integer = 1"])
    def test_a_zero_setting_is_as_if_written(self, tmp_path, k):
        text = self.TEXT.format(k=k, constraint="D >= k*V")
        assert cost(build(tmp_path, text)) == pytest.approx(4, rel=1e-4)
        with pytest.raises(GPMError, match="the right side is zero"):
            build(tmp_path, text, settings={"k": 0})

    def test_a_guess_whose_terms_are_all_zero(self, tmp_path):
        text = self.TEXT.format(
            k="k = 0", constraint="guess({k*V: 0.5, k*D: 0.5}) >= D"
        )
        with pytest.raises(GPMError, match="the left side is zero"):
            build(tmp_path, text)

    @pytest.mark.parametrize(
        "x",
        [
            "x [m] = V*linspace(0, 1, 3)",
            "x = [0, 1, 2] [m]",
            "x(3) [m]\n  x[0] = 0 [m]",
        ],
    )
    def test_a_vectors_zero_element_is_named(self, tmp_path, x):
        text = f"model M\n  V = 4 [m]\n  {x}\n  D [m]\n  c: D >= x\n  minimize D\n"
        with pytest.raises(GPMError, match="element 0 of the right side is zero"):
            build(tmp_path, text)

    def test_a_value_a_placing_model_sets(self, tmp_path):
        "Both ways: it makes a side zero, or replaces the zero that did."
        text = """\
            model Part
              k = {inner}
              m [kg]
              mass: m >= k*2 [kg]
            model M
              part = Part()
              part.k = {outer}
              minimize part.m
            """
        assert cost(build(tmp_path, text.format(inner=0, outer=1), "M")) == (
            pytest.approx(2, rel=1e-4)
        )
        with pytest.raises(GPMError, match=r"right side is zero.*\(in part\)"):
            build(tmp_path, text.format(inner=1, outer=0), "M")

    def test_a_sweep_may_pass_through_zero(self, tmp_path):
        text = self.TEXT.format(k="k = 1", constraint="D >= k*V")
        model = build(tmp_path, text)
        sols = model.sweep({"k": [0, 0.5, 1]}, verbosity=0)
        costs = [sol.cost.magnitude for sol in sols]
        assert costs == pytest.approx([1, 2, 4], rel=1e-4)


class TestNegatives:
    "A constraint or objective can't use a negative value; a computed value can."

    TEXT = """\
        model M
          b = {b}
          D [m] growth 0.1
          c: D >= {side}
          {objective}
        """

    @pytest.mark.parametrize(
        ("side", "objective", "line"),
        [
            ("10 [m] + b*1 [m]", "minimize D", 4),
            ("b^2*1 [m]", "minimize D", 4),
            ("1 [m]", "minimize D*b^2", 5),
            ("1 [m]", "maximize margin b - D/(1 [m])", 5),
        ],
    )
    def test_a_negative_value_is_an_error(self, tmp_path, side, objective, line):
        "Even where its sign would cancel, and whether the file or a setting gives it."
        written, positive = (
            self.TEXT.format(b=b, side=side, objective=objective) for b in (-4, 4)
        )
        build(tmp_path, positive)
        for text, settings in ((written, {}), (positive, {"b": -4})):
            with pytest.raises(GPMError, match="b is negative") as err:
                build(tmp_path, text, settings=settings)
            assert err.value.line == line

    @pytest.mark.parametrize(
        ("side", "objective"),
        [
            ("b^2*1 [m]", "minimize D"),
            ("1 [m]", "minimize D*b^2"),
            ("1 [m]", "maximize margin b - D/(1 [m])"),
        ],
    )
    def test_a_sweep_cannot_go_negative(self, tmp_path, side, objective):
        model = build(tmp_path, self.TEXT.format(b=4, side=side, objective=objective))
        with pytest.raises(ValueError, match="negative: b"):
            model.sweep({"b": [4, -4]}, verbosity=0)

    def test_a_negative_growth_is_an_error(self, tmp_path):
        text = self.TEXT.format(b=1, side="1 [m]", objective="minimize D")
        with pytest.raises(GPMError, match="f_growth_D is negative"):
            build(tmp_path, text, settings={"f_growth_D": -0.1})

    @pytest.mark.parametrize("b", [-21, 0, 23])
    def test_a_computed_value_reads_any_finite_value(self, tmp_path, b):
        text = f"""\
            model M
              b = {b}
              computed v = sqrt(b + 121)
              D
              c: D >= v
              minimize D
            """
        model = build(tmp_path, text)
        sol = model.solve(verbosity=0)
        assert sol.cost == pytest.approx((b + 121) ** 0.5, rel=1e-4)
        (swept,) = model.sweep({"b": [b]}, verbosity=0)
        assert swept.cost == pytest.approx(sol.cost)
        # dlog sqrt(b + 121)/dlog b
        sens = {vk.ref: s for vk, s in sol.sens.variables.items()}["b"]
        assert sens == pytest.approx(b / (2 * (b + 121)), abs=1e-4)
