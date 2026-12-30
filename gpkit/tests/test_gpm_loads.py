"GPM text with an import root, and settings given from outside the file."

import pytest

from gpkit.gpm import GPMError, load, loads
from gpkit.tests.test_gpm_build import MATERIALS, build, cost
from gpkit.tests.test_gpm_parse import FIRST_LOOK

ALONE = """\
model Box
  minimize x
  x [m]
  floor: x >= 1 [m]
"""

CHOICE = """\
model Thin
  t [m]
  floor: t >= 1 [mm]
model Thick extends Thin
  override floor: t >= 3 [mm]
model Part
  minimize scale*wall.t
  param Wall: Thin = Thin
  wall = Wall()
  scale = 2
"""


TAILS = """\
model Tail
  W [N]
model Lumped extends Tail
  floor: W >= 1 [N]
model Boom extends Tail
  floor: W >= 2 [N]
"""

AIRCRAFT = """\
import "tail.gpm" as tails
model Gas
  param Tail: tails::Tail = tails::Lumped
  tail = Tail()
  W [N]
  total: W >= tail.W
"""


@pytest.fixture(name="lib")
def fixture_lib(tmp_path):
    "A folder holding materials.gpm, for text to import."
    (tmp_path / "materials.gpm").write_text(MATERIALS)
    return tmp_path


class TestText:
    def test_it_builds_as_the_file_would(self, lib):
        model = loads(FIRST_LOOK, root=lib)
        assert cost(model) == pytest.approx(31.226, rel=1e-3)
        assert model.to_ir()["gpm"]["files"] == ["<text>", "materials.gpm"]

    def test_text_alone_needs_no_root(self):
        assert cost(loads(ALONE)) == pytest.approx(1)

    def test_a_model_by_name_as_load_takes_it(self):
        "A placed model's objective is ignored: only the root's counts."
        text = ALONE + "model Twice\n  minimize 2*box.x\n  box = Box()\n"
        assert cost(loads(text, "Box")) == pytest.approx(1)
        assert cost(loads(text, "Twice")) == pytest.approx(2)
        with pytest.raises(GPMError, match="found Box, Twice: name one"):
            loads(text)

    def test_without_a_root_it_imports_nothing(self):
        with pytest.raises(
            GPMError, match="imports nothing by path without a root"
        ) as err:
            loads(FIRST_LOOK)
        assert err.value.line == 1

    def test_an_import_stays_inside_its_root(self, lib):
        (lib / "app").mkdir()
        text = FIRST_LOOK.replace('"materials.gpm"', '"../materials.gpm"')
        with pytest.raises(GPMError, match="leaves its root"):
            loads(text, root=lib / "app")

    def test_a_file_too_when_given_a_root(self, lib):
        (lib / "app").mkdir()
        text = FIRST_LOOK.replace('"materials.gpm"', '"../materials.gpm"')
        (lib / "app" / "main.gpm").write_text(text)
        assert cost(load(lib / "app" / "main.gpm")) == pytest.approx(31.226, rel=1e-3)
        with pytest.raises(GPMError, match="leaves its root") as err:
            load(lib / "app" / "main.gpm", root=lib / "app")
        assert str(err.value) == 'main.gpm:1: import "../materials.gpm" leaves its root'

    def test_an_error_names_its_file_from_the_loaded_files_folder(self, lib):
        (lib / "parts").mkdir()
        (lib / "parts" / "bad.gpm").write_text("model Bad\n  x [m]\n  x [m]\n")
        (lib / "main.gpm").write_text('import "parts/bad.gpm"\n' + ALONE)
        with pytest.raises(GPMError) as err:
            load(lib.resolve() / "main.gpm")
        assert str(err.value).startswith("parts/bad.gpm:3: ")


class TestNames:
    def test_the_declaration_expression_and_setting_name_one_variable(self):
        beam = """\
model Beam
  minimize x
  x [m]
  ϵ = 2 [m]
  c: x >= ϵ
"""
        assert cost(loads(beam)) == pytest.approx(2)
        assert cost(loads(beam, settings={"ϵ": "3 [m]"})) == pytest.approx(3)

    def test_two_spellings_do_not_silently_choose_the_second(self):
        with pytest.raises(GPMError, match="μ is declared twice"):
            loads("model Beam\n  µ = 2 [m]\n  μ = 5 [m]\n  minimize μ")

    def test_two_settings_cannot_name_one_variable(self):
        text = CHOICE.replace("scale", "μ")
        with pytest.raises(GPMError, match="μ is set twice: settings"):
            loads(text, settings={"µ": "3", "μ": "5"})

    def test_a_path_through_a_submodel(self):
        text = CHOICE.replace("wall", "ϕ").replace(
            "floor: t >= 1 [mm]", "μ = 1 [mm]\n  floor: t >= μ"
        )
        model = loads(text, settings={"φ.µ": "4 [mm]"})
        assert cost(model) == pytest.approx(8e-3)

    def test_a_root_and_a_setting_by_a_models_key(self, tmp_path):
        (tmp_path / "parts").mkdir()
        (tmp_path / "parts/tail.gpm").write_text(TAILS.replace("Boom", "θ"))
        main = tmp_path / "main.gpm"
        text = AIRCRAFT.replace("tail.gpm", "parts/tail.gpm").replace("Gas", "φ")
        main.write_text(text + "  minimize W\n")
        model = load(main, "main::ϕ", settings={"Tail": "parts/tail::ϑ"})
        assert cost(model) == pytest.approx(2)


class TestSettings:
    "Each is read as a line of the root would be, and set after all of them."

    def test_a_value_as_a_line_of_the_root_sets_it(self, tmp_path):
        plain = build(tmp_path, FIRST_LOOK, materials=MATERIALS)  # writes main.gpm
        given = load(tmp_path / "main.gpm", settings={"tank.SF": "2"})
        assert cost(given) != pytest.approx(cost(plain))
        text = FIRST_LOOK.replace("  minimize m", "  minimize m\n  tank.SF = 2")
        assert cost(given) == pytest.approx(cost(build(tmp_path, text)))

    def test_an_objective_replaces_the_roots(self):
        assert cost(loads(CHOICE, settings={"minimize": "wall.t"})) == (
            pytest.approx(1e-3)
        )
        assert cost(loads(ALONE, settings={"maximize": "1/x"})) == pytest.approx(1)
        with pytest.raises(GPMError, match=r"settings\['minimize'\]: a bracket is"):
            loads(ALONE, settings={"minimize": "x*(2"})

    def test_a_number_reads_as_its_text(self, lib):
        by_number = loads(FIRST_LOOK, root=lib, settings={"tank.SF": 2})
        by_text = loads(FIRST_LOOK, root=lib, settings={"tank.SF": "2"})
        assert cost(by_number) == pytest.approx(cost(by_text))

    def test_a_model_param(self):
        assert cost(loads(CHOICE)) == pytest.approx(2e-3)
        chosen = loads(CHOICE, settings={"Wall": "Thick"})
        assert cost(chosen) == pytest.approx(6e-3)
        assert chosen.to_ir()["model_tree"]["params"] == {"Wall": "<text>::Thick"}

    @pytest.mark.parametrize(
        ("root", "path"),
        [
            ("model Level extends aircraft::Gas\n  minimize W\n", "Tail"),
            (
                "model Level\n  minimize plane.W\n  plane = aircraft::Gas()\n",
                "plane.Tail",
            ),
        ],
    )
    def test_a_model_by_its_key_in_the_ir(self, tmp_path, root, path):
        "Each model the IR lists for a param, though the root's file can't name it."
        (tmp_path / "tail.gpm").write_text(TAILS)
        (tmp_path / "aircraft.gpm").write_text(AIRCRAFT)
        level = tmp_path / "level.gpm"
        level.write_text(f'import "aircraft.gpm" as aircraft\n{root}')
        ir = load(level).to_ir()
        fits = ir["gpm"]["definitions"]["aircraft::Gas"]["params"]["Tail"]
        assert {"tail::Lumped", "tail::Boom"} <= set(fits)
        for fit in fits:
            node = load(level, settings={path: fit}).to_ir()["model_tree"]
            node = node if path == "Tail" else node["children"][0]
            assert node["params"] == {"Tail": fit}
        assert cost(load(level, settings={path: "tail::Boom"})) == pytest.approx(2)

    def test_a_file_in_a_folder(self, tmp_path):
        "is named by its path from the loaded file's folder, not by its import"
        (tmp_path / "parts").mkdir()
        (tmp_path / "parts" / "tail.gpm").write_text(TAILS + "const k = 3\n")
        main = tmp_path / "main.gpm"
        text = AIRCRAFT.replace("tail.gpm", "parts/tail.gpm")
        main.write_text(text + "  minimize W\n")
        with pytest.raises(GPMError, match="write parts/tail::Boom"):
            load(main, "tails::Boom")  # the root is named the same way
        with pytest.raises(GPMError, match="Boom has no objective"):
            load(main, "parts/tail::Boom")
        assert cost(load(main, "main::Gas")) == pytest.approx(1)
        boom = load(main, settings={"Tail": "parts/tail::Boom"})
        assert cost(boom) == pytest.approx(2)
        with pytest.raises(GPMError, match="write parts/tail::Boom"):
            load(main, settings={"Tail": "tails::Boom"})
        with pytest.raises(GPMError, match="write parts/tail::Boom"):
            load(main, settings={"Tail": "Boom"})

    @pytest.mark.parametrize(
        ("root", "settings", "where"),
        [
            ("", {"Wall": "Other"}, r"settings\['Wall'\]"),
            ("  part = Part()\n  part.Wall = Other\n", None, "<text>:16"),
            ("  part = Part(Wall = Other)\n", None, "<text>:15"),
        ],
    )
    def test_a_model_outside_the_type(self, root, settings, where):
        "A setting, a line of a model or an argument: each must have the param's type."
        text = CHOICE + "model Other\n  t [m]\n"
        name = "Part"
        if root:
            text += "model Top\n  minimize part.wall.t\n" + root
            name = "Top"
        with pytest.raises(
            GPMError, match=f"{where}: param Wall has type Thin, and Other isn't one"
        ):
            loads(text, name, settings=settings)

    def test_a_key_that_names_no_model(self):
        thick = loads(CHOICE, settings={"Wall": "<text>::Thick"})
        assert cost(thick) == pytest.approx(6e-3)
        match = r"settings\['Wall'\]: <text>::Thin2 names no model"
        with pytest.raises(GPMError, match=match):
            loads(CHOICE, settings={"Wall": "<text>::Thin2"})
        with pytest.raises(GPMError, match="expected a name, or a dotted path"):
            loads(CHOICE, settings={"Wall": "2 [m] : bad"})  # not a key

    def test_a_model_is_no_value(self, lib):
        settings = {"tank.SF": "<text>::SphericalTank"}
        with pytest.raises(GPMError, match="SF takes a fixed value, not model Sph"):
            loads(FIRST_LOOK, root=lib, settings=settings)

    def test_outermost_of_all(self, lib):
        "A setting wins over the root's own line for the same path."
        text = CHOICE + "model Top\n  minimize part.wall.t\n  part = Part()\n"
        text += "  part.Wall = Thick\n"
        assert cost(loads(text, "Top")) == pytest.approx(3e-3)
        thin = loads(text, "Top", settings={"part.Wall": "Thin"})
        assert cost(thin) == pytest.approx(1e-3)
        heavier = loads(FIRST_LOOK, root=lib, settings={"m_air": "20 [kg]"})
        assert cost(heavier) > cost(loads(FIRST_LOOK, root=lib))

    def test_where_each_came_from(self, lib):
        text = FIRST_LOOK.replace("  minimize m", "  minimize m\n  tank.t_min = 2 [mm]")
        model = loads(text, root=lib, settings={"tank.SF": "2"})
        settings = model.to_ir()["gpm"]["settings"]
        assert settings["tank.SF"] == ["<settings>", None]
        line = text.splitlines().index("  tank.t_min = 2 [mm]") + 1
        assert settings["tank.t_min"] == ["<text>", line]

    @pytest.mark.parametrize(
        ("settings", "match"),
        [
            ({"tank.XX": "1"}, r"settings\['tank.XX'\]: tank has no XX"),
            ({"XX": "1"}, r"settings\['XX'\]: AirStore has no XX to set"),
            ({"rho": "1 [kg/m^3]"}, r"settings\['rho'\]: rho is an expression"),
            (
                {"tank.SF": "1 [flurbs]"},
                r"settings\['tank.SF'\]: \[flurbs\] isn't units",
            ),
        ],
    )
    def test_errors_name_the_setting(self, lib, settings, match):
        with pytest.raises(GPMError, match=match):
            loads(FIRST_LOOK, root=lib, settings=settings)
