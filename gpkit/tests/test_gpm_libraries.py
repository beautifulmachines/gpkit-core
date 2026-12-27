"Importing from an installed library, whose files are named the same everywhere."

import pytest

import gpkit
from gpkit.gpm import GPMError, files, load, loads
from gpkit.tests.test_gpm_build import cost

PHYSICS = "const g = 10 [m/s^2]\n"

BLOCK = """\
import "physics.gpm"
model Block
  minimize W
  W [N]
  m = 2 [kg]
  weight: W >= m*physics::g
model Heavy extends Block
  override m = 5 [kg]
"""

TOP = """\
import "parts/block.gpm"
model Pair
  minimize block.W
  param Part: block::Block = block::Block
  block = Part()
"""

MINE = """\
from blocklib/parts import block
model Mine extends block::Block
  override m = 3 [kg]
"""


def write(folder, **texts):
    "Each text as folder/name.gpm, and the folder."
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / f"{name}.gpm").write_text(text)
    return folder


def write_library(site):
    "The library blocklib in the folder site. Only its top folder has an __init__.py."
    lib = write(site / "blocklib", top=TOP)
    (lib / "__init__.py").touch()
    write(lib / "parts", physics=PHYSICS, block=BLOCK)
    return lib


@pytest.fixture(name="lib")
def fixture_lib(tmp_path, monkeypatch):
    "blocklib, installed."
    monkeypatch.syspath_prepend(tmp_path / "site")
    return write_library(tmp_path / "site")


@pytest.fixture(name="project")
def fixture_project(tmp_path):
    "A folder outside the library, whose mine.gpm extends the library's model."
    return write(tmp_path / "project", mine=MINE)


def raises(path, match, **kwargs):
    with pytest.raises(GPMError, match=match):
        load(path, **kwargs)


class TestNames:
    "A library file's name starts with the library's, whatever is loaded first."

    @pytest.mark.parametrize("first", ["parts/block.gpm", "top.gpm", "mine"])
    def test_a_ref_is_the_same_whatever_is_loaded_first(self, lib, project, first):
        path = project / "mine.gpm" if first == "mine" else lib / first
        model = "Block" if first == "parts/block.gpm" else None
        ir = load(path, model).to_ir()
        assert "blocklib/parts/physics::g" in ir["variables"]
        assert "blocklib/parts/block::Block" in ir["gpm"]["definitions"]
        assert "blocklib/parts/block.gpm" in ir["gpm"]["files"]

    def test_the_ir_is_the_same_wherever_the_library_is(self, tmp_path):
        here, there = (write_library(tmp_path / d) for d in ("a", "b/deeper"))
        settings = {"Part": "blocklib/parts/block::Heavy"}
        a, b = (load(lib / "top.gpm", settings=settings) for lib in (here, there))
        assert a.to_ir() == b.to_ir()
        assert cost(a) == pytest.approx(50)

    def test_the_short_name_in_a_setting_says_what_to_write(self, lib):
        raises(
            lib / "top.gpm",
            "write blocklib/parts/block::Heavy",
            settings={"Part": "block::Heavy"},
        )

    def test_a_projects_own_files_are_named_from_the_loaded_one(self, project, lib):  # noqa: ARG002
        assert load(project / "mine.gpm").to_ir()["gpm"]["files"] == [
            "mine.gpm",
            "blocklib/parts/block.gpm",
            "blocklib/parts/physics.gpm",
        ]


@pytest.mark.usefixtures("lib")
class TestFrom:
    def test_it_extends_a_librarys_model(self, project):
        assert cost(load(project / "mine.gpm")) == pytest.approx(30)

    def test_as_renames_it(self, project):
        text = MINE.replace("import block", "import block as b").replace(
            "block::", "b::"
        )
        write(project, mine=text)
        assert cost(load(project / "mine.gpm")) == pytest.approx(30)

    def test_from_the_librarys_top_folder(self, project):
        write(project, mine="from blocklib import top\nmodel Two extends top::Pair\n")
        assert cost(load(project / "mine.gpm")) == pytest.approx(20)

    def test_a_root_limits_only_relative_imports(self, project):
        assert cost(load(project / "mine.gpm", root=project)) == pytest.approx(30)
        assert cost(loads(MINE, root=project)) == pytest.approx(30)
        assert cost(loads(MINE)) == pytest.approx(30)

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("from nolib import a", "nolib isn't installed in this Python environment"),
            ("from blocklib/parts import a", "blocklib/parts has no a.gpm"),
            ("from folder import a", "folder has no __init__.py"),
        ],
    )
    def test_a_file_that_isnt_there(self, tmp_path, project, line, match):
        write(tmp_path / "site" / "folder", a=PHYSICS)
        write(project, mine=line + "\n")
        raises(project / "mine.gpm", f"mine.gpm:1: .*{match}")


class TestBoundary:
    "A relative import stays in its library, or out of every one."

    def test_into_a_library(self, tmp_path, lib):  # noqa: ARG002
        text = 'import "site/blocklib/parts/block.gpm"\n'
        path = write(tmp_path, mine=text) / "mine.gpm"
        raises(
            path, "is in the library blocklib: write from blocklib/parts import block"
        )

    def test_out_of_a_library(self, tmp_path, lib):
        write(tmp_path / "site", stray=PHYSICS)
        write(lib, top='import "../stray.gpm"\n')
        raises(lib / "top.gpm", "leaves the library blocklib")

    def test_two_files_of_one_name(self, project, lib):  # noqa: ARG002
        write(project / "blocklib" / "parts", block=BLOCK, physics=PHYSICS)
        text = 'import "blocklib/parts/block.gpm" as own\n' + MINE
        write(project, mine=text)
        raises(project / "mine.gpm", "two files are named blocklib/parts/block.gpm")

    def test_a_library_inside_another_package(self, tmp_path, project, lib):  # noqa: ARG002
        "Its files' names would depend on what is above it."
        (tmp_path / "site" / "__init__.py").touch()
        raises(project / "mine.gpm", "an __init__.py above blocklib")

    def test_text_alone_is_named_the_same_in_any_folder(self, lib, monkeypatch):
        monkeypatch.chdir(lib)
        assert loads(MINE).to_ir()["gpm"]["files"][0] == "<text>"


class TestFiles:
    def test_each_files_name_and_where_it_was_read(self, project, lib):
        model = load(project / "mine.gpm")
        assert files(model) == {
            "mine.gpm": (project / "mine.gpm").resolve(),
            "blocklib/parts/block.gpm": (lib / "parts/block.gpm").resolve(),
            "blocklib/parts/physics.gpm": (lib / "parts/physics.gpm").resolve(),
        }
        assert list(files(model)) == model.to_ir()["gpm"]["files"]

    @pytest.mark.usefixtures("lib")
    def test_text_was_read_from_no_file(self):
        assert "<text>" not in files(loads(MINE))

    def test_a_python_model_has_none(self):
        x = gpkit.Variable("x")
        assert not files(gpkit.Model(x, [x >= 1]))
