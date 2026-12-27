"Importing from an installed library, whose files are named the same everywhere."

from importlib.machinery import ModuleSpec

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
    "The library blocklib in the folder site, with no Python in it."
    lib = write(site / "blocklib", top=TOP, library="# Blocks.\n")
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
            ("from __main__ import a", "__main__ isn't installed"),
            ("from folder import a", "folder has no library.gpm in its top folder"),
        ],
    )
    def test_a_file_that_isnt_there(self, tmp_path, project, line, match):
        write(tmp_path / "site" / "folder", a=PHYSICS)
        write(project, mine=line + "\n")
        raises(project / "mine.gpm", f"mine.gpm:1: .*{match}")

    def test_a_librarys_folder_has_its_name(self, tmp_path, project, monkeypatch):
        "Else its files would be named one way imported and another loaded directly."
        src = write(tmp_path / "src", library="", a=PHYSICS)
        other = ModuleSpec("other", None, is_package=True)
        other.submodule_search_locations.append(str(src))
        monkeypatch.setattr("gpkit.gpm.build.find_spec", {"other": other}.get)
        write(project, mine="from other import a\n")
        raises(project / "mine.gpm", "other is installed from a folder named src")

    @pytest.mark.parametrize("linked", ["blocklib", "blocklib/parts", "each file"])
    def test_an_installed_library_may_be_links(self, tmp_path, lib, project, linked):
        "To the whole folder, to one in it, or, as uv can install it, file by file."
        links = lib.rglob("*.gpm") if linked == "each file" else [lib.parent / linked]
        for n, path in enumerate(list(links)):
            path.symlink_to(path.rename(tmp_path / f"kept{n}"))
        assert load(project / "mine.gpm").to_ir()["gpm"]["files"][1:] == [
            "blocklib/parts/block.gpm",
            "blocklib/parts/physics.gpm",
        ]

    def test_a_library_inside_another_is_its_own(self, project, lib):
        write(lib / "parts", library="")
        raises(project / "mine.gpm", "block.gpm is in another library, parts")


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

    def test_two_files_of_one_name(self, project, lib):
        own = write(project / "blocklib" / "parts", block=BLOCK, physics=PHYSICS)
        text = 'import "blocklib/parts/block.gpm" as own\n' + MINE
        write(project, mine=text)
        name, parts = "blocklib/parts/block.gpm", lib / "parts"
        both = f"two files are named {name}: {own}/block.gpm and {parts}/block.gpm"
        raises(project / "mine.gpm", both)

    def test_a_librarys_from_itself_reads_its_own_copy(self, tmp_path, lib):  # noqa: ARG002
        "Not the one installed, so a checkout's edits are what is read."
        checkout = write_library(tmp_path / "checkout")
        write(checkout, top="from blocklib/parts import physics\n" + TOP)
        read = files(load(checkout / "top.gpm")).values()
        assert all(path.is_relative_to(checkout.resolve()) for path in read)

    def test_a_librarys_folder_name_is_a_name(self, tmp_path):
        path = write(tmp_path / "my-lib", library="", physics=PHYSICS) / "physics.gpm"
        raises(path, "my-lib isn't a name: library.gpm goes in the folder Python")

    def test_a_python_package_is_not_a_library(self, tmp_path):
        "Its files are named and imported by path, as in any folder."
        write(tmp_path / "models", physics=PHYSICS, block=BLOCK)
        text = 'import "../models/block.gpm"\nmodel Mine extends block::Block\n'
        tests = write(tmp_path / "tests", mine=text)
        for folder in (tmp_path, tests):
            (folder / "__init__.py").touch()
        ir = load(tests / "mine.gpm").to_ir()
        assert ir["gpm"]["files"][:2] == ["mine.gpm", "../models/block.gpm"]

    def test_library_gpm_holds_only_comments(self, tmp_path):
        path = write(tmp_path, library="# Blocks.\n" + PHYSICS) / "library.gpm"
        raises(path, "library.gpm:2: library.gpm marks a library: it holds only")

    def test_text_is_outside_every_library(self, lib, monkeypatch):
        monkeypatch.chdir(lib)
        for root in (None, lib):
            assert loads(MINE, root=root).to_ir()["gpm"]["files"][0] == "<text>"
        with pytest.raises(GPMError, match="write from blocklib import top"):
            loads('import "top.gpm"\n', root=lib)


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
