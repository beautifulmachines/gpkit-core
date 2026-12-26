"GPM interfaces: what a model that implements one must have, and what fits a slot."

import re

import pytest

from gpkit.gpm import GPMError
from gpkit.tests.test_gpm_build import build, cost

VEHICLE = """\
interface PowerSystem "What powers the vehicle."
  W: mass "installed mass"
  P_max: power "greatest shaft power"

model Battery implements PowerSystem "Cells and a motor."
  W [kg] "cells, motor and wiring"
  P_max = 400 [W] "greatest shaft power, the motor's rating"
  cells = Cells()
  mass: W >= 1.2*cells.W

model Cells
  W = 10 [kg]

model Engine implements PowerSystem
  W = 5 [kg]
  P_max = 600 [W]

model Vehicle "Carries a payload on a power system of its choice."
  param Power: PowerSystem = Battery
  power = Power()
  m [kg]
  minimize m
  total: m >= power.W
"""

SLOTS = """\
interface Lifts
  S: area
interface Holds
  V: volume
  S: area
model Plain
  S = 2 [m^2]
model Rect extends Plain implements Lifts
model Tapered extends Rect implements Lifts + Holds
  V = 3 [m^3]
model Good
  minimize x
  x
  c: x >= 1
"""


def errs(tmp_path, text, match, model=None, line=None):
    with pytest.raises(GPMError, match=match) as err:
        build(tmp_path, text, model)
    assert line in (None, err.value.line)


class TestSolve:
    def test_peers_fill_one_param(self, tmp_path):
        assert cost(build(tmp_path, VEHICLE)) == pytest.approx(12)
        engine = build(tmp_path, VEHICLE, settings={"Power": "Engine"})
        assert cost(engine) == pytest.approx(5)

    def test_a_zero_is_a_variable(self, tmp_path):
        text = VEHICLE.replace("W = 5 [kg]", "W = 0 [kg]").replace(
            "m >= power.W", "m >= power.W + 1 [kg]"
        )
        assert cost(build(tmp_path, text, settings={"Power": "Engine"})) == (
            pytest.approx(1)
        )

    def test_an_interface_in_another_file(self, tmp_path):
        interface, rest = VEHICLE.split("model Battery")
        rest = 'import "roles.gpm"\nmodel Battery' + rest
        rest = rest.replace("PowerSystem", "roles::PowerSystem")
        model = build(tmp_path, rest, roles=interface)
        assert cost(model) == pytest.approx(12)

    def test_a_vector_sized_by_a_listed_param(self, tmp_path):
        text = """\
        interface Legs
          param N: integer
          t(N): time
        model Two implements Legs
          param N: integer = 2
          t = [1, 2] [hr]
        model Free implements Legs
          param N: integer = 3
          t(N) [hr]
          floor: t >= 1 [hr]
        model Trip
          param Plan: Legs = Two
          plan = Plan()
          T [hr]
          minimize T
          total: T >= sum(plan.t)
        """
        assert cost(build(tmp_path, text)) == pytest.approx(3)
        free = build(tmp_path, text, settings={"Plan": "Free"})
        assert cost(free) == pytest.approx(3)
        wrong = text.replace("t = [1, 2] [hr]", "t = [1, 2, 4] [hr]")
        errs(tmp_path, wrong, r"Legs lists t, which has shape \(3,\), not \(2,\)")


class TestImplements:
    @pytest.mark.parametrize(
        ("old", "new", "why"),
        [
            ("  W = 5 [kg]\n", "", "and has no W"),
            ("W = 5 [kg]", "W = 5 [N]", "so W must have the dimensions of mass"),
            ("W = 5 [kg]", "W = Cells()", "so W must be a variable"),
            ("W = 5 [kg]", "uses W: mass", "so W must be a variable"),
            ("W = 5 [kg]", "W(2) [kg]", "so W must have the same shape"),
        ],
    )
    def test_what_a_variable_must_be(self, tmp_path, old, new, why):
        text = VEHICLE.replace(old, new)
        assert text != VEHICLE
        errs(tmp_path, text, f"Engine implements PowerSystem, {why}")

    @pytest.mark.parametrize(
        ("lines", "why"),
        [
            ("param T: Plain = Plain\n  uses w: Plain", "T must have type Rect"),
            ("param T: Rect = Rect\n  uses w: Plain", "w must have type Rect"),
            ("param T: Rect = Rect\n  w = Rect()", "w must be a use"),
            ("param T: Tapered = Tapered\n  uses w: Tapered", None),
        ],
    )
    def test_uses_and_params_are_as_narrow_or_narrower(self, tmp_path, lines, why):
        text = f"{SLOTS}interface I\n  param T: Rect\n  uses w: Rect\n"
        text += f"model M implements I\n  {lines}\n"
        if why:
            errs(tmp_path, text, f"M implements I, so {why}", "Good")
        else:
            build(tmp_path, text, "Good")

    def test_a_sum_is_not_a_monomial(self, tmp_path):
        text = VEHICLE.replace("  W [kg] ", "  W [kg] = cells.W + 1 [kg] ").replace(
            "  mass: W >= 1.2*cells.W\n", ""
        )
        line = text.splitlines().index(
            '  W [kg] = cells.W + 1 [kg] "cells, motor and wiring"'
        )
        errs(
            tmp_path, text, "PowerSystem lists W, which isn't a monomial", line=line + 1
        )

    def test_a_child_is_checked_too(self, tmp_path):
        text = SLOTS + "model Two extends Rect\n  override S = 3 [m]\n"
        errs(tmp_path, text, "override S must have the dimensions", "Good")
        text = SLOTS.replace("S = 2 [m^2]", "u = 1\n  S [m^2] = u*2 [m^2] + 1 [m^2]")
        text += "model Root\n  minimize r.S\n  r = Rect()\n"
        errs(tmp_path, text, "Lifts lists S, which isn't a monomial", "Root")

    def test_interfaces_must_agree(self, tmp_path):
        text = SLOTS.replace("  V: volume\n  S: area", "  V: volume\n  S: length")
        errs(tmp_path, text, "Lifts and Holds list S differently", "Good")

    def test_interfaces_in_two_files_agree_on_a_joined_type(self, tmp_path):
        roles = "interface A\ninterface B\ninterface I\n  uses w: A + B\n"
        text = """\
        import "roles.gpm"
        interface J
          uses w: roles::B + roles::A
        model M implements roles::I + J
          uses w: roles::A + roles::B
        model Good
          minimize x
          x
          c: x >= 1
        """
        build(tmp_path, text, "Good", roles=roles)

    def test_a_growth_fraction_may_be_listed(self, tmp_path):
        text = """\
        interface Grows
          W: mass
          f_growth_W: dimensionless
        model Part implements Grows
          W [kg] growth 0.1
          c: W >= 1 [kg]
        model Root
          param P: Grows = Part
          p = P()
          p.f_growth_W = 0.5
          m [kg]
          minimize m
          c: m >= p.W
        """
        assert cost(build(tmp_path, text)) == pytest.approx(1.5)

    @pytest.mark.parametrize("line", ["t(n): time", "uses t(n): time"])
    def test_a_size_reads_only_what_the_interface_lists(self, tmp_path, line):
        text = f"const n = 2\ninterface I\n  {line}\n"
        why = "an interface's sizes are made of numbers and names it lists, not n"
        errs(tmp_path, text, why, line=3)


class TestSlots:
    @pytest.mark.parametrize(
        ("kind", "fits"),
        [
            ("Plain", ["Plain", "Rect", "Tapered"]),
            ("Rect", ["Rect", "Tapered"]),
            ("Lifts", ["Rect", "Tapered"]),
            ("Holds", ["Tapered"]),
            ("Lifts + Holds", ["Tapered"]),
        ],
    )
    def test_what_fits_is_at_or_below_the_type(self, tmp_path, kind, fits):
        text = f"{SLOTS}model Owner\n  param P: {kind} = Tapered\n  p = P()\n"
        text += "  minimize p.S\n"
        for name in ("Plain", "Rect", "Tapered"):
            given = {"P": name}
            if name in fits:
                build(tmp_path, text, "Owner", settings=given)
                continue
            why = re.escape(f"param P has type {kind}, and {name} isn't one")
            with pytest.raises(GPMError, match=why):
                build(tmp_path, text, "Owner", settings=given)
        gpm = build(tmp_path, text, "Owner").to_ir()["gpm"]
        choices = gpm["definitions"]["main::Owner"]["params"]["P"]
        assert sorted(choices) == [f"main::{name}" for name in fits]

    def test_a_joined_use_reads_what_either_lists(self, tmp_path):
        text = SLOTS + (
            "model Reader\n  uses w: Lifts + Holds\n  h [m]\n  c: h >= w.V/w.S\n"
            "model Lifter\n  uses w: Lifts\n  r = Reader(w = w)\n"
        )
        errs(tmp_path, text, r"has type Lifts \+ Holds, and w has type Lifts", "Good")
        text = text.replace("uses w: Lifts\n", "uses w: Holds + Lifts\n")
        build(tmp_path, text, "Good")
        errs(tmp_path, text.replace("w.V", "w.b"), "w has no b", "Good")
        joined = text.replace("Lifts + Holds\n  h", "Lifts + Plain\n  h")
        errs(tmp_path, joined, "Plain is a model, not an interface", "Good")

    @pytest.mark.parametrize("line", ["c: x >= k.N", "k.N = 7"])
    def test_a_use_is_not_read_or_set_through_a_slot(self, tmp_path, line):
        text = """\
        interface Case
          uses N: dimensionless
        model Maneuver implements Case
          uses N: dimensionless
        model Root
          param K: Case = Maneuver
          N = 5
          x
          minimize x
          k = K(N = N)
          floor: x >= N
        """
        assert cost(build(tmp_path, text)) == pytest.approx(5)
        text = text.replace("floor: x >= N", f"floor: x >= N\n          {line}")
        errs(tmp_path, text, "k.N is a use Case lists: read what is bound", line=12)

    def test_a_default_that_reads_a_listed_param(self, tmp_path):
        text = """\
        interface Sized
          param N: integer
        model Three implements Sized
          param N: integer = 3
        model Flow
          uses s: Sized
          param M: integer = 2*s.N
          x = linspace(1, 2, M)
        model Root
          s = Three()
          flow = Flow(s = s)
          y
          minimize y
          c: y >= sum(flow.x)
        """
        assert cost(build(tmp_path, text)) == pytest.approx(9)

    @pytest.mark.parametrize(
        ("lines", "why"),
        [
            ("model A extends Lifts", "Lifts is an interface: write implements Lifts"),
            ("model A implements Plain", "Plain is a model, not an interface"),
            ("model A implements Missing", "Missing isn't defined"),
            ("model A\n  a = Lifts()", "Lifts is an interface: place a model"),
            ("model A\n  param P: Lifts = Lifts", "P takes a model, and Lifts is an"),
            ("model A\n  param Lifts: Rect = Rect", "Lifts is defined in this file"),
        ],
    )
    def test_an_interface_is_only_a_type(self, tmp_path, lines, why):
        errs(tmp_path, f"{SLOTS}{lines}\n", why, "Good")

    def test_an_interface_is_never_the_root_or_a_choice(self, tmp_path):
        errs(tmp_path, VEHICLE, "PowerSystem is an interface: solve", "PowerSystem")
        with pytest.raises(GPMError, match="Power takes a model, and PowerSystem is"):
            build(tmp_path, VEHICLE, settings={"Power": "PowerSystem"})


def test_ir(tmp_path):
    definitions = build(tmp_path, VEHICLE).to_ir()["gpm"]["definitions"]
    assert definitions["main::Battery"]["implements"] == ["main::PowerSystem"]
    assert "implements" not in definitions["main::Vehicle"]
    interface = definitions["main::PowerSystem"]
    assert interface["interface"] is True
    assert interface["names"] == {"W": ["variable", 2], "P_max": ["variable", 3]}


@pytest.mark.parametrize(
    ("lines", "why"),
    [
        ("interface I extends J", "write interface Name"),
        ("interface I\n  W [kg]", "an interface only lists"),
        ("interface I\n  W = 3 [kg]", "an interface only lists"),
        ("interface I\n  W [kg]: mass", "an interface states W's type, not units"),
        ("interface I\n  c: W >= 3", "a comparison is written only as a constraint"),
        ("interface I\n  param N: integer = 3", "an interface only lists"),
        ("interface I\n  W: mass\n  W: mass", "W is declared twice"),
        ("model M\n  param N: integer", "write param name: type = default"),
        ("model M implements", "implements takes interfaces"),
        ("model M implements A, B", "implements takes interfaces"),
        ("model M implements A extends B", "implements takes interfaces"),
    ],
)
def test_syntax_errors(tmp_path, lines, why):
    errs(tmp_path, lines + "\n", why)
