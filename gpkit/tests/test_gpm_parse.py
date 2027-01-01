"GPM text to definitions: structure, expressions, and syntax errors by line."

import ast
import copy
import re
import sys
import textwrap

import pytest

from gpkit.gpm.parse import (
    DIMENSIONS,
    Constraint,
    Dimensions,
    GPMError,
    Group,
    Import,
    Param,
    Set,
    Use,
    Var,
    parse,
)

FIRST_LOOK = """\
import "materials.gpm" as mat

model SphericalTank "A spherical pressure vessel."
  uses V: volume "volume to hold"
  uses p: pressure "internal pressure"
  r [m] "inner radius"
  t [m] "wall thickness"
  r_m [m] "mean radius"
  m [kg] "mass"
  SF = 1.5 "safety factor on yield"
  t_min = 1 [mm] "minimum gauge"
  wall = mat::Aluminum()

  volume: V <= 4/3*pi*r^3
  stress: p*r/(2*t*wall.sigma/SF) + 0.1*p*SF/wall.sigma <= 1
  loose asme_range:
    t <= 0.356*r
    p <= 0.665*wall.sigma/SF
  gauge: t >= t_min
  tight mean_radius: r_m >= r + t/2
  mass: m >= wall.rho*(4*pi*r_m^2*t + pi*t^3/3)

model AirStore "Compressed air and the tank that holds it."
  minimize m
  param Tank: SphericalTank = SphericalTank
  m_air = 10 [kg] "mass of air to store"
  p = 2 [MPa] "storage pressure"
  T = 290 [K] "storage temperature"
  R_air = 287 [J/(kg*K)] "gas constant of air"
  rho [kg/m^3] = p/(R_air*T)
  V [m^3] = m_air/rho
  tank = Tank(V = V, p = p)
  m [kg] "total mass"

  mass: m >= m_air + tank.m
"""


class _Show(ast.NodeTransformer):
    "Quantities as text, parenthesized so the test sees what the units bind to."

    def visit_Quantity(self, node):
        return ast.Name(id=f"({ast.unparse(node.value)} [{node.units}])")


def show(node):
    "An expression as source text."
    return ast.unparse(_Show().visit(copy.deepcopy(node)))


def body(text):
    "The statements of one model whose body is text."
    return (
        parse("model M\n" + textwrap.indent(textwrap.dedent(text), "  ")).models[0].body
    )


def raises(text, match, line):
    "Parsing text raises match, reported at line."
    with pytest.raises(GPMError, match=match) as err:
        parse(textwrap.dedent(text))
    assert err.value.line == line


class TestFile:
    def test_the_first_look_example(self):
        f = parse(FIRST_LOOK, "store.gpm")
        assert f.imports == (Import("materials.gpm", "mat", line=1),)
        tank, store = f.models
        assert (tank.name, tank.description) == (
            "SphericalTank",
            "A spherical pressure vessel.",
        )
        assert [(type(s).__name__, s.name) for s in tank.body] == [
            ("Use", "V"),
            ("Use", "p"),
            ("Var", "r"),
            ("Var", "t"),
            ("Var", "r_m"),
            ("Var", "m"),
            ("Assign", "SF"),
            ("Assign", "t_min"),
            ("Assign", "wall"),
            ("Constraint", "volume"),
            ("Constraint", "stress"),
            ("Group", "asme_range"),
            ("Constraint", "gauge"),
            ("Constraint", "mean_radius"),
            ("Constraint", "mass"),
        ]
        volume = Dimensions("volume", DIMENSIONS["volume"])
        assert tank.body[0] == Use(
            "V", volume, None, line=4, description="volume to hold"
        )
        assert show(tank.body[9].expr) == "V <= 4 / 3 * pi * r ** 3"
        assert (store.body[0].sense, show(store.body[0].expr)) == ("minimize", "m")
        assert isinstance(store.body[1], Param)
        assert show(store.body[5].expr) == "(287 [J/(kg*K)])"
        assert show(store.body[8].expr) == "Tank(V=V, p=p)"

    def test_names_match_the_spelling_python_gives_an_expression(self):
        f = parse(
            'import "µ.gpm"\n'
            'model ϑ extends μ::ϕ implements ϵ "µ and ϕ"\n'
            "  override ϵ.café: x >= 1 [µm]\n"
        )
        assert f.imports == (Import("µ.gpm", "μ", line=1),)
        (model,) = f.models
        assert (model.name, model.extends, model.implements) == ("θ", "μ::φ", ("ε",))
        assert model.description == "µ and ϕ"
        (constraint,) = model.body
        assert constraint.name == "ε.café"
        assert constraint.expr.comparators[0].units == "µm"

    @pytest.mark.parametrize(
        "head", ["model M\n  uses x: ", "interface I\n  x: "], ids=["use", "interface"]
    )
    @pytest.mark.parametrize(
        "written, name", [("𝐭ime", "time"), ("magnetic_ﬁeld", "magnetic_field")]
    )
    def test_a_dimension_is_normalized_too(self, head, written, name):
        def dims(text):
            return parse(text).models[0].body[0].type

        assert dims(head + written) == dims(head + name)

    def test_a_library_import_finds_the_normalized_filename(self):
        f = parse("from lib import ϕ")
        assert f.imports == (Import("lib/φ.gpm", "φ", "lib", line=1),)

    def test_reserved_words_are_checked_after_normalization(self):
        raises("model M\n  ｍodel = 1", "is a reserved word", 2)

    def test_an_import_is_named_for_its_file(self):
        f = parse('import "parts/tank.gpm"')
        assert f.imports == (Import("parts/tank.gpm", "tank", line=1),)

    def test_an_import_from_a_library(self):
        f = parse("from lib/parts import tank\nfrom lib import tank as t")
        assert f.imports == (
            Import("lib/parts/tank.gpm", "tank", "lib", line=1),
            Import("lib/tank.gpm", "t", "lib", line=2),
        )

    @pytest.mark.parametrize(
        "line",
        [
            "from lib.parts import tank",
            "from lib/parts import tank.gpm",
            'from lib import "tank.gpm"',
            "from my-lib import tank",
            "from lib/ import tank",
            "from import tank",
            "from lib import a, b",
            "from lib",
        ],
    )
    def test_an_import_from_a_library_has_one_form(self, line):
        raises(line, "write from library/folder import file|expected a name", 1)

    @pytest.mark.parametrize("name", ["my-tank", "2tank", "model", "lambda", "a.b"])
    def test_a_files_name_must_be_a_name(self, name):
        raises(f'import "{name}.gpm"', "isn't a name; rename the file", 1)
        raises(f'import "{name}.gpm" as tank', "isn't a name; rename the file", 1)
        raises('import "tank.txt"', "isn't a .gpm file", 1)

    def test_another_files_name_is_one_name(self):
        "and :: with a space, or before a number, is a slice's."
        (a, b) = body("a = 2*lib::g\nb = x[1::2]")
        assert ast.unparse(a.expr.right) == "lib::g"
        assert ast.unparse(b.expr) == "x[1::2]"
        raises("model M\n  lib::x [m]", "is another file's", 2)
        raises("model M\n  lib::x.y = 2", "expected a path", 2)

    @pytest.mark.parametrize(
        "line", ["x[m]", "x(2)[m]", "uses x[m]", "x[m] growth 0.1"]
    )
    def test_units_need_a_space(self, line):
        raises(f"model M\n  {line}", "write a space before units: x", 2)

    @pytest.mark.parametrize("word", ["interface", "implements", "growth", "margin"])
    def test_words_reserved_for_the_language(self, word):
        raises(f"model M\n  {word} = 1", "is a reserved word", 2)

    @pytest.mark.parametrize(
        "text",
        [
            "model M\n  pi = 3",
            "model M\n  uses pi: length",
            "model M\n  override pi [m]",
            "model M\n  pi: x >= 1",
            "\nconst pi = 3",
        ],
    )
    def test_pi_is_reserved(self, text):
        raises(text, "'pi' is a reserved word", 2)

    def test_a_const_is_an_assign_owned_by_no_model(self):
        (g,) = parse('const g = 9.81 [m/s^2] "gravity"').consts
        assert (g.name, show(g.expr), g.description) == (
            "g",
            "(9.81 [m/s^2])",
            "gravity",
        )

    def test_extends_another_files_model(self):
        f = parse("model B extends lib::A\n  x [m]")
        assert f.models[0].extends == "lib::A"

    def test_comments_and_continued_lines(self):
        (c,) = body("""\
            # a comment
            fit: y >= (a*x  # inside a bracket, the line goes on
                       + b)
            """)
        assert show(c.expr) == "y >= a * x + b"

    @pytest.mark.parametrize(
        ("line", "sense", "expr"),
        [
            ("maximize margin A - B", "margin", "A - B"),
            ("maximize margin", "maximize", "margin"),
            ("maximize margin * x", "maximize", "margin * x"),
        ],
    )
    def test_a_name_after_margin_makes_a_margin(self, line, sense, expr):
        (objective,) = body(line)
        assert (objective.sense, show(objective.expr)) == (sense, expr)


class TestDeclarations:
    def test_variables(self):
        r, eta, x = body("r [m]\neta\nx(N - 1) [m/s]")
        assert r == Var("r", "m", None, line=2)
        assert eta.units == ""
        assert (x.units, show(x.shape)) == ("m/s", "N - 1")

    def test_growth_after_units(self):
        m, f, v = body('m [kg] growth 0.1 "mass"\nf growth 0\nv(3) [N] growth 0.2')
        assert m == Var("m", "kg", None, 0.1, line=2, description="mass")
        assert (f.units, f.growth) == ("", 0)
        assert (v.units, v.growth) == ("N", 0.2)

    def test_units_keep_their_spelling_and_a_space_multiplies(self):
        "Run together, N m would be Nm, which pint reads as number*meter"
        T, rho = body("T [N m]\nrho [kg/m^3]")
        (c,) = body("c: T >= 2 [ft lbf]")
        assert (T.units, rho.units, show(c.expr)) == (
            "N m",
            "kg/m^3",
            "T >= (2 [ft lbf])",
        )

    def test_uses(self):
        text = 'uses p: pressure\nuses q(N): 1/time\nuses pipe: lib::Pipe "the pipe"'
        p, q, pipe = body(text)
        assert (p.type.text, q.type.text) == ("pressure", "1/time")
        assert (pipe.type, pipe.description) == ("lib::Pipe", "the pipe")
        assert show(q.shape) == "N"
        raises("model M\n  uses pipe", "a use states its type: uses pipe: Model", 2)
        raises("model M\n  uses pipe(2): Pipe", "pipe is one submodel", 2)
        raises("model M\n  uses n: integer", "integer is a param's type", 2)

    def test_a_model_isnt_named_for_a_dimension(self):
        "Only a type follows a use's colon, so anything else can be."
        raises("model volume\n  x [m]", "volume is a dimension", 1)
        (power,) = body("uses power: power")
        assert power.type.text == "power"

    @pytest.mark.parametrize(
        ("written", "same"),
        [
            ("charge/time", "current"),
            ("1/time", "frequency"),
            ("force*1*time", "mass*speed"),
            ("(mass/length)*speed^2", "force"),
            ("area^0.5", "length"),
            ("time^-1", "frequency"),
            ("length/length", "dimensionless"),
            ("voltage*current", "power"),
        ],
    )
    def test_a_type_is_what_its_dimensions_work_out_to(self, written, same):
        a, b = body(f"uses a: {written}\nuses b: {same}")
        assert a.type.dims == b.type.dims

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("uses V [m^3]", "a use states a type, not units: V: volume"),
            ("uses eta [-]", "a use states a type, not units: eta: dimensionless"),
            ("uses W: 1*lbf", "lbf is a unit: write its dimension, force"),
            ("uses E: J*1", "write its dimension, torque or energy"),
            ("uses V: 1/flurbs", "flurbs isn't a dimension"),
            ("uses V: 2*length", "a type is dimension names"),
            ("uses V: length^n", "n isn't a dimension"),
            ("uses V: length(time)", "a type is dimension names"),
            ("uses V: length + length", "a type is dimension names"),
            ("uses V:", "expected an expression"),
        ],
    )
    def test_a_type_is_made_of_dimensions(self, line, match):
        raises(f"model M\n  {line}", match, 2)

    def test_params(self):
        N, Tank = body("param N: integer = 5\nparam Tank: lib::Tank = Welded")
        assert (N.name, N.type, show(N.default)) == ("N", "integer", "5")
        assert (Tank.type, show(Tank.default)) == ("lib::Tank", "Welded")

    @pytest.mark.parametrize(
        "line",
        [
            "param N = 5",
            "param N: integer",
            "param N: = 5",
            "param L: length = 5",
            "param x: mass/energy = 5",
        ],
    )
    def test_a_param_states_a_type_and_a_default(self, line):
        raises(f"model M\n  {line}", "write param name: type = default", 2)

    def test_expressions_state_their_units(self):
        V, dT, eta = body("V [m^3] = m/rho\ncomputed dT [K] = a - b\neta [-] = a/b")
        assert (V.units, V.computed) == ("m^3", False)
        assert (dT.units, dT.computed) == ("K", True)
        assert eta.units == ""
        raises("model M\n  computed x(2) = y", "computed is written", 2)

    def test_assignments(self):
        sub, array, value, element = body(
            "pipe = Pipe(Q = 2*Q_in)\npoints(N) = Point(Q = [2, 5] [L/s])\ntank.SF = 2"
            "\nM[-1] = sum(c)"
        )
        assert sub.count is None
        assert show(array.count) == "N"
        assert show(array.expr) == "Point(Q=([2, 5] [L/s]))"
        assert isinstance(value, Set)
        assert show(value.target) == "tank.SF"
        assert isinstance(element, Set)
        assert show(element.target) == "M[-1]"


class TestConstraints:
    @pytest.mark.parametrize("check", ["tight", "loose"])
    def test_a_check_is_a_prefix(self, check):
        (c,) = body(f"{check} power: P >= Q*dp/eta")
        assert (c.name, c.check) == ("power", check)

    def test_a_check_can_mark_a_group(self):
        (g,) = body("loose fit_range:\n    Re >= 1e4\n    Re <= 1e6")
        assert (g.check, [m.check for m in g.members]) == ("loose", [None, None])

    def test_override_may_name_a_member_of_a_group(self):
        (c,) = body("override tight geometry.volume: V <= r^3")
        assert (c.name, c.override, c.check) == ("geometry.volume", True, "tight")

    def test_a_group_numbers_its_unlabeled_members(self):
        (group,) = body("""\
            walls:
              t >= 0.01*r
              thick: t >= 1 [mm]
              m >= rho*r^2*t
            """)
        assert isinstance(group, Group)
        assert [m.name for m in group.members] == [0, "thick", 1]
        assert all(isinstance(m, Constraint) for m in group.members)


class TestUnits:
    @pytest.mark.parametrize(
        ("text", "shown"),
        [
            ("h/(1000 [ft])", "h / (1000 [ft])"),
            ("h/(-2 [m])", "h / -(2 [m])"),
            ("(1/2) [m]", "(1 / 2 [m])"),
            ("(10^-3) [m]", "(10 ** (-3) [m])"),
            ("2*400 [m]", "2 * (400 [m])"),
            ("1/x - 2 [m]", "1 / x - (2 [m])"),
            ("2 [m]^2", "(2 [m]) ** 2"),
            ("0.5 [kg] + rho*R^2", "(0.5 [kg]) + rho * R ** 2"),
            ("-3 [m]", "-(3 [m])"),
            ("T[1:] + T[:-1]", "T[1:] + T[:-1]"),
        ],
    )
    def test_units_bind_to_the_number_before_them(self, text, shown):
        (value,) = body(f"v = {text}")
        assert show(value.expr) == shown

    @pytest.mark.parametrize(
        ("text", "units"),
        [
            ("3/2 [m]", "m"),
            ("h/1000 [ft]", "ft"),
            ("h/-2 [m]", "m"),
            ("h/(3/2) [m]", "m"),
            ("h/[1, 2] [m]", "m"),
            ("10 [m]/2 [s]", "s"),
            ("1/2 [-]", "-"),
            ("2^3 [m]", "m"),
            ("10^-3 [m]", "m"),
        ],
    )
    def test_units_right_after_a_division_or_power_are_refused(self, text, units):
        message = f"need parentheses, for example (3/2) [{units}] or 3/(2 [{units}])"
        raises(f"model M\n  y = {text}", re.escape(message), 2)

    @pytest.mark.parametrize("text", ["2) [m]", "x/2) [m]", "2] [m]"])
    def test_units_after_an_extra_closing_bracket(self, text):
        message = "can't read this expression"
        if sys.version_info < (3, 12):  # Python 3.11 only: its tokenizer fails first
            message = "a bracket is never closed"
        raises(f"model M\n  y = {text}", message, 2)

    @pytest.mark.parametrize("text", ["x [m]", "h/x [m]", "h/(x + 1) [m]"])
    def test_units_after_a_name_are_refused(self, text):
        raises(f"model M\n  y = {text}", r"units \[m\] follow a number", 2)


class TestTokens:
    "GPM's tokens are its own list, not whatever Python's tokenizer reads."

    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("y = 2**3", "GPM has no '**': a power is written ^"),
            ("y = 0x10", "GPM has no '0x10'"),
            ("y = 1_000", "GPM has no '1_000'"),
            ("y = 2j", "GPM has no '2j'"),
            ("y = 7 // 2", "GPM has no '//'"),
            ("c: x != y", "GPM has no '!"),
            ("y = 1; z = 2", "GPM has no ';'"),
            ("y = 2 $ 3", "GPM has no '$'"),
            ("y = 2 € 3", "GPM has no '€'"),
            ("y = 2 +\xa03", r"GPM has no '\xa0"),
            ("y = 2\xa0", r"GPM has no '\xa0'"),
            ("\ufeffy = 2", r"GPM has no '\ufeff"),
            ("y [m] 'radius'", "a description is in double quotes"),
            ('y [m] """radius"""', '"""radius"""'),
            ('y [m] r"radius"', 'r"radius"'),
            ('y [m] f"radius"', 'f"'),
        ],
    )
    def test_what_gpm_doesnt_have_is_refused(self, line, match):
        raises(f"model M\n  x [m]\n  {line}", re.escape(match), 3)

    @pytest.mark.parametrize("number", ["2", "2.", "0.5", ".5", "1e3", "1.5E-3"])
    def test_decimal_numbers(self, number):
        (y,) = body(f"y = {number}")
        assert y.expr.value == float(number)

    @pytest.mark.parametrize(
        "text", ["c: x >= y \\\n    + z", "c: x >= (y \\\n    + z)", r'x [m] "a\nb"']
    )
    def test_a_backslash_is_refused(self, text):
        raises(f"model M\n  {text}", "no backslash; to continue a line, put", 2)

    @pytest.mark.parametrize("quote", ['"', "'", '"""'])
    def test_a_quote_never_closed(self, quote):
        raises(f"model M\n  x [m] {quote}radius (inner", "a quote is never closed", 2)

    @pytest.mark.parametrize(
        "units", ["%", "‰", "°", "°C", "Δ°C", "m²", "kg/m³", "N °", "µm", "Ω", "m^-0.5"]
    )
    def test_units_may_have_symbols(self, units):
        "gpkit shows m², so units copied from its output can be read."
        x, y, c = body(f"x [{units}]\ny = [1, 2] [{units}]\nc: x >= (2 [{units}])")
        assert x.units == y.expr.units == c.expr.comparators[0].units == units

    @pytest.mark.parametrize(
        "units",
        ["m**2", "m//s", "m;s", "m, s", "m == s", "m$", "m!", "m @ s", "m\xa0s", "m/0"],
    )
    def test_units_have_no_other_symbols(self, units):
        "pint skips what it doesn't know, so m$ would be read as m."
        raises(f"model M\n  x [{units}]", "isn't units", 2)

    def test_a_power_in_units(self):
        raises("model M\n  x [m**2]", r"isn't units: a power is written \^", 2)

    @pytest.mark.skipif(
        sys.version_info < (3, 12), reason="Python 3.11's tokenizer can't read one"
    )
    def test_a_name_may_have_a_combining_accent(self):
        (x,) = body("x\u0302 [m]")
        assert x.name == "x\u0302"

    def test_a_comment_may_hold_anything(self):
        (x,) = body(r"""x [m] "size #1"  # a\b, 'c' ** "d\" $""")
        assert x.description == "size #1"

    @pytest.mark.parametrize("text", ["x >= y +\n    z", "x >= y\n    + z"])
    def test_a_line_continued_without_parentheses(self, text):
        raises(f"model M\n  c: {text}", "to continue a line, put the expression in", 2)

    def test_a_const_continued_without_parentheses(self):
        raises("const g = 9.81\n  + 1", "to continue a line, put the expression in", 1)


class TestErrors:
    @pytest.mark.parametrize(
        ("line", "match"),
        [
            ("x >= y", "a constraint needs a label"),
            ("c: x > y", "no strict inequalities"),
            ("c: x <= y <= z", "not a chain"),
            ("c: x", "compares two sides"),
            ("lambda [m]", "reserved word"),
            ("tight [m]", "reserved word"),
            ("loose [m]", "reserved word"),
            ("tight y = 2", "tight is written before a constraint's label"),
            ("tight loose c: x <= y", "tight or loose, not both"),
            ("a.b: x <= y", "a label is one name"),
            ('c: x <= "y" + z', "a string can only end a line"),
            ("c: x <= [y for y in z]", "reserved word"),
            ("x y z", "can't read this line"),
            ("m [kg] growth f", "growth is followed by a number"),
            ("uses m [kg] growth 0.1", "can't read this line"),
            ("override minimize r", "an objective is a plain line"),
        ],
    )
    def test_each_error_names_its_line(self, line, match):
        raises(f"model M\n  r [m]\n  {line}", match, 3)

    def test_a_file_holds_only_blocks(self):
        raises("x [m]", "a file holds import, const, model and interface", 1)
        raises(
            "problem M\n  minimize x",
            "a file holds import, const, model and interface",
            1,
        )

    def test_an_unclosed_bracket(self):
        raises("model M\n  c: x <= (y", "never closed", 2)

    def test_an_objective_isnt_a_group_member(self):
        raises("model M\n  walls:\n    minimize x", "an objective is a plain line", 3)

    def test_a_group_needs_members(self):
        raises("model M\n  walls:", "needs indented constraints", 2)

    def test_a_model_states_its_objective(self):
        (objective,) = body("minimize x")
        assert (objective.sense, show(objective.expr)) == ("minimize", "x")
