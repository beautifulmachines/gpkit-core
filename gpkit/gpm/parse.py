"""GPM text to definitions.

Structure comes from Python's tokenizer, which already reads comments, indented
blocks and lines continued inside brackets: one logical line is one statement.
Expressions come from the ast module after three token rewrites: ``^`` is power,
a bracket written after a space and a number holds that number's units, and
``file::Name`` is one name, a definition in an imported file.
Nothing here knows gpkit.  What a name refers to, and every rule that depends on
it, is checked when a model is built.
"""

import ast
import io
import itertools
import re
import tokenize
import unicodedata
from dataclasses import dataclass, field
from tokenize import TokenError

from ..units import qty, ureg

# the names a type may use, each with its dimensions, which pint works out
DIMENSIONS = {"dimensionless": ureg.UnitsContainer()} | {
    name: ureg.get_dimensionality(f"[{name}]")
    for name in (
        "length",
        "mass",
        "time",
        "temperature",
        "current",
        "substance",
        "money",
        "luminosity",
        "area",
        "volume",
        "speed",
        "acceleration",
        "frequency",
        "force",
        "torque",
        "energy",
        "power",
        "pressure",
        "density",
        "viscosity",
        "kinematic_viscosity",
        "entropy",
        "charge",
        "voltage",
        "resistance",
        "capacitance",
        "inductance",
        "magnetic_flux",
        "magnetic_field",
    )
}
NUMBERS = ("integer", "number")  # a number param's types
KEYWORDS = frozenset(
    ["import", "from", "const", "model", "extends", "uses", "param", "override"]
    + ["tight", "loose", "minimize", "maximize", "computed"]
    + ["interface", "implements", "growth", "margin"]
)
# Python's keywords, listed so that the names a file may use don't change with Python
_PYTHON = frozenset(
    ["False", "None", "True", "and", "as", "assert", "async", "await", "break"]
    + ["class", "continue", "def", "del", "elif", "else", "except", "finally", "for"]
    + ["from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or"]
    + ["pass", "raise", "return", "try", "while", "with", "yield"]
)
RESERVED = KEYWORDS | _PYTHON | {"pi"}
# how GPM writes each kind of token but a name, where Python has more ways
_TOKENS = {
    tokenize.NUMBER: r"([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?",
    tokenize.STRING: r'"[^"\n]*"',
    tokenize.OP: r"[-+*/^()\[\]{},:.=<>]|[<>=]=",
}
# what units are written with: pint skips what it doesn't know, reading m$ as m
_UNIT_TEXT = re.compile(r"(?!.*(\*\*|//))[\w%‰°*/^(). +-]+")
_CODE = re.compile(r'([^"#]|"[^"]*")*')  # a line up to its comment
_CONTINUE = "to continue a line, put the expression in parentheses"
_NO_BLOCK = f"an indented block follows only a group's label; {_CONTINUE}"
# stand in for a units bracket, and for ::, while ast reads the line
_UNITS, _IN = "_gpm_units_", "_gpm_in_"
_OPENS, _CLOSES = {"(", "[", "{"}, {")", "]", "}"}
_ALLOWED = (
    ast.Constant,
    ast.Name,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.keyword,
    ast.List,
    ast.Dict,
    ast.Compare,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.LtE,
    ast.GtE,
    ast.Eq,
)
_ALLOWED_IN_TYPE = (
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.operator,
    ast.unaryop,
    ast.Load,
)


class GPMError(Exception):
    "A mistake in GPM text, reported where it was written."

    def __init__(self, message, file="<string>", line=None):
        super().__init__(f"{file}:{line}: {message}" if line else f"{file}: {message}")
        self.message, self.file, self.line = message, file, line


class Quantity(ast.expr):
    'A number, list of numbers or numeric expression with its units, "" for [-].'

    _fields = ("value", "units")


@dataclass(frozen=True)
class Dimensions:
    "A value's type: its dimensions, as written and as pint compares them."

    text: str = field(compare=False)
    dims: ureg.UnitsContainer


# ── Definitions ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, kw_only=True)
class Statement:
    "One line of GPM: where it was written, its description, whether it overrides."

    line: int
    file: str = field(default="<string>", compare=False)
    description: str = ""
    override: bool = False

    def error(self, message):
        "An error in this line, naming its file."
        return GPMError(message, self.file, self.line)


@dataclass(frozen=True)
class Var(Statement):
    """name [units], or name(shape) [units]: a variable the model owns, free.
    growth f after the units declares its growth allowance."""

    name: str
    units: str  # "" when dimensionless: no brackets, or [-]
    shape: ast.expr | None
    growth: float | None = None


@dataclass(frozen=True)
class Use(Statement):
    """uses name: type, given from outside: a value, whose type is its dimensions, or
    a submodel, whose type names a model or interfaces as written: Tank, lib::Tank or
    Holder + lib::Cooled."""

    name: str
    type: Dimensions | str
    shape: ast.expr | None


@dataclass(frozen=True)
class Member(Statement):
    "name: type, or name(shape): type: a variable an interface lists."

    name: str
    type: Dimensions
    shape: ast.expr | None


@dataclass(frozen=True)
class Param(Statement):
    """param name: type = default: fixed before building.  type is integer, number,
    or names a model or interfaces, as a use's does.  An interface's has no default."""

    name: str
    type: str
    default: ast.expr | None


@dataclass(frozen=True)
class Assign(Statement):
    """name [units] = expr, or name(count) = Model(...): what it is depends on expr's
    inputs.  Data's units follow its number instead.

    computed: written computed name [units] = expr, evaluated before each solve.
    """

    name: str
    expr: ast.expr
    count: ast.expr | None = None
    computed: bool = False
    units: str | None = None  # None with no brackets, "" for [-]


@dataclass(frozen=True)
class Set(Statement):
    "path = expr: a value set on something inside a submodel."

    target: ast.expr
    expr: ast.expr


@dataclass(frozen=True)
class Constraint(Statement):
    """name: relation.  An unlabeled member of a group is named by its position.

    check: "tight" or "loose", what it should be at the solution, or None.
    """

    name: str | int
    expr: ast.Compare
    check: str | None = None


@dataclass(frozen=True)
class Group(Statement):
    "name: followed by an indented block of constraints; check marks every member."

    name: str
    members: tuple
    check: str | None = None


@dataclass(frozen=True)
class Objective(Statement):
    "minimize expr, maximize expr, or maximize margin A - B (sense margin)."

    sense: str
    expr: ast.expr


@dataclass(frozen=True)
class Import(Statement):
    """import "path/x.gpm", whose definitions are x::Name; as name renames it. Or from
    library/path import x, whose path starts with the library's name."""

    path: str
    name: str
    library: str | None = None


@dataclass(frozen=True)
class ModelDef(Statement):
    """model Name, optionally extending a model and implementing interfaces, and its
    body, which ends at line end; or interface Name, whose body only declares."""

    name: str
    extends: str | None
    body: tuple
    end: int
    implements: tuple = ()
    interface: bool = False


@dataclass(frozen=True)
class File:
    """Everything one file defines; consts are Assigns owned by no model, and models
    holds the interfaces too."""

    imports: tuple
    consts: tuple
    models: tuple


def parse(text, file="<string>") -> File:
    "The definitions GPM text writes."
    return _Parser(file).file(text)


# ── Tokens ───────────────────────────────────────────────────────────────────


@dataclass
class _Line:
    "One logical line's tokens, and the indented block under it."

    tokens: list
    block: list

    @property
    def line(self):
        return self.tokens[0].start[0]

    @property
    def end(self):
        "The last line it or its block runs to."
        return self.block[-1].end if self.block else self.tokens[-1].end[0]


def normalized(name):
    "The spelling Python's ast gives an identifier in an expression."
    return unicodedata.normalize("NFKC", name)


def _joined(tokens):
    "tokens with each file::Name, written with no spaces, as one name."
    out, i = [], 0
    while i < len(tokens):
        part = tokens[i : i + 4]
        if (
            [t.string for t in part[1:3]] == [":", ":"]
            and [part[0].type, part[-1].type] == [tokenize.NAME, tokenize.NAME]
            and all(a.end == b.start for a, b in itertools.pairwise(part))
        ):
            name = f"{part[0].string}::{part[3].string}"
            out.append(part[0]._replace(string=name, end=part[3].end))
            i += 4
        else:
            out.append(tokens[i])
            i += 1
    return out


def _depth0(tokens):
    "(index, token) for each token outside every bracket."
    depth = 0
    for i, tok in enumerate(tokens):
        if tok.string in _OPENS:
            depth += 1
        elif tok.string in _CLOSES:
            depth -= 1
        elif depth == 0:
            yield i, tok


def _find(tokens, string):
    "Index of the first token outside brackets that reads string, or None."
    return next((i for i, tok in _depth0(tokens) if tok.string == string), None)


def _closing(tokens, start):
    "Index of the bracket closing the one at start."
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i].string in _OPENS:
            depth += 1
        elif tokens[i].string in _CLOSES:
            depth -= 1
            if not depth:
                return i
    return None


def _type_names(tokens):
    "The names in A or A + lib::B, or () if tokens aren't names joined by +."
    names, joins = tokens[::2], tokens[1::2]
    joined = len(names) == len(joins) + 1 and all(t.string == "+" for t in joins)
    named = joined and all(t.type == tokenize.NAME for t in names)
    return tuple(normalized(t.string) for t in names) if named else ()


def _written(tok):
    "Whether tok is one GPM has, outside units."
    if tok.type == tokenize.NAME:
        return tok.string.isidentifier()
    return re.fullmatch(_TOKENS.get(tok.type, "(?!)"), tok.string) is not None


def _opens_units(tokens, i):
    "Whether token i is a bracket holding units: one after an operand and a space."
    if not i or tokens[i].string != "[" or tokens[i - 1].end == tokens[i].start:
        return False
    before = tokens[i - 1]
    return before.type in (tokenize.NUMBER, tokenize.NAME) or before.string in ")]"


def _in_units(tokens):
    "Whether the token after tokens is inside a units bracket."
    opens = []
    for i, tok in enumerate(tokens):
        if tok.string in _OPENS:
            opens.append(i)
        elif tok.string in _CLOSES and opens:
            opens.pop()
    return any(_opens_units(tokens, i) for i in opens)


def _unclear(tokens):
    """Whether units after tokens could be read two ways: the number, list or
    parentheses they belong to comes right after / or ^, with or without a sign."""
    start = len(tokens) - 1
    if tokens[start].string in _CLOSES:
        opens = (i for i in range(start) if tokens[i].string in _OPENS)
        start = next((i for i in opens if _closing(tokens, i) == start), 0)
    while start and tokens[start - 1].string in ("-", "+"):
        start -= 1
    return start > 0 and tokens[start - 1].string in ("/", "^")


def _units(tokens):
    "A units bracket's text as written: a gap between tokens multiplies, as in N m."
    return "".join(
        (" " if i and tokens[i - 1].end != tok.start else "") + tok.string
        for i, tok in enumerate(tokens)
    )


def _spelled(dims):
    "Dimensions as a type writes them: each name they have, else length, mass, ..."
    names = [name for name, d in DIMENSIONS.items() if d == dims]
    powers = (k[1:-1] + ("" if p == 1 else f"^{p:g}") for k, p in dims.items())
    return " or ".join(names) or "*".join(powers)


def not_a_type(name, otherwise):
    "Why name can't be in a type: if it is a unit, the dimension to write instead."
    if not name.isidentifier():  # lib::A, or A + B
        return otherwise
    try:
        return f"{name} is a unit: write its dimension, {_spelled(qty(name).dimensionality)}"
    except AttributeError:  # pint knows no such unit
        return otherwise


def is_numeric(node):
    "Whether node is made of numbers alone."
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp):
        return is_numeric(node.operand)
    if isinstance(node, ast.BinOp):
        return is_numeric(node.left) and is_numeric(node.right)
    if isinstance(node, ast.List):
        return all(map(is_numeric, node.elts))
    return False


class _Parser:
    "Reads one file, so every error can name it."

    def __init__(self, file):
        self.filename = file

    def error(self, message, line):
        return GPMError(message, self.filename, line)

    def lines(self, text):
        "The logical lines of text, each holding the indented block under it."
        top, tokens = [], []
        stack = [top]
        skipped = (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.ENDMARKER)
        for number, line in enumerate(text.split("\n"), 1):
            if "\\" in _CODE.match(line)[0]:
                raise self.error(f"GPM has no backslash; {_CONTINUE}", number)
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.NEWLINE and tokens:
                    stack[-1].append(_Line(_joined(tokens), []))
                    tokens = []
                elif tok.type == tokenize.INDENT:
                    if not stack[-1]:
                        raise self.error("unexpected indent", tok.start[0])
                    stack.append(stack[-1][-1].block)
                elif tok.type == tokenize.DEDENT:
                    stack.pop()
                # Python 3.11 gives the space before a character it can't read
                elif tok.type not in skipped and tok.string != " ":
                    tokens.append(self.token(tok, tokens))
        except tokenize.TokenError as e:
            if "string" in e.args[0]:
                raise self.error("a quote is never closed", e.args[1][0]) from None
            if "statement" not in e.args[0]:
                raise self.error("can't read this line", e.args[1][0]) from None
            # at the statement that opened it
            line = tokens[0].start[0] if tokens else e.args[1][0]
            raise self.error("a bracket is never closed", line) from None
        except IndentationError as e:
            raise self.error("indentation doesn't match any block", e.lineno) from None
        return top

    def token(self, tok, before):
        "tok, which follows before, if it is one GPM has. Units are checked as a whole."
        if _written(tok) or _in_units(before):
            return tok
        if tok.string in ('"', "'"):  # as Python 3.11 gives it; later ones raise
            raise self.error("a quote is never closed", tok.start[0])
        message = f"GPM has no {tok.string!r}"
        if tok.string == "**":
            message += ": a power is written ^"
        elif tok.string[0] == "'":
            message += ": a description is in double quotes"
        raise self.error(message, tok.start[0])

    # ── Blocks ───────────────────────────────────────────────────────────

    def file(self, text):
        out = {"import": [], "const": [], "model": []}
        for ln in self.lines(text):
            head = ln.tokens[0].string
            if head not in (*out, "from", "interface"):
                raise self.error(
                    f"a file holds import, const, model and interface, not {head!r}",
                    ln.line,
                )
            if ln.block and head in ("import", "from", "const"):
                raise self.error(
                    f"an indented block can't follow this line; {_CONTINUE}", ln.line
                )
            kind = {"interface": "model", "from": "import"}.get(head, head)
            out[kind].append(getattr(self, f"{head}_block")(ln))
        return File(*(tuple(v) for v in out.values()))

    def import_block(self, ln):
        """The file's own name must be one GPM can write, even if as renames it: it
        is part of the ref of every const in it."""
        toks = ln.tokens
        renamed = len(toks) == 4 and toks[2].string == "as"
        if not (len(toks) == 2 or renamed) or toks[1].type != tokenize.STRING:
            raise self.error(
                'write import "path.gpm", or import "path.gpm" as name', ln.line
            )
        path = ast.literal_eval(toks[1].string)
        stem, dot, suffix = path.rpartition("/")[2].rpartition(".")
        if (dot, suffix) != (".", "gpm"):
            raise self.error(f'import "{path}" isn\'t a .gpm file', ln.line)
        stem = normalized(stem)
        if not stem.isidentifier() or stem in RESERVED:
            raise self.error(
                f'import "{path}": {stem!r} isn\'t a name; rename the file', ln.line
            )
        name = self.name(toks[3]) if renamed else stem
        return Import(path, name, line=ln.line, file=self.filename)

    def from_block(self, ln):
        "from library/folder import file, whose path is written as refs write it."
        toks = ln.tokens[1:]
        at = _find(toks, "import") or 0
        folders, rest = toks[:at], toks[at + 1 :]
        slashes = all(t.string == "/" for t in folders[1::2])
        renamed = len(rest) == 3 and rest[1].string == "as"
        if len(folders) % 2 == 0 or not slashes or not (len(rest) == 1 or renamed):
            raise self.error(
                "write from library/folder import file, with no quotes or .gpm, or"
                " from library/folder import file as name",
                ln.line,
            )
        parts = [self.name(t) for t in (*folders[::2], rest[0])]
        path, name = "/".join(parts) + ".gpm", self.name(rest[-1])
        return Import(path, name, parts[0], line=ln.line, file=self.filename)

    def const_block(self, ln):
        toks, description = self.description(ln.tokens[1:])
        if _find(toks, "=") != 1:
            raise self.error("write const name = value", ln.line)
        expr = self.expr(toks[2:], ln.line)
        return Assign(
            self.name(toks[0]),
            expr,
            line=ln.line,
            file=self.filename,
            description=description,
        )

    def model_block(self, ln):
        toks, description = self.description(ln.tokens[1:])
        extends, implements = None, ()
        if (at := _find(toks, "implements")) is not None:
            implements, toks = _type_names(toks[at + 1 :]), toks[:at]
            if not implements:
                raise self.error(
                    "implements takes interfaces: Name or file::Name, joined by +",
                    ln.line,
                )
        if len(toks) > 1 and toks[1].string == "extends":
            if len(toks) != 3 or toks[2].type != tokenize.NAME:
                raise self.error("extends takes a model: Name or file::Name", ln.line)
            extends, toks = normalized(toks[2].string), toks[:1]
        if len(toks) != 1:
            raise self.error(
                "write model Name, then extends Parent and implements Interface,"
                " if it does",
                ln.line,
            )
        body = tuple(self.statement(line) for line in ln.block)
        common = {"extends": extends, "implements": implements}
        return self.defined(toks[0], ln, body, description=description, **common)

    def interface_block(self, ln):
        toks, description = self.description(ln.tokens[1:])
        if len(toks) != 1:
            raise self.error("write interface Name", ln.line)
        body = tuple(self.listed(line) for line in ln.block)
        common = {"extends": None, "interface": True}
        return self.defined(toks[0], ln, body, description=description, **common)

    def defined(self, tok, ln, body, **common):
        "The model or interface that line ln, its block read as body, names with tok."
        name = self.name(tok)
        if name in DIMENSIONS:
            raise self.error(
                f"{name} is a dimension: a model needs another name", ln.line
            )
        where = {"line": ln.line, "file": self.filename, "end": ln.end}
        return ModelDef(name, body=body, **where, **common)

    def listed(self, ln):
        "One line of an interface's body: a variable by its type, a use or a param."
        toks, description = self.description(ln.tokens)
        common = {"line": ln.line, "file": self.filename, "description": description}
        head, colon = toks[0].string, _find(toks, ":")
        if ln.block or colon is None or _find(toks, "=") is not None:
            raise self.error(
                "an interface only lists what a model has, by type: name: mass,"
                " uses name: Type or param name: Type, with no value",
                ln.line,
            )
        if head == "uses":
            return self.uses_statement(toks, common)
        if head == "param":
            return self.param_statement(toks, common, valued=False)
        name, units, shape = self.declared(toks[:colon], ln.line)
        if units is not None:
            raise self.error(f"an interface states {name}'s type, not units", ln.line)
        return Member(name, self.type(toks[colon + 1 :], ln.line), shape, **common)

    # ── Statements ───────────────────────────────────────────────────────

    def statement(self, ln, unlabeled=None):
        """One line of a model's body.

        unlabeled, inside a group's block, numbers its unlabeled members.
        """
        toks, description = self.description(ln.tokens)
        mods = set()
        while len(toks) > 1 and toks[0].string in ("override", "tight", "loose"):
            if toks[1].type != tokenize.NAME:
                break
            mods.add(toks.pop(0).string)
        common = {"line": ln.line, "file": self.filename, "description": description}
        common["override"] = "override" in mods
        checks = mods & {"tight", "loose"}
        if len(checks) > 1:
            raise self.error("a constraint is tight or loose, not both", ln.line)
        check = next(iter(checks), None)
        if toks[0].string in ("minimize", "maximize") and (
            mods or unlabeled is not None
        ):
            raise self.error("an objective is a plain line of a model's body", ln.line)
        head = toks[0].string
        labeled = _find(toks, ":") is not None and head not in ("uses", "param")
        if labeled or unlabeled is not None:
            return self.constraint(toks, ln, check, common, unlabeled)
        if ln.block:
            raise self.error(_NO_BLOCK, ln.line)
        if check:
            raise self.error(f"{check} is written before a constraint's label", ln.line)
        if any(tok.string in ("<=", ">=", "==") for _, tok in _depth0(toks)):
            raise self.error("a constraint needs a label: write name: ...", ln.line)
        if head == "computed":
            eq = _find(toks, "=")
            name, units, shape = self.declared(toks[1:eq], ln.line)
            if eq is None or shape is not None:
                raise self.error(
                    "computed is written computed name [units] = value", ln.line
                )
            expr = self.expr(toks[eq + 1 :], ln.line)
            return Assign(name, expr, computed=True, units=units, **common)
        if head in ("uses", "param", "minimize", "maximize"):
            return getattr(self, f"{head}_statement")(toks, common)
        eq = _find(toks, "=")
        if eq is not None:
            return self.assignment(toks[:eq], toks[eq + 1 :], common)
        return self.var_statement(toks, common)

    def constraint(self, toks, ln, check, common, unlabeled):
        "label: relation, an unlabeled member of a group, or a group's label."
        colon = _find(toks, ":")
        if colon is None:
            relation = self.relation(toks, ln.line)
            return Constraint(next(unlabeled), relation, check=check, **common)
        name = self.label(toks[:colon], ln.line, dotted=common["override"])
        if colon < len(toks) - 1:
            if ln.block:
                raise self.error(_NO_BLOCK, ln.line)
            relation = self.relation(toks[colon + 1 :], ln.line)
            return Constraint(name, relation, check=check, **common)
        if unlabeled is not None or not ln.block:
            raise self.error(
                f"{name}: is a group, and needs indented constraints", ln.line
            )
        numbers = itertools.count()
        members = tuple(self.statement(m, unlabeled=numbers) for m in ln.block)
        return Group(name, members, check=check, **common)

    def var_statement(self, toks, common):
        "name [units], with growth f after the units if it has an allowance."
        growth = None
        if len(toks) > 2 and toks[-2].string == "growth":
            if toks[-1].type != tokenize.NUMBER:
                raise self.error(
                    "growth is followed by a number: growth 0.1", common["line"]
                )
            growth, toks = float(toks[-1].string), toks[:-2]
        name, units, shape = self.declared(toks, common["line"])
        return Var(name, units or "", shape, growth, **common)

    def uses_statement(self, toks, common):
        "uses name: type, whose type is a model if it is names and no dimension."
        line, colon = common["line"], _find(toks, ":")
        name, units, shape = self.declared(toks[1:colon], line)
        if units is not None:
            wanted = _spelled(qty(units).dimensionality)
            raise self.error(f"a use states a type, not units: {name}: {wanted}", line)
        if colon is None:
            raise self.error(
                f"a use states its type: uses {name}: Model, or a dimension such as"
                " length",
                line,
            )
        given = toks[colon + 1 :]
        names = _type_names(given)
        if not names or not DIMENSIONS.keys().isdisjoint(names):
            return Use(name, self.type(given, line), shape, **common)
        if shape is not None:
            raise self.error(f"uses {name} is one submodel: it has no shape", line)
        if given[0].string in NUMBERS:
            raise self.error(
                f"{given[0].string} is a param's type: write param {name}:"
                f" {given[0].string} = default, or uses {name}: dimensionless",
                line,
            )
        return Use(name, " + ".join(names), None, **common)

    def type(self, toks, line):
        "A value's type: dimension names and 1, combined with *, /, ^ and parentheses."
        tree = self.expr(toks, line)
        names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
        if unknown := [name for name in names if name not in DIMENSIONS]:
            message = f"{unknown[0]} isn't a dimension, such as length or force"
            raise self.error(not_a_type(unknown[0], message), line)
        text = normalized(_units(toks))
        try:
            if not all(isinstance(n, _ALLOWED_IN_TYPE) for n in ast.walk(tree)):
                raise ValueError
            pint_text = re.sub(r"\b[a-z]\w*", r"[\g<0>]", text)
            dims = ureg.get_dimensionality(pint_text.replace("[dimensionless]", "1"))
        except (ValueError, TypeError, ArithmeticError):  # 2*length, length + mass
            raise self.error(
                "a type is dimension names, and 1, combined with *, / and ^ a number,"
                " such as mass/energy",
                line,
            ) from None
        return Dimensions(text, dims)

    def param_statement(self, toks, common, valued=True):
        """param name: type = default, whose type is never a dimension; not valued, in
        an interface, it has no default."""
        line, eq = common["line"], _find(toks, "=")
        names = _type_names(toks[3:eq]) if _find(toks, ":") == 2 else ()
        written = names and (eq is not None or not valued)
        if not written or not DIMENSIONS.keys().isdisjoint(names):
            raise self.error(
                "write param name: type = default, where type is integer, number"
                " or a model",
                line,
            )
        default = None if eq is None else self.expr(toks[eq + 1 :], line)
        return Param(self.name(toks[1]), " + ".join(names), default, **common)

    def minimize_statement(self, toks, common):
        "A name after margin makes a margin: two names in a row aren't an expression."
        line, sense, toks = common["line"], toks[0].string, toks[1:]
        margin = len(toks) > 1 and toks[0].string == "margin"
        if sense == "maximize" and margin and toks[1].type == tokenize.NAME:
            sense, toks = "margin", toks[1:]
        return Objective(sense, self.expr(toks, line), line=line, file=self.filename)

    maximize_statement = minimize_statement

    def assignment(self, lhs, rhs, common):
        """name [units] = expr, name(count) = Model(...), or path = expr, such as
        x[0] = 1."""
        line, expr = common["line"], self.expr(rhs, common["line"])
        index = len(lhs) > 1 and lhs[1].string == "[" and lhs[1].start == lhs[0].end
        if not index and _find(lhs, ".") is None:
            name, units, count = self.declared(lhs, line)
            return Assign(name, expr, count, units=units, **common)
        if common["override"]:
            raise self.error("override changes a declaration, not a value", line)
        return Set(self.target(lhs, line), expr, **common)

    def units(self, toks, line):
        """A units bracket's text as written, "" for [-], once it reads as units: a
        file is well-formed whether or not its model is used."""
        text = _units(toks)
        if text == "-":
            return ""
        if text:
            message = f"[{text}] isn't units"
            if "**" in text:
                message += ": a power is written ^"
            if not _UNIT_TEXT.fullmatch(text):
                raise self.error(message, line)
            try:
                qty(text)
            # what pint raises for text it can't read: m^^3, m^, 3 m, flurbs, m^x, m/0
            except (
                ArithmeticError,
                AssertionError,
                AttributeError,
                TokenError,
                TypeError,
                ValueError,
            ):
                raise self.error(message, line) from None
        return text

    def declared(self, toks, line):
        """(name, units, shape) from name, name [units] or name(shape) [units]: with
        no space before it, a bracket is an index.  units is None with no brackets."""
        i, shape, units = 1, None, None
        if i < len(toks) and toks[i].string == "(":
            end = _closing(toks, i)
            shape, i = self.expr(toks[i + 1 : end], line), end + 1
        if i < len(toks) and toks[i].string == "[":
            end = _closing(toks, i)
            if toks[i].start == toks[i - 1].end:
                raise self.error(
                    f"write a space before units: {toks[0].string} [m], since"
                    f" {toks[0].string}[0] is an index",
                    line,
                )
            units, i = self.units(toks[i + 1 : end], line), end + 1
        if not toks or i != len(toks):
            raise self.error(
                "can't read this line: a declaration is name [units], an assignment"
                " is name = value, and a constraint is label: relation",
                line,
            )
        return self.name(toks[0]), units, shape

    # ── Names ────────────────────────────────────────────────────────────

    def name(self, tok):
        "A name being declared."
        if tok.type != tokenize.NAME:
            raise self.error(f"expected a name, not {tok.string!r}", tok.start[0])
        if "::" in tok.string:
            raise self.error(
                f"{tok.string} is another file's: a name declared here is one word",
                tok.start[0],
            )
        name = normalized(tok.string)
        if name in RESERVED:
            raise self.error(
                f"{tok.string!r} is a reserved word; choose another name", tok.start[0]
            )
        return name

    def label(self, toks, line, dotted):
        "A constraint's or group's label; override may name a member, group.name."
        if len(toks) % 2 == 0 or any(t.string != "." for t in toks[1::2]):
            raise self.error("expected a name, or a dotted path to one", line)
        label = ".".join(self.name(t) for t in toks[::2])
        if "." in label and not dotted:
            raise self.error(f"a label is one name, not {label!r}", line)
        return label

    def target(self, toks, line):
        "A path to something a value is set on: tank.SF, points[2].pump.P."
        node = inner = self.expr(toks, line)
        while isinstance(inner, (ast.Attribute, ast.Subscript)):
            inner = inner.value
        if not isinstance(inner, ast.Name) or "::" in inner.id:
            raise self.error("expected a path, such as tank.SF", line)
        return node

    def description(self, toks):
        "toks without a trailing description, and the description."
        if len(toks) > 1 and toks[-1].type == tokenize.STRING:
            return toks[:-1], ast.literal_eval(toks[-1].string)
        return list(toks), ""

    # ── Expressions ──────────────────────────────────────────────────────

    def relation(self, toks, line):
        "A constraint: one comparison, <=, >= or ==."
        node = self.expr(toks, line, relation=True)
        if not isinstance(node, ast.Compare):
            raise self.error("a constraint compares two sides with <=, >= or ==", line)
        return node

    def expr(self, toks, line, relation=False):
        "An expression's ast, its units brackets read as Quantity nodes."
        if not toks:
            raise self.error("expected an expression", line)
        pieces, units, unclear, i = [], {}, None, 0
        while i < len(toks):
            tok = toks[i]
            if tok.string in _PYTHON:
                raise self.error(f"{tok.string!r} is a reserved word", line)
            if _opens_units(toks, i):
                end = _closing(toks, i)
                key = f"{_UNITS}{len(units)}"
                units[key] = self.units(toks[i + 1 : end], line)
                if unclear is None and _unclear(toks[:i]):
                    unclear = units[key] or "-"
                pieces.append(f"[{key}]")
                i = end + 1
                continue
            pieces.append("**" if tok.string == "^" else tok.string.replace("::", _IN))
            i += 1
        try:
            node = ast.parse(" ".join(pieces), mode="eval").body
        except SyntaxError:
            raise self.error("can't read this expression", line) from None
        node = _Units(units, self, line).visit(node)
        if unclear:
            raise self.error(
                "units after / or ^ need parentheses, for example"
                f" (3/2) [{unclear}] or 3/(2 [{unclear}])",
                line,
            )
        self.check(node, line, relation)
        return node

    def check(self, root, line, relation):
        "Raise if root uses syntax GPM doesn't have."
        for node in ast.walk(root):
            if isinstance(node, (ast.Lt, ast.Gt)):
                message = "use <= or >=: a GP has no strict inequalities"
            elif not isinstance(node, (*_ALLOWED, Quantity)):
                message = "this expression uses syntax GPM doesn't have"
            elif isinstance(node, ast.Constant) and not is_numeric(node):
                message = "a string can only end a line, as its description"
            elif isinstance(node, ast.Compare) and (node is not root or not relation):
                message = "a comparison is written only as a constraint"
            elif isinstance(node, ast.Compare) and len(node.ops) > 1:
                message = "a constraint has one comparison, not a chain"
            else:
                continue
            raise self.error(message, line)


class _Units(ast.NodeTransformer):
    """Turns each units bracket ast read as a subscript into a Quantity, and gives
    each file::Name its :: back."""

    def __init__(self, units, parser, line):
        self.units, self.parser, self.line = units, parser, line

    def visit_Name(self, node):
        return ast.Name(node.id.replace(_IN, "::"), node.ctx)

    def visit_Subscript(self, node):
        self.generic_visit(node)
        key = getattr(node.slice, "id", None)
        if key not in self.units:
            return node
        if not is_numeric(node.value):
            units = self.units[key] or "-"
            raise self.parser.error(
                f"units [{units}] follow a number, such as 0.5 [{units}];"
                " to index, write x[i] with no space",
                self.line,
            )
        return Quantity(value=node.value, units=self.units[key])
