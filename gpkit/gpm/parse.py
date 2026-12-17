"""GPM text to definitions.

Structure comes from Python's tokenizer, which already reads comments, indented
blocks and lines continued inside brackets: one logical line is one statement.
Expressions come from the ast module after two token rewrites: ``^`` is power,
and a bracket written after a space and a number holds that number's units.
Nothing here knows gpkit.  What a name refers to, and every rule that depends on
it, is checked when a model is built.
"""

import ast
import io
import itertools
import keyword
import tokenize
from dataclasses import dataclass
from tokenize import TokenError

from ..units import qty

KEYWORDS = frozenset(
    ["import", "const", "model", "problem", "extends", "uses", "param", "override"]
    + ["tight", "loose", "minimize", "maximize", "computed"]
)
_UNITS = "_gpm_units_"  # stands in for a units bracket while ast reads the line
_OPENS, _CLOSES = {"(", "[", "{"}, {")", "]", "}"}
_ALLOWED = (
    ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple,
    ast.BinOp, ast.UnaryOp, ast.Call, ast.keyword, ast.List, ast.Dict, ast.Compare,
    ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
    ast.LtE, ast.GtE, ast.Eq,
)  # fmt: skip


class GPMError(Exception):
    "A mistake in GPM text, reported where it was written."

    def __init__(self, message, file="<string>", line=None):
        super().__init__(f"{file}:{line}: {message}" if line else f"{file}: {message}")
        self.message, self.file, self.line = message, file, line


class Quantity(ast.expr):
    "A number, list of numbers or numeric expression with its units: 0.5 [kg]."

    _fields = ("value", "units")


# ── Definitions ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, kw_only=True)
class Statement:
    "One line of GPM: where it was written, its description, whether it overrides."

    line: int
    description: str = ""
    override: bool = False


@dataclass(frozen=True)
class Var(Statement):
    """name [units], or name(shape) [units]: a variable the model owns, free.
    growth f after the units declares its growth allowance."""

    name: str
    units: str  # "" when written without brackets
    shape: ast.expr | None
    growth: float | None = None


@dataclass(frozen=True)
class Use(Statement):
    "uses name [units]: a variable owned elsewhere; with no units, a given submodel."

    name: str
    units: str | None
    shape: ast.expr | None


@dataclass(frozen=True)
class Param(Statement):
    "param name = default: fixed before building."

    name: str
    default: ast.expr


@dataclass(frozen=True)
class Assign(Statement):
    """name = expr, or name(count) = Model(...): what it is depends on expr's inputs.

    computed: written computed name = expr, a value evaluated before each solve.
    """

    name: str
    expr: ast.expr
    count: ast.expr | None = None
    computed: bool = False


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
    'import "path.gpm", optionally as name.'

    path: str
    alias: str | None


@dataclass(frozen=True)
class ModelDef(Statement):
    "model Name, optionally extending another, and its body, which ends at line end."

    name: str
    extends: str | None
    body: tuple
    end: int


@dataclass(frozen=True)
class ProblemDef(Statement):
    "problem, optionally naming a root model, and its body, which ends at line end."

    model: str | None
    body: tuple
    end: int

    @property
    def names(self):
        "What the problem is called: its root's name, whole or its last part."
        if self.model is None:
            return set()
        return {self.model, self.model.rpartition(".")[2]}


@dataclass(frozen=True)
class File:
    "Everything one file defines; consts are Assigns owned by no model."

    imports: tuple
    consts: tuple
    models: tuple
    problems: tuple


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


def _units(tokens):
    "A units bracket's text as written: a gap between tokens multiplies, as in N m."
    return "".join(
        (" " if i and tokens[i - 1].end != tok.start else "") + tok.string
        for i, tok in enumerate(tokens)
    )


def _numeric(node):
    "Whether node is made of numbers alone."
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.UnaryOp):
        return _numeric(node.operand)
    if isinstance(node, ast.BinOp):
        return _numeric(node.left) and _numeric(node.right)
    if isinstance(node, ast.List):
        return all(map(_numeric, node.elts))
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
        try:
            for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                if tok.type == tokenize.NEWLINE and tokens:
                    stack[-1].append(_Line(tokens, []))
                    tokens = []
                elif tok.type == tokenize.INDENT:
                    if not stack[-1]:
                        raise self.error("unexpected indent", tok.start[0])
                    stack.append(stack[-1][-1].block)
                elif tok.type == tokenize.DEDENT:
                    stack.pop()
                elif tok.type == tokenize.ERRORTOKEN:
                    raise self.error(f"can't read {tok.string!r}", tok.start[0])
                elif tok.type not in skipped:
                    tokens.append(tok)
        except tokenize.TokenError as e:  # at the statement that opened it
            line = tokens[0].start[0] if tokens else e.args[1][0]
            raise self.error("a bracket is never closed", line) from None
        except IndentationError as e:
            raise self.error("indentation doesn't match any block", e.lineno) from None
        return top

    # ── Blocks ───────────────────────────────────────────────────────────

    def file(self, text):
        out = {"import": [], "const": [], "model": [], "problem": []}
        for ln in self.lines(text):
            head = ln.tokens[0].string
            if head not in out:
                raise self.error(
                    f"a file holds import, const, model and problem, not {head!r}",
                    ln.line,
                )
            if ln.block and head in ("import", "const"):
                raise self.error("an indented block can't follow this line", ln.line)
            out[head].append(getattr(self, f"{head}_block")(ln))
        return File(*(tuple(v) for v in out.values()))

    def import_block(self, ln):
        toks = ln.tokens
        if len(toks) in (2, 4) and toks[1].type == tokenize.STRING:
            path = ast.literal_eval(toks[1].string)
            if len(toks) == 2:
                return Import(path, None, line=ln.line)
            if toks[2].string == "as":
                return Import(path, self.name(toks[3]), line=ln.line)
        raise self.error(
            'write import "path.gpm", or import "path.gpm" as name', ln.line
        )

    def const_block(self, ln):
        toks, description = self.description(ln.tokens[1:])
        if _find(toks, "=") != 1:
            raise self.error("write const name = value", ln.line)
        expr = self.expr(toks[2:], ln.line)
        return Assign(self.name(toks[0]), expr, line=ln.line, description=description)

    def model_block(self, ln):
        toks, description = self.description(ln.tokens[1:])
        extends = None
        if len(toks) > 1 and toks[1].string == "extends":
            extends, toks = self.path(toks[2:], ln.line), toks[:1]
        if len(toks) != 1:
            raise self.error("write model Name, or model Name extends Parent", ln.line)
        body = tuple(self.statement(line) for line in ln.block)
        return ModelDef(
            self.name(toks[0]),
            extends,
            body,
            ln.end,
            line=ln.line,
            description=description,
        )

    def problem_block(self, ln):
        model = self.path(ln.tokens[1:], ln.line) if ln.tokens[1:] else None
        body = tuple(self.statement(line, problem=True) for line in ln.block)
        return ProblemDef(model, body, ln.end, line=ln.line)

    # ── Statements ───────────────────────────────────────────────────────

    def statement(self, ln, problem=False, unlabeled=None):
        """One line of a model or problem body.

        unlabeled, inside a group's block, numbers its unlabeled members.
        """
        toks, description = self.description(ln.tokens)
        mods = set()
        while len(toks) > 1 and toks[0].string in ("override", "tight", "loose"):
            if toks[1].type != tokenize.NAME:
                break
            mods.add(toks.pop(0).string)
        common = {"line": ln.line, "description": description}
        common["override"] = "override" in mods
        checks = mods & {"tight", "loose"}
        if len(checks) > 1:
            raise self.error("a constraint is tight or loose, not both", ln.line)
        check = next(iter(checks), None)
        if _find(toks, ":") is not None or unlabeled is not None:
            return self.constraint(toks, ln, check, common, unlabeled)
        if ln.block:
            raise self.error("an indented block follows only a group's label", ln.line)
        if check:
            raise self.error(f"{check} is written before a constraint's label", ln.line)
        if any(tok.string in ("<=", ">=", "==") for _, tok in _depth0(toks)):
            raise self.error("a constraint needs a label: write name: ...", ln.line)
        head = toks[0].string
        if head == "computed":
            eq = _find(toks, "=")
            if eq != 2:
                raise self.error("computed is written computed name = value", ln.line)
            expr = self.expr(toks[3:], ln.line)
            return Assign(self.name(toks[1]), expr, computed=True, **common)
        if head in ("uses", "param") or (problem and head in ("minimize", "maximize")):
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
                raise self.error(
                    "an indented block follows only a group's label", ln.line
                )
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
        return Var(*self.declared(toks, common["line"], var=True), growth, **common)

    def uses_statement(self, toks, common):
        return Use(*self.declared(toks[1:], common["line"]), **common)

    def param_statement(self, toks, common):
        if _find(toks, "=") != 2:
            raise self.error("write param name = default", common["line"])
        default = self.expr(toks[3:], common["line"])
        return Param(self.name(toks[1]), default, **common)

    def minimize_statement(self, toks, common):
        "A name after margin makes a margin: two names in a row aren't an expression."
        line, sense, toks = common["line"], toks[0].string, toks[1:]
        margin = len(toks) > 1 and toks[0].string == "margin"
        if sense == "maximize" and margin and toks[1].type == tokenize.NAME:
            sense, toks = "margin", toks[1:]
        return Objective(sense, self.expr(toks, line), line=line)

    maximize_statement = minimize_statement

    def assignment(self, lhs, rhs, common):
        "name = expr, name(count) = Model(...), or path = expr, such as x[0] = 1."
        line, expr = common["line"], self.expr(rhs, common["line"])
        if len(lhs) == 1:
            return Assign(self.name(lhs[0]), expr, **common)
        if lhs[1].string == "(" and _closing(lhs, 1) == len(lhs) - 1:
            count = self.expr(lhs[2:-1], line)
            return Assign(self.name(lhs[0]), expr, count, **common)
        if common["override"]:
            raise self.error("override changes a declaration, not a value", line)
        return Set(self.target(lhs, line), expr, **common)

    def units(self, toks, line):
        """A units bracket's text as written, once it reads as units: a file is
        well-formed whether or not its model is used."""
        text = _units(toks)
        if text not in ("", "-"):
            try:
                qty(text)
            # what pint raises for text it can't read: m^^3, m**, 3 m, flurbs, m^x
            except (ValueError, AssertionError, AttributeError, TypeError, TokenError):
                raise self.error(f"[{text}] isn't units", line) from None
        return text

    def declared(self, toks, line, var=False):
        "(name, units, shape) from name, name [units] or name(shape) [units]."
        i, shape, units = 1, None, None
        if i < len(toks) and toks[i].string == "(":
            end = _closing(toks, i)
            shape, i = self.expr(toks[i + 1 : end], line), end + 1
        if i < len(toks) and toks[i].string == "[":
            end = _closing(toks, i)
            units, i = self.units(toks[i + 1 : end], line), end + 1
        if not toks or i != len(toks):
            raise self.error(
                "can't read this line: a declaration is name [units], an assignment"
                " is name = value, and a constraint is label: relation",
                line,
            )
        return self.name(toks[0]), ("" if var and units is None else units), shape

    # ── Names ────────────────────────────────────────────────────────────

    def name(self, tok):
        "A name being declared."
        if tok.type != tokenize.NAME:
            raise self.error(f"expected a name, not {tok.string!r}", tok.start[0])
        if tok.string in KEYWORDS or keyword.iskeyword(tok.string):
            raise self.error(
                f"{tok.string!r} is a reserved word; choose another name", tok.start[0]
            )
        return tok.string

    def path(self, toks, line):
        "A dotted name, such as mat.Aluminum."
        if len(toks) % 2 == 0 or any(t.string != "." for t in toks[1::2]):
            raise self.error("expected a name, or a dotted path to one", line)
        return ".".join(self.name(t) for t in toks[::2])

    def label(self, toks, line, dotted):
        "A constraint's or group's label; override may name a member, group.name."
        label = self.path(toks, line)
        if "." in label and not dotted:
            raise self.error(f"a label is one name, not {label!r}", line)
        return label

    def target(self, toks, line):
        "A path to something a value is set on: tank.SF, points[2].pump.P."
        node = inner = self.expr(toks, line)
        while isinstance(inner, (ast.Attribute, ast.Subscript)):
            inner = inner.value
        if not isinstance(inner, ast.Name):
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
        pieces, units, i = [], {}, 0
        while i < len(toks):
            tok, prev = toks[i], toks[i - 1] if i else None
            if tok.type == tokenize.NAME and keyword.iskeyword(tok.string):
                raise self.error(f"{tok.string!r} is a reserved word", line)
            spaced = prev is not None and prev.end != tok.start
            if tok.string == "[" and spaced and self.operand(prev):
                end = _closing(toks, i)
                key = f"{_UNITS}{len(units)}"
                units[key] = self.units(toks[i + 1 : end], line)
                pieces.append(f"[{key}]")
                i = end + 1
                continue
            pieces.append("**" if tok.string == "^" else tok.string)
            i += 1
        try:
            node = ast.parse(" ".join(pieces), mode="eval").body
        except SyntaxError:
            raise self.error("can't read this expression", line) from None
        node = _Units(units, self, line).visit(node)
        self.check(node, line, relation)
        return node

    @staticmethod
    def operand(tok):
        "Whether tok can end an operand, so a bracket after it isn't a list."
        return tok.type in (tokenize.NUMBER, tokenize.NAME) or tok.string in ")]"

    def check(self, root, line, relation):
        "Raise if root uses syntax GPM doesn't have."
        for node in ast.walk(root):
            if isinstance(node, (ast.Lt, ast.Gt)):
                message = "use <= or >=: a GP has no strict inequalities"
            elif not isinstance(node, (*_ALLOWED, Quantity)):
                message = "this expression uses syntax GPM doesn't have"
            elif isinstance(node, ast.Constant) and type(node.value) not in (
                int,
                float,
            ):
                message = "a string can only end a line, as its description"
            elif isinstance(node, ast.Compare) and (node is not root or not relation):
                message = "a comparison is written only as a constraint"
            elif isinstance(node, ast.Compare) and len(node.ops) > 1:
                message = "a constraint has one comparison, not a chain"
            else:
                continue
            raise self.error(message, line)


class _Units(ast.NodeTransformer):
    "Turns each units bracket ast read as a subscript into a Quantity."

    def __init__(self, units, parser, line):
        self.units, self.parser, self.line = units, parser, line

    def visit_Subscript(self, node):
        self.generic_visit(node)
        key = getattr(node.slice, "id", None)
        if key not in self.units:
            return node
        if not _numeric(node.value):
            units = self.units[key]
            raise self.parser.error(
                f"units [{units}] follow a number, such as 0.5 [{units}];"
                " to index, write x[i] with no space",
                self.line,
            )
        return Quantity(value=node.value, units=self.units[key])
