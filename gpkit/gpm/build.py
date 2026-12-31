"""GPM definitions to a gpkit Model.

Building runs in two phases.  First each placed submodel gets a scope: its path
and a namespace that resolves each name the first time something reads it, so
declarations are order-independent.  Values set from above are applied next, and
constraints read last, so a constraint knows what is zero.  Then each scope becomes
a Model node, leaves first, named by its path; the scopes are discarded.
"""

import ast
import json
import math
import operator
import os
from dataclasses import replace
from functools import cache, cached_property, reduce
from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import pi
from ..ast_nodes import (
    FUNCTIONS,
    ASTNode,
    ConstNode,
    ExprNode,
    Formula,
    evaluate,
    to_ast,
    variables_of,
)
from ..constraints.loose import Loose
from ..constraints.set import constraint_varkeys
from ..constraints.tight import Tight
from ..margin_objective import MarginObjective
from ..model import Model
from ..nomials import (
    ArrayVariable,
    Monomial,
    NomialArray,
    Signomial,
    Variable,
    exp_guess,
    guess,
)
from ..nomials.map import DIMLESS_QUANTITY
from ..units import qty, to_magnitude, units, ureg
from ..util.small_classes import Numbers
from ..varkey import growth_fraction_name
from ..varmap import array_values, is_veckey
from .parse import (
    NUMBERS,
    Assign,
    Constraint,
    Dimensions,
    GPMError,
    Group,
    Member,
    ModelDef,
    Objective,
    Param,
    Quantity,
    Set,
    Statement,
    Use,
    Var,
    is_numeric,
    normalized,
    not_a_type,
    parse,
)

_RELATIONS = {ast.LtE: operator.le, ast.GtE: operator.ge, ast.Eq: operator.eq}
_OP_NAMES = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
}
# what a GP expression may apply; a computed value's may also subtract, and FUNCTIONS
_OPS = {
    "add": operator.add,
    "mul": operator.mul,
    "div": operator.truediv,
    "pow": operator.pow,
    "neg": operator.neg,
    "index": operator.getitem,
    "sum": operator.methodcaller("sum"),
}
_BUILTINS = {"pi": pi}
_PATHS = (ast.Name, ast.Attribute, ast.Subscript)
# what an expression that can't be evaluated raises, to be told with its line
_MATH_ERRORS = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)
# built-in; any other call places
_CALLS = {"linspace", "sum", "guess", "exp_guess", *FUNCTIONS}


def load(path, model=None, *, root=None, settings=None) -> Model:
    """A model in a GPM file, ready to solve, as the root of everything it places.

    model names it; with no name, it is the file's one model that states an
    objective. Only the root's objective counts. root, if given, is a folder every
    file read must be inside, except an installed library's. settings maps paths to
    values, each read as a line of the root would be and set after all of them:
    {"Tank": "CylindricalTank", "tank.SF": "2", "L": "3 [m]"}. "minimize" or
    "maximize" replaces the objective, as {"minimize": "tank.m"}.

    model and settings name another file's definition as the IR does, whether or not
    this file imports it: {"Tank": "parts/tanks::Sphere"}, by the file's path from
    this one's folder, or, in a library, from the library's name on.
    """
    root = None if root is None else Path(root).resolve()
    return _load(Path(path), None, root, model, settings)


def loads(text, model=None, *, root=None, settings=None) -> Model:
    """A model in GPM text, as load reads one from a file.

    What it imports by path is found from the folder root and may not leave it;
    without a root, text imports only from installed libraries.
    """
    root = _NOWHERE if root is None else Path(root).resolve()
    path = Path(_TEXT) if root is _NOWHERE else root / _TEXT
    return _load(path, text, root, model, settings)


def files(model) -> dict:
    """Where each GPM file a loaded model was built from was read, by the file's name
    in the IR, the loaded file first. Text has no file, and a Python model has none."""
    return dict(model._gpm_files or {})


_NOWHERE = object()  # the root of text given none: it imports nothing by path


def _load(path, text, root, model, settings):
    "The model to solve: in text, or else in the file at path."
    loaded = {}  # every file read, by its name, this one first
    module = _Module(path, loaded, root, text)
    definitions = [m.names[d.name] for m in loaded.values() for d in m.file.models]
    for d in definitions:  # every model read is well-formed, used or not
        d.check()
    _check_placements(definitions)
    by_key = {m.key: m for m in loaded.values()}
    read = {m.name: m.path.resolve() for m in by_key.values()}
    if text is not None:
        del read[module.name]
    built = _problem(module, _root(module, model, by_key), by_key, settings or {})
    built._gpm_files = read
    return built


class _Unbound(GPMError):
    "A use was read with nothing bound to it."


class _Part(NamedTuple):
    "What reads as a submodel of a model, where a _Def reads as the model itself."

    definition: "_Def"


class _Value(NamedTuple):
    "What reads as a value: the one definition declares as name."

    definition: "_Def"
    name: str

    def dimensions(self):
        "Its dimensions, or None if only building tells."
        d, s = self.definition, self.definition.names[self.name]
        if s.name != self.name:  # growth's fraction
            return _in_units("")
        try:
            given = _type(s, d.names, d.module.sources)
        except _MATH_ERRORS:  # data whose numbers need its params' values
            return None
        return given if isinstance(given, Dimensions) else None


class _Def:
    """A model definition, with the file whose names its body reads.

    A model that extends another has its parent's lines merged with its own by
    name. Each line reads the names of the file it was written in, as a Python
    function reads its own module's globals.
    """

    def __init__(self, model, module):
        self.model, self.module = model, module
        self.merged = None  # its lines, once merged with its parent's
        self.reads_as = {}  # what each name read so far reads as

    def __str__(self):
        return f"model {self.model.name}"

    def parent(self):
        "The definition this one extends."
        try:
            parent = self.module.definition(self.model.extends)
        except (ValueError, TypeError) as e:
            raise self.model.error(str(e)) from None
        if parent.model.interface:
            name = self.model.extends
            raise self.model.error(f"{name} is an interface: write implements {name}")
        return parent

    @cached_property
    def interfaces(self):
        "The interfaces its first line names; for a type A + B, the ones it joins."
        try:
            return [self.module.interface(name) for name in self.model.implements]
        except (ValueError, TypeError) as e:
            raise self.model.error(str(e)) from None

    @cached_property
    def types(self):
        """Every type a part of this one has: itself, each model it extends, and each
        interface any of those implements."""
        chain = [self, *self.ancestors()]
        return list(dict.fromkeys([*chain, *(i for d in chain for i in d.interfaces)]))

    def ancestors(self):
        "Each model this one extends, nearest first."
        chain = [self]
        while chain[-1].model.extends:
            d = chain[-1].parent()
            chain.append(d)
            if d in chain[:-1]:
                names = " -> ".join(d.model.name for d in chain)
                raise d.model.error(f"{d.model.name} extends itself: {names}")
        return chain[1:]

    def body(self):
        "This model's lines, its parent's merged in."
        if self.merged is None:
            ancestors = self.ancestors()
            if self.model.interface and self.interfaces:  # A + B
                self.merged = _agreed(self.interfaces)
            else:
                self.merged = _merge(self, ancestors[0].body() if ancestors else ())
            _check_names(self, self.merged)
        return self.merged

    @cached_property
    def alone(self):
        """This model with nothing placing it, for reading params' defaults: each
        submodel it uses is the use's type, alone too."""
        return _Scope(self, (), {}, ({}, {}, {}))

    @cached_property
    def defaults(self):
        """The default of each param this model writes, by name. One that needs a value
        it uses has none until the model is placed."""
        out = {}
        for s in self.model.body:
            if isinstance(s, Param) and s.default is not None:
                try:
                    out[s.name] = self.alone[s.name]
                except _Unbound:
                    continue
        return out

    def check(self):
        """This model holds on its own, before anything is built: each param it writes
        is named for its role and has a default of its type, each line, its parent's
        among them, reads names its parts' types declare, and it has what each
        interface it implements lists.

        It follows types, not what is placed, so it costs the same however many
        submodels a line places."""
        for s in self.model.body:
            if isinstance(s, Param) and isinstance(self.module.names.get(s.name), _Def):
                raise s.error(
                    f"{s.name} is defined in this file: name the param for its role"
                )
        lines = self.body()
        self.check_parts()  # before the inherited lines that read them
        for s in lines:
            for line in (s, *getattr(s, "members", ())):
                self.check_line(line)
        if self.model.interface:
            self.check_sizes()
        else:
            self.check_implements()
        _ = self.alone, self.defaults  # alone, no path is set twice

    def check_sizes(self):
        """Each size this interface lists reads only names it lists, which a model that
        implements it has: a const could be another thing in the model."""
        for s in self.names.values():
            if others := _reads(s) - self.names.keys():
                message = "an interface's sizes are made of numbers and names it lists,"
                raise s.error(f"{message} not {min(others)}")

    def check_implements(self):
        """This model has each name its interfaces list, of the kind, type and shape
        listed. The build checks that each variable is a monomial."""
        interfaces = [d for d in self.types if d.model.interface]
        try:
            _agreed(interfaces)
        except ValueError as e:
            raise self.model.error(str(e)) from None
        for interface in interfaces:
            claim = f"{self.model.name} implements {interface.model.name}"
            for name, listed in interface.names.items():
                if (have := self.names.get(name)) is None:
                    raise self.model.error(f"{claim}, and has no {name}")
                if have.name != name:  # growth's fraction, a number of its own
                    have = replace(have, name=name, units="", shape=None)
                try:
                    why = _mismatch(listed, have, self.names, self.module.sources)
                except _MATH_ERRORS as e:
                    why = str(e)
                if why:
                    raise self.error(f"{claim}, so {name} {why}", have)

    def check_parts(self):
        """Each submodel this model overrides stays one, or an array of as many, of the
        type it replaces or a narrower one; and no value becomes a submodel."""
        for s in self.model.body:
            if not (isinstance(s, Assign) and s.override):
                continue
            old, new = self.parent().declares(s.name), self.declares(s.name)
            if not isinstance(old, _Part):
                if isinstance(new, _Part):
                    raise s.error(f"override {s.name} must be a variable")
                continue
            if not (isinstance(new, _Part) and _fits(new.definition, old.definition)):
                kind = old.definition.model.name
                raise s.error(
                    f"override {s.name} must have type {kind}, or a narrower one"
                )
            if _text(self.parent().names[s.name].count) != _text(s.count):
                raise s.error(f"override {s.name} must have the same shape")

    def error(self, message, s):
        "An error in line s, naming this model too if it inherits the line."
        own = s.file == self.module.name and self.model.line <= s.line <= self.model.end
        return s.error(message if own else f"{message} (in {self.model.name})")

    def check_line(self, s):
        "Every name and path line s reads is declared, and what it places fits."
        if isinstance(s, Param | Use):
            _stated_type(s, self.module.sources)
        placing = isinstance(s, Assign) and _places(s)
        for field, tree in vars(s).items():
            if isinstance(tree, ast.AST) and not (placing and field == "expr"):
                self.read(tree, s)
        if placing:
            self.check_placing(s)
        if isinstance(s, Set):
            why = _not_placed(s.target, self, lambda part: self.read(part, s))
            if why:
                raise self.error(why, s)

    def check_placing(self, s):
        "The submodel s places is given each use it has, of its type, by name."
        call, target = s.expr, self.read(s.expr.func, s)
        given = {kw.arg: self.read(kw.value, s) for kw in call.keywords}
        if not isinstance(target, _Def):
            return  # not a model: the build says what it is
        named = isinstance(call.func, ast.Name) and call.func.id not in self.names
        if named and target.model.interface:  # a param's choice is a model
            name = target.model.name
            message = f"{name} is an interface: place a model that implements it"
            raise self.error(message, s)
        if call.args:
            raise self.error("arguments to a submodel are named: Model(x = ...)", s)
        for kw in call.keywords:
            if why := target.unsettable(kw.arg):
                raise self.error(why, s)
            use = target.names[kw.arg]
            if isinstance(use, Use):
                wanted = _stated_type(use, target.module.sources)
                why = _misfit(use, wanted, given[kw.arg], ast.unparse(kw.value))
                if why:
                    raise self.error(why, s)
        for use in target.names.values():
            if isinstance(use, Use) and use.name not in given:
                model = target.model.name
                raise self.error(f"uses {use.name} is never bound: {model} needs it", s)

    def unsettable(self, name):
        "Why an argument can't give name a value here, or None if one can."
        declared, model = self.names.get(name), self.model.name
        if not isinstance(declared, Var | Use | Member | Param | Assign):
            return f"{model} has no {name} to set"
        if isinstance(declared, Assign) and _places(declared):
            return f"{name} is placed in {model}: it takes no value"
        return None

    def evaluator(self, name):
        "What reads an argument to name: a variable's value is read as data is."
        return _Eval if isinstance(self.names[name], Use | Param) else _Number

    def declares(self, name):
        """What name, declared here, reads as: a _Part, a _Def for a param that chooses
        a model, a _Value, or None for a constraint."""
        if name not in self.reads_as:
            self.reads_as[name] = None  # what a name that depends on itself reads as
            self.reads_as[name] = self.declared(name)
        return self.reads_as[name]

    def declared(self, name):
        "What declares keeps, worked out."
        s = self.names[name]
        if isinstance(s, Constraint | Group):
            return None
        if isinstance(s, Param | Use):
            stated = _stated_type(s, self.module.sources)
            if isinstance(stated, _Def):
                return stated if isinstance(s, Param) else _Part(stated)
        if isinstance(s, Assign) and _places(s):
            model = self.read(s.expr.func, s)
            return _Part(model) if isinstance(model, _Def) else None
        if isinstance(getattr(s, "expr", None), _PATHS):  # another name for a part
            same = self.read(s.expr, s)
            if isinstance(same, _Part | _Def):
                return same
        return _Value(self, name)

    def read(self, node, s):
        """What node, in line s, reads as: what declares gives for a path, a const's
        variable, or None. Everything in it is read, so every name is checked."""
        if isinstance(node, ast.Name):
            if node.id in self.names:
                return self.declares(node.id)
            try:
                return self.module.sources[s.file][node.id]
            except _MATH_ERRORS as e:
                raise self.error(str(e), s) from None
        if isinstance(node, ast.Attribute):
            owner = self.read(node.value, s)
            if not isinstance(owner, _Part):
                raise self.error(f"{ast.unparse(node.value)} has no parts", s)
            if node.attr not in owner.definition.names:
                message = f"{ast.unparse(node.value)} has no {node.attr}: its type is"
                raise self.error(f"{message} {owner.definition.model.name}", s)
            listed = owner.definition.names[node.attr]
            if owner.definition.model.interface and isinstance(listed, Use):
                message = f"{ast.unparse(node)} is a use {owner.definition.model.name}"
                raise self.error(f"{message} lists: read what is bound to it", s)
            return owner.definition.declares(node.attr)
        if isinstance(node, ast.Subscript):
            self.read(node.slice, s)
            return self.read(node.value, s)
        called = node.func if isinstance(node, ast.Call) else None
        for child in ast.iter_child_nodes(node):
            if child is not called:  # built in, or the build's to refuse
                self.read(child, s)
        return None

    def places(self):
        """(line, model) for each line here that places a model, as its type states: a
        param's choice places all that its type does."""
        for s in self.names.values():
            if isinstance(s, Assign) and _places(s):
                model = self.read(s.expr.func, s)
                if isinstance(model, _Def):
                    yield s, model

    @cached_property
    def names(self):
        "The line that declares each name."
        return _declared(self.body())

    def kind(self, name):
        "What name declares, as the IR names it; None if nothing here does."
        s = self.names.get(name)
        if s is None:
            return None
        return _kind(s, self.names) if s.name == name else "data"  # growth's fraction

    def ndim(self, name):
        "How many axes name is declared with, read from its syntax."
        s = self.names.get(name)
        shape = getattr(s, "shape", None)
        if shape is None or s.name != name:  # growth's fraction is one number
            return 0
        return len(shape.elts) if isinstance(shape, ast.Tuple) else 1

    @cached_property
    def node_class(self):
        "The class its nodes are built as: a subclass of its parent's."
        base = self.parent().node_class if self.model.extends else Model
        doc = {"__doc__": self.model.description}
        return type(self.model.name, (base,), doc) if self.model.name else Model


def _loop(placed, above):
    "Why placed can't be placed below the definitions above, or None if it can."
    if placed not in above:
        return None
    names = " -> ".join(d.model.name for d in above[above.index(placed) :])
    return f"{placed.model.name} places itself: {names} -> {placed.model.name}"


def _check_placements(definitions):
    """No model places itself, directly or through its submodels, whatever its params
    choose. A loop that only a choice makes is found as it is built."""
    done = set()

    def follow(d, above):
        for s, placed in d.places():
            if why := _loop(placed, above):
                raise d.error(why, s)
            if placed not in done:
                follow(placed, (*above, placed))
        done.add(d)

    for d in definitions:
        if d not in done:
            follow(d, (d,))


def _merge(definition, lines):
    """definition's own lines merged by name over inherited lines.

    A line reusing an inherited name must override it, keeping what it replaces;
    override group.label replaces one member of a group. Its Set lines join the
    parent's, and which wins is settled as they are applied. Its objective, if it
    states one, stands in place of an inherited one.
    """
    named = _named(lines)
    declared = named | _named(definition.model.body)
    sets = [s for s in lines if isinstance(s, Set)]
    objective = [s for s in lines if isinstance(s, Objective)]
    own, own_objective = set(), []
    nothing = f"nothing in {definition.model.extends}" if lines else "nothing"
    for s in definition.model.body:
        if isinstance(s, Set):
            sets.append(s)
            continue
        if isinstance(s, Objective):
            if own_objective:
                raise s.error("a model has one minimize or maximize")
            own_objective = objective = [s]
            continue
        group, _, label = s.name.partition(".")
        old = named.get(group)
        if label:  # override group.label: one member of a group
            labels = [m.name for m in getattr(old, "members", ())]
            if label not in labels:
                raise s.error(f"override {s.name} matches {nothing}")
            member = replace(s, name=label)
            members = tuple(member if m.name == label else m for m in old.members)
            named[group] = replace(old, members=members)
            continue
        if old is None and s.override:
            raise s.error(f"override {s.name} matches {nothing}")
        if old is None and isinstance(s, Use) and definition.model.extends:
            raise s.error(
                f"uses {s.name} isn't in {definition.model.extends}: a model takes the"
                " uses of the one it extends, and adds none"
            )
        if s.name in own:
            raise s.error(f"{s.name} is declared twice")
        own.add(s.name)
        if old is not None and not s.override:
            raise s.error(
                f"{s.name} is declared in {definition.model.extends}:"
                " write override to change it"
            )
        if old is not None:
            _check_replacement(old, s, declared, definition.module.sources)
        named[s.name] = s
    return (*objective, *sets, *named.values())


def _agreed(interfaces):
    "One line for each name interfaces list, which each that lists it must agree on."
    lines = {}
    for d in interfaces:
        for name, s in d.names.items():
            old = lines.setdefault(name, s)
            a, b = (_stated_type(x, d.module.sources) for x in (old, s))
            shapes = {_text(getattr(x, "shape", None)) for x in (old, s)}
            same = type(old) is type(s) and len(shapes) == 1
            if not (same and _fits(a, b) and _fits(b, a)):
                names = " and ".join(
                    i.model.name for i in interfaces if name in i.names
                )
                raise ValueError(f"{names} list {name} differently")
    return tuple(lines.values())


def _check_names(definition, lines):
    """No line reads a name that is both the model's and one its file defines.

    Either could be meant, and with extends the two may be written in different
    files, neither of which shows the other's. The error is in definition's file:
    at the line that reads the name, or else at the one that declares it."""
    declared = _declared(lines)
    for s in lines:
        for line in (s, *getattr(s, "members", ())):
            names = definition.module.sources[line.file].names
            for name in sorted(_reads(line) & declared.keys() & names.keys()):
                kind = "a const"
                if isinstance(names[name], _Def):
                    kind = "an interface" if names[name].model.interface else "a model"
                here = line.file == definition.module.name
                raise (line if here else declared[name]).error(
                    f"{name} is {kind} in {line.file} and a name in"
                    f" {definition.model.name}: rename one"
                )


def _reads(s):
    "Each plain name statement s's expressions hold."
    trees = [v for v in vars(s).values() if isinstance(v, ast.AST)]
    return {n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name)}


_KINDS = {
    Var: "free",
    Use: "use",
    Param: "param",
    Constraint: "constraint",
    Group: "group",
    Member: "variable",
}
_VALUED = ("free", "data", "computed", "expression")  # the kinds that have a value


def _kind(s, named):
    "What s declares, as the IR names it: data has a value as written, free doesn't."
    if not isinstance(s, Assign):
        return _KINDS[type(s)]
    if s.computed:
        return "computed"
    if _is_data(s.expr, named):
        return "data"
    return "submodel" if _places(s) else "expression"


def _named(lines):
    "Each line that declares a name, by it."
    return {s.name: s for s in lines if not isinstance(s, Set | Objective)}


def _declared(lines):
    "The line that declares each name, a growth variable's fraction among them."
    named = _named(lines)
    return named | {k: s for k, s in _fraction_names(lines) if k not in named}


def _is_data(expr, named):
    """Whether expr is made of numbers, pi and number params only, where named is
    its model's declarations by name."""
    called = {n.func for n in ast.walk(expr) if isinstance(n, ast.Call)}
    for node in ast.walk(expr):
        if isinstance(node, ast.Attribute | ast.Subscript | ast.Dict):
            return False
        if node in called:
            if getattr(node, "id", None) not in ("linspace", "sum"):
                return False
        elif isinstance(node, ast.Name) and node.id in named:
            if getattr(named[node.id], "type", None) not in NUMBERS:
                return False
        elif isinstance(node, ast.Name) and node.id not in _BUILTINS:
            return False
    return True


def _fraction_names(lines):
    "(name, statement) for the fraction each growth declaration in lines names."
    for s in lines:
        if isinstance(s, Var) and s.growth is not None:
            yield growth_fraction_name(s.name), s


def _places(s):
    "Whether an assignment places a submodel: calls something not built in."
    call = isinstance(s.expr, ast.Call) and not s.computed
    return call and getattr(s.expr.func, "id", None) not in _CALLS


def _is_monomial(value):
    "Whether value, element by element, is a monomial or a number."
    return all(isinstance(v, Monomial | Numbers) for v in np.ravel(value))


def _type_of(value):
    """The type of what a param holds, or a size: a model is its own, and a number is
    an integer or a number. None for anything else, whose dimensions _unit gives."""
    if isinstance(value, _Def):
        return value
    if isinstance(value, int | float):
        return "integer" if isinstance(value, int) else "number"
    return None


def _fits(given, wanted):
    """Whether what has type given can stand where type wanted is asked for: a type
    fits itself, an integer fits number, and a model fits any it extends or
    implements. What fits A + B fits both."""
    if isinstance(given, _Def):
        if isinstance(wanted, _Def) and wanted.model.interface and wanted.interfaces:
            return all(d in given.types for d in wanted.interfaces)
        return wanted in given.types
    return given == wanted or (given, wanted) == ("integer", "number")


def _misfit(use, wanted, given, shown):
    """Why use, of type wanted, can't take what reads as given, or None. An expression
    reads as None: its dimensions are checked as it is built."""
    if isinstance(wanted, _Def):
        if not isinstance(given, _Part):
            return f"uses {use.name} has type {use.type}, and {shown} isn't one"
        if _fits(given.definition, wanted):
            return None
        kind = given.definition.model.name
        return f"uses {use.name} has type {use.type}, and {shown} has type {kind}"
    if isinstance(given, _Part | _Def):
        return f"uses {use.name} takes a value, not {shown}"
    if isinstance(given, Variable):  # a const
        given = _key_type(given.key)
    elif isinstance(given, _Value):
        given = given.dimensions()
    if isinstance(given, Dimensions) and given != wanted:
        message = f"uses {use.name} must have the dimensions of {wanted.text}"
        return f"{message}, not {given.text}"
    return None


def _mismatch(old, new, named, sources):
    """Why new can't stand where old is, or None: it has old's kind, where anything
    with a value may replace anything else with one, its type, or a narrower one, and
    its shape. Whether a value stays a monomial is known once it is built."""
    kind, given = _kind(old, named), _kind(new, named)
    kind, given = ("variable" if k in _VALUED else k for k in (kind, given))
    if kind != given:
        return f"must be a {kind}"
    if kind not in ("variable", "use", "param"):
        return None
    was = _type(old, named, sources)
    if not _fits(_type(new, named, sources), was):
        if kind == "param" or isinstance(was, _Def):
            return f"must have type {old.type}, or a narrower one"
        return f"must have the dimensions of {was.text}"
    declared = isinstance(old, Var | Use | Member) and isinstance(new, Var | Use)
    if declared and _text(old.shape) != _text(new.shape):  # data's is its value's
        return "must have the same shape"
    return None


def _check_replacement(old, new, named, sources):
    "An override keeps the kind it replaces, its type, or a narrower one, and growth."
    try:
        why = _mismatch(old, new, named, sources)
    except _MATH_ERRORS as e:
        raise new.error(str(e)) from None
    if why:
        raise new.error(f"override {new.name} {why}")
    if (growth := getattr(old, "growth", None)) != getattr(new, "growth", None):
        raise new.error(
            f"override {new.name} must keep its growth ({growth or 'none'});"
            f" set {growth_fraction_name(new.name)} to change an allowance"
        )


def _stated_type(s, sources):
    """The type param or use s states: integer, number, dimensions, or the model it
    names in its file."""
    if s.type in NUMBERS or isinstance(s.type, Dimensions):
        return s.type
    try:
        return sources[s.file].definition(s.type)
    except (ValueError, TypeError) as e:
        message = not_a_type(s.type, str(e)) if isinstance(s, Use) else str(e)
        raise s.error(message) from None


def _type(s, named, sources):
    "The type s declares, a value's its dimensions."
    if isinstance(s, Param | Use | Member):
        return _stated_type(s, sources)
    units = s.units
    if _kind(s, named) == "data":  # its units follow its number
        ones = dict.fromkeys(named, 1)  # a param is a plain number, whatever its value
        units = _literal(s.expr, _BUILTINS | ones)[1]
    return _in_units(units or "")


@cache
def _in_units(units):
    "The type of a value shown in units."
    return Dimensions(f"[{units or '-'}]", qty(units).dimensionality)


def _key_type(key):
    "The type of a variable's value, by its key."
    return _in_units(key.unitrepr if key.units else "")


def _unit(value):
    "One value's pint unit, whether it is a number, a quantity or a gpkit expression."
    unit = getattr(value, "units", None) or DIMLESS_QUANTITY
    return getattr(unit, "units", unit)


def _check_power(base, exponent):
    """Raise unless a base with dimensions has a plain number as its exponent: a
    param's value would change the result's dimensions."""
    if not is_numeric(exponent) and any(
        _unit(v).dimensionality for v in np.ravel(base)
    ):
        raise ValueError(
            f"{ast.unparse(exponent)} isn't a plain number: as an exponent, it needs"
            " a dimensionless base"
        )


def _text(node):
    return None if node is None else ast.unparse(node)


def _undefined(name, files):
    "Why name isn't defined, and what to write if one of files, by name, defines it."
    message = f"{name} isn't defined"
    if name in files:
        return f"{message}: it is a file, whose definitions are {name}::Name"
    own = name.rpartition("::")[2]
    file = next((f for f, module in files.items() if own in module.names), None)
    return message if file is None else f"{message}: write {file}::{own}"


_TEXT = "<text>"  # what loads names the text it is given
_MARK = "library.gpm"  # the file that makes its folder a library


def _library(path):
    """The folder of the library path is in, the nearest holding _MARK, or None for text.

    Links aren't followed: an installed file may be a link to one kept elsewhere."""
    if path.name == _TEXT:
        return None
    parents = Path(os.path.abspath(path)).parents
    return next((p for p in parents if (p / _MARK).is_file()), None)


def _file_name(path, sources):
    """A file's name: its path from its library's name on, or, outside any library,
    from the folder of the first file loaded."""
    if library := _library(path):
        return Path(os.path.relpath(path, library.parent)).as_posix()
    first = next(iter(sources.values())).path if sources else path
    return Path(os.path.relpath(path.resolve(), first.resolve().parent)).as_posix()


def _top(imp):
    "The top folder of the library imp imports from, as installed."
    lib = imp.library
    try:
        spec = find_spec(lib)
    except ValueError:  # a module Python made itself, such as __main__
        spec = None
    if spec is None or not spec.submodule_search_locations:
        raise imp.error(f"{lib} isn't installed in this Python environment")
    folders = [Path(os.path.abspath(p)) for p in spec.submodule_search_locations]
    top = next((p for p in folders if (p / _MARK).is_file()), None)
    if top is None:
        raise imp.error(f"{lib} has no {_MARK} in its top folder: it isn't a library")
    if top.name != lib:
        message = f"{lib} is installed from a folder named {top.name}: they must match"
        raise imp.error(message)
    return top


def _from(imp, path):
    """The file that from library/folder import file names, for the file at path: in
    its own library's folder if that is the one named, else in the one installed."""
    ours = _library(path)
    top = ours if ours and ours.name == imp.library else _top(imp)
    path = top.parent / imp.path
    if not path.is_file():
        folder, _, file = imp.path.rpartition("/")
        raise imp.error(f"{folder} has no {file}")
    if (inner := _library(path)) != top:
        raise imp.error(f"{imp.path} is in another library, {inner.name}")
    return path


def _beside(imp, path, root):
    "The file that import names by its path from the one at path."
    if root is _NOWHERE:
        raise imp.error("text imports nothing by path without a root")
    target = path.parent / imp.path
    if root is not None and not target.resolve().is_relative_to(root):
        raise imp.error(f'import "{imp.path}" leaves its root')
    ours, theirs = _library(path), _library(target)
    if ours == theirs:  # in a library, .. is read as its names are, by no links
        return Path(os.path.abspath(target)) if ours else target
    if theirs is None:
        raise imp.error(f'import "{imp.path}" leaves the library {ours.name}')
    folder, _, file = _file_name(target, {}).removesuffix(".gpm").rpartition("/")
    raise imp.error(
        f'"{imp.path}" is in the library {theirs.name}: write from {folder}'
        f" import {file}"
    )


class _Module:
    "One file's names: the models and consts it defines, and the files it imports."

    def __init__(self, path, sources, root, text=None):
        """sources holds what lines are read from, by name: each file, then each setting.
        root is a folder every file imported by path must be inside, None for
        anywhere, or _NOWHERE for text given no root; text, if given, is what path
        holds.

        Its name, in errors and the IR, is _file_name's. Its key is that without
        .gpm, the file in file::Name wherever a definition is named from outside
        every file."""
        self.path, self.sources = path, sources
        self.name = _file_name(path, sources)
        self.key = self.name.removesuffix(".gpm")
        if isinstance(root, Path) and not path.resolve().is_relative_to(root):
            raise GPMError("this file isn't inside its root", self.name)
        if (library := _library(path)) and not library.name.isidentifier():
            message = f"{library.name} isn't a name: {_MARK} goes in the folder"
            raise GPMError(f"{message} Python imports", self.name)
        sources[self.name] = self
        text = path.read_text() if text is None else text
        self.file = parse(text, self.name)
        written = (*self.file.imports, *self.file.consts, *self.file.models)
        if path.name == _MARK and written:
            raise written[0].error(f"{_MARK} marks a library: it holds only comments")
        self.names, self.imports, self.joins = {}, {}, {}
        for d in (*self.file.models, *self.file.consts):
            if d.name in self.names:
                raise d.error(f"{d.name} is defined twice")
            const = isinstance(d, Assign)
            self.names[d.name] = self.const(d) if const else _Def(d, self)
        for imp in self.file.imports:
            target = _from(imp, path) if imp.library else _beside(imp, path, root)
            if imp.name in self.imports:
                raise imp.error(f"two imports are named {imp.name}: rename one with as")
            name = _file_name(target, sources)
            module = sources.get(name)
            if module is None:  # a library's own imports can't leave it
                module = _Module(target, sources, None if imp.library else root)
            elif module.path.resolve() != target.resolve():
                both = f"{module.path} and {target}"
                raise imp.error(f"two files are named {name}: {both}")
            self.imports[imp.name] = module

    def definition(self, name, files=None):
        """The model or interface that Tank or lib::Tank names, or the type A + B, where
        files are this one's imports if None."""
        if " + " in name:
            return self.joined(name)
        value = self.find(name, self.imports if files is None else files)
        if not isinstance(value, _Def):
            raise TypeError(f"{name} isn't a model")
        return value

    def interface(self, name):
        "The interface name means here."
        if not (d := self.definition(name)).model.interface:
            raise TypeError(f"{name} is a model, not an interface")
        return d

    def joined(self, name):
        "The type A + B: an interface that lists what each of those named does."
        if name not in self.joins:
            names = tuple(name.split(" + "))
            model = ModelDef(name, None, (), 0, names, True, line=0, file=self.name)
            self.joins[name] = _Def(model, self)
            for each in names:
                self.interface(each)
            self.joins[name].body()
        return self.joins[name]

    def __getitem__(self, name):
        "What a name written in this file means: its own, file::Name, or a built-in."
        if name in _BUILTINS and name not in self.names:
            return _BUILTINS[name]
        return self.find(name, self.imports)

    def find(self, name, files):
        "What name means here, where files holds each file it may name before ::."
        file, _, own = name.rpartition("::")
        module = files.get(file) if file else self
        if module is None or own not in module.names:
            raise ValueError(_undefined(name, files))
        return module.names[own]

    def const_ref(self, name):
        "The ref of the const that name, written in this file, means; None if none."
        file, _, own = name.rpartition("::")
        module = self.imports.get(file) if file else self
        const = module.names.get(own) if module else None
        return const.key.ref if isinstance(const, Variable) else None

    def const(self, s):
        "The variable a const of this file is: no model owns it, so its ref is file::name."
        if not isinstance(s.expr, ast.Constant | Quantity):
            raise s.error(f"const {s.name} is a number, with its units")
        try:
            magnitude, units = _literal(s.expr, _BUILTINS)
            return Variable(
                s.name, units, s.description, value=magnitude, namespace=self.key
            )
        except _MATH_ERRORS as e:
            raise s.error(str(e)) from None


def _names(node):
    "A path's parts, as its scopes name them: (points[2], P) for points[2].P."
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        return (*_names(node.value), node.attr)
    *head, last = _names(node.value)
    return (*head, f"{last}[{ast.unparse(node.slice)}]")


def _not_placed(target, definition, read):
    """Why a model of this definition can't set target, or None if it can: each part
    on the way is one a model places, and what is set is its own, not a use or an
    expression. read gives the part a path names, which has a definition."""
    last = target.value if isinstance(target, ast.Subscript) else target
    node = last
    while node is not None:
        if isinstance(node, ast.Subscript):
            node = node.value
            continue
        if isinstance(node, ast.Name):
            name, owner, above = node.id, definition, None
        else:
            name, above = node.attr, node.value
            owner = getattr(read(above), "definition", None)
        kind = owner.kind(name) if owner else None
        shown = ast.unparse(node)
        if kind == "use":
            return f"{shown} is a use: set what is bound to it"
        if kind == "expression" and node is last:
            return f"{name} is an expression: set its inputs"
        if kind == "expression":
            return f"{shown} is another name for a part: use the path it is placed at"
        node = above
    return None


class _Setter(NamedTuple):
    "A line that sets a value or a choice, and the scope it is a line of."

    # lowest wins: how deep its scope is, then how far up `extends` its model is
    rank: tuple
    scope: "_Scope"
    line: Statement


class _Reading:
    "A scope as one of its lines reads it: the scope's names, then the line's file's."

    def __init__(self, scope, module):
        self.scope, self.module = scope, module

    def __getitem__(self, name):
        if name in self.scope.statements:
            return self.scope[name]
        return self.module[name]


class _LocalReading(_Reading):
    "A scope as its own report section reads it: a stand-in for each local name."

    def __getitem__(self, name):
        if name in self.scope.stand_ins:
            return self.scope.stand_ins[name]
        return super().__getitem__(name)


class _Array:
    "A placed array of submodels: points[2] is one, points.x is x across them."

    def __init__(self, elements):
        self.elements = elements

    @property
    def definition(self):
        "The definition its elements share, or None if it has none."
        return self.elements[0].definition if self.elements else None

    def __len__(self):
        return len(self.elements)

    def __getitem__(self, idx):
        picked = self.elements[idx]
        return _Array(picked) if isinstance(idx, slice) else picked

    def part(self, name):
        "name in every element: an array of scopes, or a vector, the array's axis first."
        parts = [element.part(name) for element in self.elements]
        if all(isinstance(p, _Scope | _Array) for p in parts):
            return _Array(parts)
        out = np.empty((len(parts), *(np.shape(parts[0]) if parts else ())), object)
        for i, p in enumerate(parts):
            out[i] = p
        return out.view(NomialArray)


def _literal(node, names):
    "(magnitude, units) of data, reading names; one quantity's units are as written."
    if isinstance(node, Quantity):
        return _Number(names).visit(node.value), node.units
    value = _Number(names).visit(node)
    if isinstance(value, ureg.Quantity):
        return value.magnitude, f"{value.units:~}"
    return value, None


def _plain(value):
    "A number numpy gives, a list's sum or element, as good as one written."
    return value.item() if isinstance(value, np.generic) else value


def _read_variables(value):
    "Whether value reads a variable, element by element."
    return [bool(getattr(v, "vks", None)) for v in np.ravel(value)]


class _Scope:
    "A placed submodel while it is built: its path and lazily resolved names."

    def __init__(self, definition, path, args, shared, at=None):
        """shared is (values, chosen, settings), one of each for the whole problem:
        the value set on each key; each _Setter, by rank, of each param's or Set
        line's full path and of each key; and the (path, line) that won for each.

        at holds each argument's _Setter, None for a model alone."""
        self.definition, self.path, self.args = definition, path, args
        self.alone = at is None
        self.above = (definition,)  # it, below each model it is placed in
        self.module, self.shared = definition.module, shared
        self.values, self.chosen, self.settings = shared
        self.at = at or {}
        self.statements = definition.names
        self.children, self.resolved = {}, {}
        self.stand_ins = {}  # for its report section: write
        self.own = {}  # each key this scope owns, and the line declaring it
        self.resolving, self.computed_inputs, self.sets = [], [], []
        self.params, self.bindings = {}, {}  # each param's value; each use's path
        self.array = None  # (name, count), for one element of an array
        self.objective_line = None  # what it minimizes, counted only at the root
        for s in definition.body():
            if isinstance(s, Objective):
                self.objective_line = s
            elif isinstance(s, Set):
                self.choose((*path, *_names(s.target)), self.setter(s))
                self.sets.append(s)
        for name, s in _fraction_names(definition.body()):
            if self.statements[name] is not s:
                raise self.error(f"{name} is {s.name}'s growth fraction", s)

    def error(self, message, s):
        "An error at statement s, naming its file, its line and this scope's path."
        where = f" (in {'.'.join(self.path)})" if self.path else ""
        return s.error(message + where)

    def setter(self, line):
        """line, one of this scope's, as what sets a value or a choice. load's caller's
        is written in no model, and stands over the model's own."""
        models = [d.model for d in (self.definition, *self.definition.ancestors())]
        wrote = [i for i, m in enumerate(models) if any(s is line for s in m.body)]
        return _Setter((len(self.path), *(wrote or [-1])), self, line)

    def choose(self, what, setter):
        """Whether setter's is the one that stands, of those met so far, on what: a full
        path or a variable's key. One model sets a thing at most once."""
        given = self.chosen.setdefault(what, {})
        if setter.rank in given:
            other = given[setter.rank].line
            name = ".".join(what) if isinstance(what, tuple) else what.ref
            where = f"line {other.line}" if other.line else other.file
            message = f"{name.partition('#')[0]} is set twice: {where} sets it too"
            raise setter.scope.error(message, setter.line)
        given[setter.rank] = setter
        return setter.rank == min(given)

    def reading(self, s):
        "This scope as statement s reads it: its names, then those of s's file."
        return _Reading(self, self.module.sources[s.file])

    def part(self, name):
        "A name declared in this scope, read through a path: pipe.D."
        if name not in self.statements:
            raise ValueError(f"{'.'.join(self.path)} has no {name}")
        return self[name]

    def __getitem__(self, name):
        "What a name declared here means, resolved the first time it is read."
        if name in self.resolved:
            return self.resolved[name]
        statement = self.statements[name]
        if name in self.resolving:
            chain = " -> ".join([*self.resolving[self.resolving.index(name) :], name])
            raise self.error(f"{name} depends on itself: {chain}", statement)
        self.resolving.append(name)
        try:
            if name == statement.name:
                self.resolved[name] = self.resolve(statement)
            else:
                self.resolved[name] = self.fraction(name, statement)
        finally:
            self.resolving.pop()
        return self.resolved[name]

    def fraction(self, name, s):
        "The fixed fraction growth variable s declares, which an argument may set."
        fraction = Variable(self[s.name].key.growth_fraction)
        if name in self.args:
            self.set(fraction, self.args[name], s, self.at[name])
        return fraction

    def param(self, s):
        """A param's value, of its type: set by path from above, an argument, or its
        default."""
        path, argument = (*self.path, s.name), self.at.get(s.name)
        if argument is not None:
            self.choose(path, argument)
        if setters := self.chosen.get(path):
            setter = setters[min(setters)]
            at = setter.line
            if setter is argument:
                value = self.args[s.name]
            else:
                value = setter.scope.eval(at.expr, at)
        else:
            value, at = self.eval(s.default, s), None
        if not getattr(value, "vks", None):  # gpkit holds 2*pi as a constant
            value = getattr(value, "value", value)
        shown = value.model.name if isinstance(value, _Def) else value
        if not _fits(_type_of(value), _stated_type(s, self.module.sources)):
            message = f"param {s.name} has type {s.type}, and {shown} isn't one"
            raise self.error(message, at or s)
        if isinstance(value, _Def) and value.model.interface:
            message = f"param {s.name} takes a model, and {shown} is an interface"
            raise self.error(message, at or s)
        if at is not None:
            self.settings[path] = (".".join(path), at)
        return value

    def resolve(self, s):
        "The value a declaration gives its name."
        if isinstance(s, Constraint | Group):
            raise self.error(f"{s.name} is a constraint, not a value", s)
        if self.definition.model.interface:  # read alone, for a param's default
            raise _Unbound(f"{s.name} has no value in an interface", s.file, s.line)
        if isinstance(s, Param):
            self.params[s.name] = self.param(s)
            return self.params[s.name]
        if isinstance(s, Var):
            return self.variable(s, s.units, self.declared_shape(s) or None, None)
        if isinstance(s, Use):
            wanted = _stated_type(s, self.module.sources)
            if s.name not in self.args:
                if self.alone and isinstance(wanted, _Def):
                    return wanted.alone
                e = self.error(f"uses {s.name} is never bound", s)
                raise _Unbound(e.message, e.file, e.line)
            value, at = self.args[s.name], self.at[s.name].line
            if isinstance(wanted, _Def):  # what placed this checked it: see child
                if not self.path:  # load's caller has no submodel to give a root
                    raise self.error(_misfit(s, wanted, None, value), at)
                return value
            if not self.path:  # load's caller gives a root's use a number
                value = self.data(s, at)
            self.check_type(s, value)
            return value
        return self.assigned(s)

    def check_type(self, use, value):
        """A value use is bound to variables, or expressions of them, of its shape and
        dimensions, or errs where given."""
        at, shape = self.at[use.name].line, self.declared_shape(use)
        if not all(isinstance(v, Signomial) and v.vks for v in np.ravel(value)):
            message = f"uses {use.name} takes a variable or an expression of them,"
            message += " not a number or a guess: declare a variable and pass it"
            raise self.error(message, at)
        if np.shape(value) != shape:
            message = f"uses {use.name} has shape {shape}"
            message += f", but is bound to shape {np.shape(value)}"
            raise self.error(message, at)
        self.check_dimensions(f"uses {use.name}", value, use.type, at)

    def check_dimensions(self, name, value, wanted, s):
        "value, element by element, has the dimensions wanted, or errs at line s."
        for v in np.ravel(value):
            unit = _unit(v)
            if unit.dimensionality != wanted.dims:
                given = f"{unit:~C}".replace("**", "^") or "-"
                message = f"{name} must have the dimensions of {wanted.text}"
                raise self.error(f"{message}, not [{given}]", s)

    def declared_shape(self, s):
        "The shape a variable or use declares, () for a scalar."
        return () if s.shape is None else (self.size(s.shape, s),)

    def size(self, node, s):
        "How many elements a vector or an array that s declares has."
        size = self.eval(node, s)
        if not _fits(_type_of(size), "integer") or size < 0:
            message = f"{s.name}'s size must be a whole number, from params and numbers"
            raise self.error(message, s)
        return size

    def assigned(self, s):
        "name = expr: a submodel, data's variable, a named expression or computed."
        if s.computed:
            return self.computed(s)
        kind = self.definition.kind(s.name)
        if kind == "submodel":
            func = self.eval(s.expr.func, s)
            if isinstance(func, _Def):
                if s.units is not None:
                    raise self.error("a submodel has no units", s)
                return self.place(s, func)
        if s.count is not None:
            raise self.error("an array places a model: name(N) = Model(...)", s)
        if kind == "data":
            if s.units is not None:
                message = f"data's units go after its number, not after {s.name}"
                raise self.error(message, s)
            return self.data(s, s)
        if s.name in self.args:  # at the line that gave it, not this one
            message = f"{s.name} is an expression: set its inputs"
            raise self.error(message, self.at[s.name].line)
        return self.stated(s, self.eval(s.expr, s))

    def data(self, s, written):
        "The variable s declares, with the value and units that line `written` gives."
        try:
            magnitude, units = _literal(written.expr, self.reading(written))
        except _MATH_ERRORS as e:
            raise self.error(str(e), written) from None
        return self.variable(s, units, np.shape(magnitude) or None, magnitude)

    def stated(self, s, value):
        """A named expression's value, in the units its line states: value itself if
        it is in them, so that another name for a variable is that variable.

        gpkit makes anything times 0 a bare 0, which is 0 in any units."""
        given = [v for v in np.ravel(value) if not isinstance(v, Numbers) or v != 0]
        units = s.units or ""
        self.check_dimensions(s.name, given, _in_units(units), s)
        if all(_unit(v) == qty(units).units for v in given):
            return value
        return value.to(units)

    def computed(self, s):
        "computed name = expr: a variable whose Formula is evaluated before each solve."
        tree = self.formula(s)
        inputs = [key for key in tree.inputs.values() if not is_veckey(key)]
        self.computed_inputs.append((s, inputs))
        units = s.units or ""
        self.check_dimensions(s.name, tree.value, _in_units(units), s)
        shape = np.shape(tree.value) or None
        return self.variable(s, units, shape, Formula(tree.ast))

    def formula(self, s, reading=_Reading):
        "The formula computed value s writes, its names read by reading."
        try:
            return _Tree(reading(self, self.module.sources[s.file]), s.expr)
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None

    def value(self, key):
        "key's value: one set on it, else its own; None if free."
        return self.values.get(key, key.value)

    def fixed(self, key):
        "Whether key has a value."
        return self.value(key) is not None

    def objective(self, s):
        "The cost s minimizes, or its MarginObjective if it is a margin."
        if s.sense == "margin":
            return self.margin(s)
        cost = self.eval(s.expr, s)
        return 1 / cost if s.sense == "maximize" else cost

    def margin(self, s):
        """maximize margin A - B: A, a fixed variable, less each term the line
        subtracts, which together are B, a posynomial. A - C - D is A - (C + D)."""
        node, subtracted = s.expr, []
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            subtracted.insert(0, node.right)
            node = node.left
        if not subtracted:
            raise self.error("a margin is written maximize margin A - B", s)
        plus = self.eval(node, s)
        if not isinstance(plus, Variable):
            message = "a margin is taken from one variable, A:"
            raise self.error(f"{message} {ast.unparse(node)} is an expression", s)
        if not self.fixed(plus.key):
            raise self.error(
                f"a margin is taken from a fixed value: fix {plus.key.name}", s
            )
        added = reduce(lambda b, c: ast.BinOp(b, ast.Add(), c), subtracted)
        minus = self.eval(added, s)
        try:
            return MarginObjective(ast.unparse(s.expr), plus, minus)
        except ValueError as err:
            raise self.error(str(err), s) from None

    def check_reached(self, used):
        "Every free variable here and below is in a constraint or the objective."
        for key, s in self.own.items():
            if not self.fixed(key) and key not in used:
                raise self.error(
                    f"{s.name} is free but reaches no constraint,"
                    " so it would have no value",
                    s,
                )
        for child in self.children.values():
            child.check_reached(used)

    def check_inputs(self):
        "Every computed value's inputs are fixed, here and below, once all are set."
        for s, inputs in self.computed_inputs:
            for key in inputs:
                if not self.fixed(key):
                    raise self.error(
                        f"{s.name} is computed from {key.name}, which isn't fixed", s
                    )
        for child in self.children.values():
            child.check_inputs()

    def variable(self, s, units, shape, value):
        "A variable this scope owns; an argument sets its value."
        kw = {"lineage": self.path, "value": value}
        if isinstance(s, Var) and s.growth is not None:
            kw["growth"] = s.growth
        if shape is None:
            v = Variable(s.name, units, s.description, **kw)
            self.own[v.key] = s
        else:
            v = ArrayVariable(shape, s.name, units, s.description, **kw)
            self.own.update((e.key, s) for e in np.ravel(v))
        if v.key.growth is not None:  # its fraction is declared with it
            self.own[v.key.growth_fraction] = s
        if s.name in self.args:
            self.set(v, self.args[s.name], s, self.at[s.name])
        return v

    def apply(self, s):
        """A Set line's value, on a variable.

        A param it names was chosen as its scope resolved, matched by the path as
        written, before any scope it passes through existed.
        """
        why = _not_placed(s.target, self.definition, lambda part: self.eval(part, s))
        if why:  # the parts chosen may differ from the types checked
            raise self.error(why, s)
        last = s.target.value if isinstance(s.target, ast.Subscript) else s.target
        if isinstance(last, ast.Attribute):
            owner, name = self.eval(last.value, s), last.attr
            if isinstance(owner, _Array):
                self.set_across(owner, name, s)
                return
            statements = owner.statements if isinstance(owner, _Scope) else {}
            if last is s.target and isinstance(statements.get(name), Param):
                setters = self.chosen.get((*owner.path, name), {}).values()
                if any(setter.line is s for setter in setters):
                    return
                path = ".".join((*owner.path[len(self.path) :], name))
                raise self.error(f"set param {name} by its path: {path}", s)
        value = self.eval(s.expr, s, evaluator=_Number)
        self.set(self.eval(s.target, s), value, s, self.setter(s))

    def set_across(self, owners, name, s):
        "Set each variable as if its indexed path had been written separately."
        value = self.eval(s.expr, s, evaluator=_Number)
        try:
            if isinstance(s.target, ast.Subscript):  # points.x[i] is points[i].x
                owners = owners[self.eval(s.target.slice, s)]
            scopes = np.asarray(owners, dtype=object)
            targets = [scope.part(name) for scope in scopes.flat]
            if not targets or not hasattr(targets[0], "key"):
                raise self.error("a value is set only on a variable", s)
            values = array_values(name, value, scopes.shape, np.shape(targets[0]))
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None
        setter = self.setter(s)
        for target, part in zip(targets, values):
            self.set(target, _plain(part), s, setter)

    def set(self, target, value, s, setter):
        """A value setter gives one of the problem's variables, element by element,
        with errors told at statement s."""
        if not hasattr(target, "key"):
            raise self.error("a value is set only on a variable", s)
        if callable(target.key.value):  # a Formula, or one element of its vector
            raise self.error(f"{target.key.name} is computed: set its inputs", s)
        if isinstance(value, _Scope | _Def | _Module):
            raise self.error(f"{target.key.name} takes a fixed value, not {value}", s)
        key, shape = target.key, np.shape(target)
        if np.shape(value) not in ((), shape):
            message = f"{key.name} has shape {shape}, not {np.shape(value)}"
            raise self.error(message, setter.line)
        self.check_dimensions(key.name, value, _key_type(key), setter.line)
        value = np.asarray(to_magnitude(key, value), dtype=object)
        for element, v in zip(np.ravel(target), np.broadcast_to(value, shape).flat):
            if self.choose(element.key, setter):
                self.values[element.key] = _plain(v)
                self.settings[element.key] = (key.ref, setter.line)

    def place(self, s, definition):
        """A submodel this scope places, or an array of them, its arguments read here.

        An argument to an array broadcasts over it as numpy does, the array's axis
        first: one with an axis more than its declaration has a value per element.
        """
        args = {
            kw.arg: self.eval(kw.value, s, evaluator=definition.evaluator(kw.arg))
            for kw in s.expr.keywords
        }
        if s.count is None:
            return self.child(s.name, definition, args, s, ())
        n = self.size(s.count, s)
        each = set()
        for name, value in args.items():
            shape = (len(value),) if isinstance(value, _Array) else np.shape(value)
            if len(shape) == definition.ndim(name) + 1:
                if shape[0] != n:
                    raise self.error(
                        f"{s.name} has {n} elements, but {name} has {shape[0]} values",
                        s,
                    )
                each.add(name)
        elements = []
        for i in range(n):
            element_args = {
                k: _plain(v[i]) if k in each else v for k, v in args.items()
            }
            name = f"{s.name}[{i}]"
            element = self.child(name, definition, element_args, s, each)
            element.array = (s.name, n)
            elements.append(element)
        return _Array(elements)

    def child(self, name, definition, args, s, each):
        """One submodel placed here, under name, by statement s; each names the
        arguments given element by element, so their written paths aren't theirs."""
        if why := _loop(definition, self.above):
            raise self.error(why, s)
        at = dict.fromkeys(args, self.setter(s))
        child = _Scope(definition, (*self.path, name), args, self.shared, at)
        child.above = (*self.above, definition)
        for use in definition.names.values():
            if isinstance(use, Use) and (why := self.lacks(definition, use, args)):
                kind = getattr(use.type, "text", use.type)
                needs = f"{definition.model.name} needs {use.name}: {kind}"
                raise self.error(f"{needs}; {self.definition.model.name} {why}", s)
        for kw in s.expr.keywords:
            if isinstance(child.statements[kw.arg], Use):
                written = None if kw.arg in each else kw.value
                child.bindings[kw.arg] = self.bound(args[kw.arg], written)
        self.children[name] = child
        return child

    def lacks(self, definition, use, args):
        """Why args don't give use what it needs, or None: a choice may need more than
        the type its placement was checked against."""
        if use.name not in args:
            return "doesn't give it"
        wanted, value = _stated_type(use, definition.module.sources), args[use.name]
        if not isinstance(wanted, _Def):
            return None  # its shape and dimensions are checked as it is read
        if isinstance(value, _Array):
            return "gives an array"
        if _fits(value.definition, wanted):
            return None
        return f"gives {value.definition.model.name}"

    def bound(self, value, written):
        """The path a use placed here is bound to: a submodel's or variable's own,
        else the path written, read here; None for an expression that isn't one."""
        if isinstance(value, _Scope):
            return ".".join(value.path)
        if (key := getattr(value, "key", None)) is not None:
            return key.ref
        return self.path_of(written)

    def path_of(self, node):
        "The full path a written name or path reads here, through uses; or None."
        if isinstance(node, ast.Attribute):
            base = self.path_of(node.value)
            return None if base is None else f"{base}.{node.attr}"
        if not isinstance(node, ast.Name):
            return None
        if node.id in self.bindings:
            return self.bindings[node.id]
        if node.id in self.statements:
            return ".".join((*self.path, node.id))
        return None

    def eval(self, node, s, reading=_Reading, evaluator=None):
        "node's value, read in this scope, for statement s."
        names = reading(self, self.module.sources[s.file])
        try:
            return (evaluator or _Eval)(names).visit(node)
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None

    def finish(self):
        "Resolve every name here and below, then apply the values set from here."
        for name, s in self.statements.items():
            if not isinstance(s, Constraint | Group):
                _ = self[name]
        self.check_kept()
        for child in self.children.values():
            child.finish()
        for s in self.sets:
            self.apply(s)

    def check_kept(self):
        """Each variable an interface lists is a monomial, and each value an override
        replaces keeps its shape, and stays a monomial if it was one."""
        for d in self.definition.types:
            for name, old in d.names.items():
                s = self.statements[name]
                if old is s or d.kind(name) not in ("variable", *_VALUED):
                    continue
                if old.name != name:  # growth's fraction, a number of its own
                    continue
                try:
                    shape, monomial = self.form(old)
                except (
                    GPMError
                ):  # it has no value here: the child changed what it reads
                    continue
                why, value = None, self[name]
                if np.shape(value) != shape:
                    why = f"has shape {np.shape(value)}, not {shape}"
                elif monomial and not _is_monomial(value):
                    why = (
                        "isn't a monomial: make it a variable, and write a tight"
                        " constraint on it"
                    )
                if why:
                    listed = isinstance(old, Member)
                    what = f"{d.model.name} lists {name}, which"
                    what = what if listed else f"override {name}"
                    raise self.error(f"{what} {why}", s)

    def form(self, s):
        "The shape of the value s declares, and whether it is a monomial."
        if not isinstance(s, Assign):
            return self.declared_shape(s), True
        if s.computed:
            return np.shape(self.formula(s).value), True
        value = self.eval(s.expr, s)
        return np.shape(value), _is_monomial(value)

    def constrain(self):
        "Read the constraints here and below, once every value is set."
        self.groups = {"": {}}
        for s in self.statements.values():
            if isinstance(s, Constraint):
                self.groups[""][s.name] = self.constraint(s)
            elif isinstance(s, Group):
                self.groups[s.name] = {
                    m.name: self.constraint(m, s.check) for m in s.members
                }
        for child in self.children.values():
            child.constrain()

    def check_nonzero(self, name, side):
        """The rule that neither side of a constraint is zero, element by element: a
        zero may drop some of a side's terms, never all of them."""
        array = isinstance(side, np.ndarray)
        for i, element in enumerate(side.flat if array else [side]):
            if self.is_zero(element):
                which = (
                    f"element {i} of the {name} side" if array else f"the {name} side"
                )
                raise ValueError(
                    f"{which} is zero: a zero may drop some terms, not all"
                )

    def is_zero(self, element):
        "Whether element is 0 at the values its variables are fixed to."
        element = getattr(element, "posynomial", element)  # a guess's terms
        if not hasattr(element, "hmap"):
            return isinstance(element, Numbers) and element == 0
        values = {vk: self.value(vk) for vk in element.vks}
        zeros = {vk: 0 for vk, v in values.items() if isinstance(v, Numbers) and v == 0}
        return not any(element.hmap.sub(zeros, element.vks, parsedsubs=True).values())

    def constraint(self, s, group_check=None):
        "A constraint, wrapped in what its check, or its group's, says it should be."
        if s.check and group_check and s.check != group_check:
            raise self.error("a constraint is tight or loose, not both", s)
        check = s.check or group_check
        c = self.relation(s)
        if isinstance(c, bool):  # == on a posynomial compares; only a monomial builds
            raise self.error("signomial equalities aren't supported", s)
        if not check:
            return c
        if c.oper == "=":
            raise self.error(f"{check} on an equality checks nothing", s)
        return (Tight if check == "tight" else Loose)([c])

    def relation(self, s, reading=_Reading):
        "The relation constraint s writes, its names read by reading."
        (op,), (right,) = s.expr.ops, s.expr.comparators
        left, right = (self.eval(e, s, reading) for e in (s.expr.left, right))
        try:
            self.check_nonzero("left", left)
            self.check_nonzero("right", right)
            return _RELATIONS[type(op)](left, right)
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None

    def write(self, node):
        """Give node what its report section shows of its source.

        A stand-in is a variable that isn't the problem's, for each value use and
        named expression. _local holds (stand-in, value, formula) for each. Read
        again with stand-ins, _written holds each constraint, by group and name, and
        _formulas each computed value's (tree, {ref: key it reads}), by its key."""
        for name, s in self.statements.items():
            if self.definition.kind(name) not in ("use", "expression"):
                continue
            elements = np.ravel(self[name])
            if isinstance(s, Use) and not self.path:
                continue  # the root's is its own variable
            if len(elements) and all(hasattr(v, "hmap") for v in elements):
                self.stand_ins[name] = self.stand_in(s, self[name])
        node._local, node._written = [], {}
        for name, s in self.statements.items():
            if name in self.stand_ins:
                named = isinstance(s, Assign)
                formula = self.eval(s.expr, s, _LocalReading) if named else self[name]
                node._local.append((self.stand_ins[name], self[name], formula))
            elif isinstance(s, Constraint):
                node._written["", name] = self.relation(s, _LocalReading)
            elif isinstance(s, Group):
                for m in s.members:
                    node._written[name, m.name] = self.relation(m, _LocalReading)
        again = {s: self.formula(s, _LocalReading) for s, _ in self.computed_inputs}
        node._formulas = {self[s.name].key: (f.ast, f.inputs) for s, f in again.items()}
        shown = constraint_varkeys(node._written.values())
        for stand_in, value, _ in tuple(node._local):  # an allowance applied here
            if stand_in.key.growth is not None:
                name, own = (Variable(v.key.growth_fraction) for v in (stand_in, value))
                if name.key in shown:
                    node._local.append((name, own, own))
        return node

    def stand_in(self, s, value):
        "A variable that isn't the problem's, named, shaped and in units as s's value."
        unit = _unit(np.ravel(value)[0])
        units = None if unit == ureg.dimensionless else f"{unit:C}"
        args = (s.name, units, s.description)
        growth = getattr(getattr(value, "key", None), "growth", None)
        kw = {"lineage": self.path, "growth": growth}
        if np.shape(value):
            return ArrayVariable(np.shape(value), *args, **kw)
        return Variable(*args, **kw)

    def node(self, cost=None):
        "This scope as a Model node, its children first."
        children = {name: child.node() for name, child in self.children.items()}
        groups = {label: g for label, g in self.groups.items() if g or label}
        node_class = self.definition.node_class
        node = node_class._node(self.path, groups, children, self.own, cost=cost)
        for _, inputs in self.computed_inputs:  # a const may be read nowhere else
            node.vks.update(inputs)
            node.substitutions.register_keys(inputs)
        return self.write(node)


class _Given:
    """Where a setting load's caller gave was written: no file, so its errors and
    the IR name the setting. A plain name is the problem's file's; file::Name is any
    loaded file's, by its key, so what a setting means depends on no import."""

    def __init__(self, module, files, key):
        self.module, self.files, self.name = module, files, f"settings[{key!r}]"
        module.sources[self.name] = self

    def __getitem__(self, name):
        if name in _BUILTINS and name not in self.module.names:
            return _BUILTINS[name]
        return self.module.find(name, self.files)


def _given(module, settings, files):
    """Each setting as the line of the root model it stands for: a plain name is an
    argument to the root, a path is a Set line, and minimize or maximize is an
    objective.

    A value that is a model's key in the IR names that model. It is looked up
    whole, since a key holds a path, parts/tank::Welded, that GPM would divide.
    """
    out = []
    for key, value in settings.items():
        source, text = _Given(module, files, key), str(value)
        file, _, name = text.rpartition("::")
        name = normalized(name)
        named = file in files and name in files[file].names
        try:
            if key in ("minimize", "maximize"):
                line = f"{key} {text}"
            else:
                line = f"{key} = {name if named else text}"
            (setting,) = parse(f"model Setting\n  {line}\n", source.name).models
            (s,) = setting.body
        except GPMError as e:
            if file and name.isidentifier():  # meant as file::Model
                message = f"{text} names no model the root loads"
                raise GPMError(message, source.name) from None
            raise GPMError(e.message, source.name) from None
        except ValueError:  # more lines than one
            raise GPMError("a setting is one value", source.name) from None
        computed = getattr(s, "computed", False)
        if not isinstance(s, Set | Assign | Objective) or computed:
            raise GPMError("a setting is a path and its value", source.name)
        if named and not isinstance(s, Objective):
            s = replace(s, expr=ast.Name(id=f"{file}::{name}", ctx=ast.Load()))
        out.append(replace(s, line=None))
    return out


def _argument(module, root_def, s):
    "What setting s gives the root model, read where it was given."
    try:
        return root_def.evaluator(s.name)(module.sources[s.file]).visit(s.expr)
    except _MATH_ERRORS as e:
        raise s.error(str(e)) from None


def _root(module, name, files):
    """The model to solve: the one named, or else the file's one model with an
    objective, its own or inherited."""
    if name is not None:
        try:
            path, sep, own = name.rpartition("::")
            found = module.definition(path + sep + normalized(own), files)
        except (ValueError, TypeError) as e:
            raise GPMError(str(e), module.name) from None
        if found.model.interface:
            message = f"{name} is an interface: solve a model that implements it"
            raise GPMError(message, module.name)
        return found
    found = [
        module.names[m.name]
        for m in module.file.models
        if any(isinstance(s, Objective) for s in module.names[m.name].body())
    ]
    if len(found) != 1:
        names = ", ".join(d.model.name for d in found) or "none"
        message = f"expected one model with an objective, found {names}: name one"
        raise GPMError(message, module.name)
    return found[0]


def _problem(module, root_def, files, settings):
    """The root model, its objective, and every value set from above.

    Settings are outermost of all: each replaces what the root, or any model it
    places, sets on the same thing, and an objective among them replaces the
    root's.
    """
    written = _Source(list(files.values()))
    given = _given(module, settings, files)
    at = {}
    for s in given:
        if not isinstance(s, Assign):
            continue
        if s.name in at:
            raise s.error(f"{s.name} is set twice: {at[s.name].file} sets it too")
        if why := root_def.unsettable(s.name):
            raise s.error(why)
        at[s.name] = s
    args = {name: _argument(module, root_def, s) for name, s in at.items()}
    root = _Scope(root_def, (), args, ({}, {}, {}), {})
    root.at.update((name, root.setter(s)) for name, s in at.items())
    sets = [s for s in given if isinstance(s, Set)]
    for s in sets:
        root.choose(_names(s.target), root.setter(s))
    objective = root.objective_line
    for s in given:
        if isinstance(s, Objective):
            objective = s
    if objective is None:
        message = f"{root_def.model.name} has no objective: minimize or maximize"
        raise GPMError(message, module.name)
    root.finish()
    for s in sets:
        root.apply(s)
    root.check_inputs()
    root.constrain()
    model = root.node(cost=root.objective(objective))
    root.check_reached(model.problem_varkeys())
    model.substitutions.update(root.values)
    # every name is read now, the objective's too
    model._gpm_source = json.dumps(written.document(root))
    return model


# ── What the source writes, for the IR ──────────────────────────────────────


class _Source:
    """The IR's gpm section: what the files write and where, and what each
    model_tree node adds, by instance_id.

    It points into the source by file and line rather than copying its text:
    a file is named by its path from the loaded file's folder, or, in a library,
    from the library's name on, and files(model) says where each was read. Names
    and paths are the identity, so lines only say where each is written. The
    section holds:

    - files: every file read, the loaded file first
    - definitions, by "file::Model", as a setting names it, the file without
      .gpm: its file, lines, extends, implements, interface (true for one, whose
      variables have kind variable), description; names,
      each name it writes itself as [kind, line], a group's constraints as
      their refs name them; inputs of each computed value, paths from the
      model that writes it or a const's ref; and params, each model param's
      choices
    - consts, by ref, "file::name": [file, line]
    - settings, by the path each value or param choice sets: [file, line] of
      the one that won, a vector element's over its whole vector's. They
      describe the files: a value changed after the load, by a substitution
      or free, shows in substitutions and kind, not here

    A node adds definition, params (the model each model param chose), bindings
    (each use's variable ref, submodel path, or the written path of an
    expression) and array ([name, count], on each element).
    """

    def __init__(self, modules):
        self.modules = modules
        self.defs = [m.names[d.name] for m in modules for d in m.file.models]

    def where(self, s):
        "Where line s is written: [file, line], or <settings> for load's caller."
        return ["<settings>" if s.line is None else s.file, s.line]

    def key(self, definition):
        return f"{definition.module.key}::{definition.model.name}"

    def document(self, root):
        """(section, nodes): the gpm section, and each tree node's additions.

        It defines the root, the models it places, each of their model params'
        choices, and every model these extend."""
        nodes, reached = {}, []
        self.nodes(root, nodes, reached)
        for d in reached:  # grows as it goes
            more = [t for t in d.types if t is not d]
            for s in d.model.body:
                more += self.choices(d, s) if isinstance(s, Param) else []
            reached.extend(m for m in more if m not in reached)
        section = {
            "files": [m.name for m in self.modules],
            "definitions": {
                self.key(d): self.definition(d) for d in self.defs if d in reached
            },
        }
        consts = {
            f"{m.key}::{c.name}": self.where(c)
            for m in self.modules
            for c in m.file.consts
        }
        settings = {path: self.where(s) for path, s in root.settings.values()}
        for name, value in (("consts", consts), ("settings", settings)):
            if value:
                section[name] = value
        return section, nodes

    def nodes(self, scope, out, reached):
        """What scope and each scope below it adds to its model_tree node; each
        one's definition joins reached."""
        node = {"definition": self.key(scope.definition)}
        if scope.definition not in reached:
            reached.append(scope.definition)
        chosen = {
            k: self.key(v) for k, v in scope.params.items() if isinstance(v, _Def)
        }
        if chosen:  # a number shows in what it shapes; its value is at its line
            node["params"] = chosen
        bindings = {k: v for k, v in scope.bindings.items() if v is not None}
        if bindings:
            node["bindings"] = bindings
        if scope.array:
            node["array"] = list(scope.array)
        out[".".join(scope.path)] = node
        for child in scope.children.values():
            self.nodes(child, out, reached)

    def definition(self, d):
        "One model as written: its file, lines, parent, description and names."
        entry = {"file": d.module.name, "lines": [d.model.line, d.model.end]}
        if d.model.extends:
            entry["extends"] = self.key(d.parent())
        if d.interfaces:
            entry["implements"] = [self.key(i) for i in d.interfaces]
        if d.model.interface:
            entry["interface"] = True
        if d.model.description:
            entry["description"] = d.model.description
        entry.update(self.written(d))
        return entry

    def written(self, d):
        """Each name a definition writes itself, as [kind, line]; a computed value's
        inputs; and each model param's choices, its default first.

        A constraint in a group is named as its ref names it: group[0], group.label.
        Inherited names are its parent's to say."""
        names, inputs, params = {}, {}, {}
        for s in d.model.body:
            if isinstance(s, Set | Objective):
                continue
            names[s.name] = [_kind(s, d.names), s.line]
            for name, _ in _fraction_names([s]):
                names[name] = ["data", s.line]
            if isinstance(s, Group):
                for m in s.members:
                    member = (
                        f"{s.name}[{m.name}]"
                        if isinstance(m.name, int)
                        else (f"{s.name}.{m.name}")
                    )
                    names[member] = ["constraint", m.line]
            if isinstance(s, Assign) and s.computed:
                paths = dict.fromkeys(_paths(s.expr))
                inputs[s.name] = [d.module.const_ref(p) or p for p in paths]
            if isinstance(s, Param) and (choices := self.choices(d, s)):
                params[s.name] = [self.key(c) for c in choices]
        out = {"names": names}
        for name, value in (("inputs", inputs), ("params", params)):
            if value:
                out[name] = value
        return out

    def choices(self, owner, param):
        """A model param's choices, its default first: every model of its type. Empty
        for a number. A choice may still not build or solve; the build says why when
        it is chosen."""
        wanted = _stated_type(param, owner.module.sources)
        default = owner.defaults.get(param.name)
        models = [d for d in self.defs if not d.model.interface]
        fits = [d for d in models if _fits(d, wanted)]
        return sorted(fits, key=lambda d: d is not default)


def _paths(node):
    "Each name or path an expression reads, as written: R_air, tank.m."
    if isinstance(node, ast.Name):
        if node.id not in _BUILTINS:
            yield node.id
    elif isinstance(node, ast.Attribute):
        yield ".".join(_names(node))
    elif isinstance(node, ast.Subscript):
        yield from _paths(node.value)
    elif isinstance(node, ast.Call):  # its function is no input
        for arg in node.args:
            yield from _paths(arg)
    else:
        for child in ast.iter_child_nodes(node):
            yield from _paths(child)


class _Eval(ast.NodeVisitor):
    "An expression's value: a number, quantity, gpkit expression, scope or model."

    def __init__(self, names):
        self.names = names

    def visit(self, node):
        "node's value, a plain number if it is one."
        return _plain(super().visit(node))

    def generic_visit(self, node):
        raise ValueError(f"{ast.unparse(node)} isn't a GPM expression")

    def visit_Constant(self, node):
        return node.value

    def visit_Quantity(self, node):
        "A gpkit constant, so gpkit does the arithmetic, units and all."
        value = self.visit(node.value)
        return value * units(node.units) if node.units else value

    def visit_Name(self, node):
        return self.names[node.id]

    def visit_Attribute(self, node):
        base = self.visit(node.value)
        if not isinstance(base, _Scope | _Array):
            raise TypeError(f"{ast.unparse(node.value)} has no parts")
        return base.part(node.attr)

    def visit_Subscript(self, node):
        idx = _Eval(self.names).visit(node.slice)
        return self.apply("index", self.visit(node.value), idx)

    def visit_Slice(self, node):
        parts = (node.lower, node.upper, node.step)
        return slice(*(None if p is None else self.visit(p) for p in parts))

    def apply(self, op, *values):
        "An operation's result."
        if op not in _OPS:
            name = "subtraction" if op == "sub" else op
            raise ValueError(f"{name} isn't GP-compatible")
        return _OPS[op](*values)

    def probe(self, value):
        "Something with value's units."
        return value

    def visit_BinOp(self, node):
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, ast.Pow):
            if any(_read_variables(right)):
                name = ast.unparse(node.right)
                message = f"{name} is a variable: an exponent is a number or param"
                raise ValueError(message)
            _check_power(self.probe(left), node.right)
        return self.apply(_OP_NAMES[type(node.op)], left, right)

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        return self.apply("neg", value) if isinstance(node.op, ast.USub) else value

    def visit_List(self, node):
        return np.array([self.visit(e) for e in node.elts])

    def visit_Dict(self, node):
        shares = [self.visit(v) for v in node.values]
        if any(_read_variables(shares)):
            raise ValueError("a guess's shares are numbers or params, not variables")
        return dict(zip(map(self.visit, node.keys), shares))

    def visit_Call(self, node):
        name = getattr(node.func, "id", None)
        one = len(node.args) == 1 and not node.keywords
        if one and (name == "sum" or name in FUNCTIONS):
            return self.apply(name, self.visit(node.args[0]))
        if name == "linspace" and len(node.args) == 3 and not node.keywords:
            args = [self.visit(a) for a in node.args]
            if not all(_fits(_type_of(a), "number") for a in args):
                raise ValueError("linspace takes numbers: linspace(start, stop, N)")
            return np.linspace(*args)
        if one and name == "guess":
            return guess(self.visit(node.args[0]))
        if name == "exp_guess" and len(node.args) == 2 and not node.keywords:
            return exp_guess(*(self.visit(a) for a in node.args))
        raise ValueError(f"{ast.unparse(node.func)} isn't a GPM function")


class _Number(_Eval):
    """A fixed value: a number or a pint quantity, so that a zero keeps its units. It
    reads no variable, even one that cancels."""

    def visit_Name(self, node):
        value = self.checked(super().visit_Name(node), node)
        return math.pi if value is pi else value

    def visit_Attribute(self, node):
        return self.checked(super().visit_Attribute(node), node)

    def checked(self, value, node):
        "value, which node names, unless it is a variable or an expression of them."
        if any(_read_variables(value)):
            name = ast.unparse(node)
            raise ValueError(f"a fixed value is made of numbers, not {name}")
        return value

    def visit_Quantity(self, node):
        value = self.visit(node.value)
        return ureg.Quantity(value, node.units) if node.units else value

    def visit_List(self, node):
        if any(isinstance(n, Quantity) for e in node.elts for n in ast.walk(e)):
            raise ValueError("a list's units follow it: [1, 2] [m]")
        return super().visit_List(node)


def _ones(key):
    "A value in key's units and of its shape, for working out a formula's."
    ones = np.ones(key.shape if key.idx is None and key.shape else ())
    return ones if key.units is None else ones * key.units


class _Tree(_Eval):
    """A computed value's expression as a formula tree, ast. inputs holds the variables
    it reads, by ref; value is what it works out to with each 1: its units and shape."""

    def __init__(self, names, expr):
        super().__init__(names)
        self.inputs = {}
        self.ast = self.visit(expr)
        self.value = self.probe(self.ast)

    def leaf(self, node):
        "A name, path or quantity: what it reads as, by its tree."
        value = _Eval(self.names).visit(node)
        self.inputs.update(variables_of(value))
        tree = to_ast(value)
        if _fits(_type_of(tree), "number"):
            return ConstNode(tree)
        if not isinstance(tree, ASTNode):  # none, or a scope, model or array
            raise TypeError(f"{ast.unparse(node)} can't be read in a computed value")
        return tree

    def probe(self, tree):
        "What tree works out to with every input 1: its units and shape."
        with np.errstate(all="ignore"):
            return evaluate(tree, lambda ref: _ones(self.inputs[ref]))

    def apply(self, op, *values):
        return ExprNode(op, values)

    visit_Constant = visit_Name = visit_Attribute = visit_Quantity = leaf
    visit_List = visit_Dict = _Eval.generic_visit

    def visit_Call(self, node):
        if getattr(node.func, "id", None) not in {"sum", *FUNCTIONS}:
            name = ast.unparse(node.func)
            raise ValueError(f"{name} can't be called in a computed value")
        return super().visit_Call(node)
