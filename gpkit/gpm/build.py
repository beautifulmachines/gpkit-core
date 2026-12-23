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
from functools import cached_property, reduce
from pathlib import Path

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
from ..constraints.tight import Tight
from ..margin_objective import MarginObjective
from ..model import Model
from ..nomials import (
    ArrayVariable,
    NomialArray,
    Signomial,
    Variable,
    exp_guess,
    guess,
)
from ..nomials.map import DIMLESS_QUANTITY
from ..units import units, ureg
from ..util.small_classes import Numbers
from ..varkey import growth_fraction_name
from .parse import (
    Assign,
    Constraint,
    GPMError,
    Group,
    Objective,
    Param,
    Quantity,
    Set,
    Use,
    Var,
    parse,
)

_OPS = {
    ast.Add: operator.add, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.LtE: operator.le, ast.GtE: operator.ge,
    ast.Eq: operator.eq,
}  # fmt: skip
_BUILTINS = {"pi": pi}
# what an expression that can't be evaluated raises, to be told with its line
_MATH_ERRORS = (ArithmeticError, AttributeError, TypeError, ValueError)
# built-in; any other call places
_CALLS = {"linspace", "sum", "guess", "exp_guess", *FUNCTIONS}


def load(path, model=None, *, root=None, settings=None) -> Model:
    """A model in a GPM file, ready to solve, as the root of everything it places.

    model names it; with no name, it is the file's one model that states an
    objective. Only the root's objective counts. root, if given, is a folder every
    file read must be inside. settings maps paths to values, each read as a line
    of the root would be and set after all of them: {"Tank": "CylindricalTank",
    "tank.SF": "2", "L": "3 [m]"}. "minimize" or "maximize" replaces the
    objective, as {"minimize": "tank.m"}.

    model and settings name another file's definition by that file's path from
    this one's folder, as the IR does, whether or not this one imports it:
    {"Tank": "parts/tanks::Sphere"}.
    """
    root = None if root is None else Path(root).resolve()
    return _load(Path(path), None, root, model, settings)


def loads(text, model=None, *, root=None, settings=None) -> Model:
    """A model in GPM text, as load reads one from a file.

    Its imports resolve inside the folder root and may not leave it; without a
    root, text imports nothing.
    """
    root = _NOWHERE if root is None else Path(root).resolve()
    path = Path("<text>") if root is _NOWHERE else root / "<text>"
    return _load(path, text, root, model, settings)


_NOWHERE = object()  # the root of text given none: it imports nothing


def _load(path, text, root, model, settings):
    "The model to solve: in text, or else in the file at path."
    loaded = {}  # every file read, by resolved path, this one first
    module = _Module(path, loaded, root, text)
    for m in loaded.values():  # every model read is well-formed, used or not
        for definition in m.file.models:
            m.names[definition.name].body()
    files = {m.key: m for m in loaded.values()}
    return _problem(module, _root(module, model, files), files, settings or {})


class _Def:
    """A model definition, with the file whose names its body reads.

    A model that extends another has its parent's lines merged with its own by
    name. Each line keeps the file it was written in, whose names it reads, as a
    Python function reads its own module's globals.
    """

    def __init__(self, model, module):
        self.model, self.module = model, module
        self.merged = None  # (body, files): its lines, and each line's file by id

    def __str__(self):
        return f"model {self.model.name}"

    def error(self, message, s):
        return GPMError(message, self.module.name, s.line)

    def parent(self):
        "The definition this one extends."
        try:
            return self.module.definition(self.model.extends)
        except (ValueError, TypeError) as e:
            raise self.error(str(e), self.model) from None

    def body(self, chain=()):
        "(lines, files): this model's lines, its parent's merged in, and their files."
        if self.merged is None:
            if self in chain:
                names = " -> ".join(d.model.name for d in (*chain, self))
                raise self.error(
                    f"{self.model.name} extends itself: {names}", self.model
                )
            extends = self.model.extends
            inherited = self.parent().body((*chain, self)) if extends else ((), {})
            self.merged = _merge(self, *inherited)
            _check_consts(self, *self.merged)
        return self.merged

    @cached_property
    def kind(self):
        "The class its nodes are built as: a subclass of its parent's."
        base = self.parent().kind if self.model.extends else Model
        doc = {"__doc__": self.model.description}
        return type(self.model.name, (base,), doc) if self.model.name else Model


def _merge(definition, lines, files):
    """definition's own lines merged by name over inherited lines and their files.

    A line reusing an inherited name must override it, keeping what it replaces;
    override group.label replaces one member of a group. The definition's Set lines
    come first, so where both it and its parent set one path, it wins. Its
    objective, if it states one, stands in place of an inherited one.
    """
    named = _named(lines)
    declared = named | _named(definition.model.body)
    sets, own_sets, files = [s for s in lines if isinstance(s, Set)], [], dict(files)
    objective = [s for s in lines if isinstance(s, Objective)]
    own, own_objective = set(), []
    nothing = f"nothing in {definition.model.extends}" if lines else "nothing"
    for s in definition.model.body:
        files[id(s)] = definition.module
        if isinstance(s, Set):
            own_sets.append(s)
            continue
        if isinstance(s, Objective):
            if own_objective:
                raise definition.error("a model has one minimize or maximize", s)
            own_objective = objective = [s]
            continue
        files.update((id(m), definition.module) for m in getattr(s, "members", ()))
        group, _, label = s.name.partition(".")
        old = named.get(group)
        if label:  # override group.label: one member of a group
            labels = [m.name for m in getattr(old, "members", ())]
            if label not in labels:
                raise definition.error(f"override {s.name} matches {nothing}", s)
            member = replace(s, name=label)
            files[id(member)] = definition.module
            members = tuple(member if m.name == label else m for m in old.members)
            named[group] = replace(old, members=members)
            files[id(named[group])] = files[id(old)]
            continue
        if old is None and s.override:
            raise definition.error(f"override {s.name} matches {nothing}", s)
        if s.name in own:
            raise definition.error(f"{s.name} is declared twice", s)
        own.add(s.name)
        if old is not None and not s.override:
            raise definition.error(
                f"{s.name} is declared in {definition.model.extends}:"
                " write override to change it",
                s,
            )
        if old is not None:
            _check_replacement(definition, old, s, declared)
        named[s.name] = s
    return (*objective, *own_sets, *sets, *named.values()), files


def _check_consts(definition, lines, files):
    """No line reads a name that is both the model's and a const in the line's file.

    Either could be meant, and with extends the two may be written in different
    files, neither of which shows the other's."""
    declared = {s.name for s in lines if not isinstance(s, Set | Objective)}
    declared.update(name for name, _ in _fraction_names(lines))
    for s in lines:
        for line in (s, *getattr(s, "members", ())):
            file = files[id(line)]
            for name in _reads(line) & declared:
                if isinstance(file.names.get(name), Assign):
                    message = (
                        f"{name} is a const in this file and a name in"
                        f" {definition.model.name}: rename one"
                    )
                    raise GPMError(message, file.name, line.line)


def _reads(s):
    "Each plain name statement s's expressions hold."
    trees = [v for v in vars(s).values() if isinstance(v, ast.AST)]
    return {n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name)}


_KINDS = {
    Var: "variable", Use: "use", Param: "param", Constraint: "constraint", Group: "group"
}  # fmt: skip


def _kind(s, named):
    "What s declares, in words: data and a free variable are both variables."
    if not isinstance(s, Assign):
        return _KINDS[type(s)]
    if s.computed:
        return "computed value"
    if _is_data(s.expr, named):
        return "variable"
    return "submodel" if _places(s) else "named expression"


def _named(lines):
    "Each line that declares a name, by it."
    return {s.name: s for s in lines if not isinstance(s, Set | Objective)}


def _is_data(expr, named):
    """Whether expr is made of numbers, pi and number params only, where named is
    its model's declarations by name."""
    called = {n.func for n in ast.walk(expr) if isinstance(n, ast.Call)}
    for node in ast.walk(expr):
        if isinstance(node, ast.Attribute | ast.Subscript | ast.Dict):
            return False
        if node in called:
            if node.id not in ("linspace", "sum"):
                return False
        elif isinstance(node, ast.Name) and node.id in named:
            param = named[node.id]
            others = {k: s for k, s in named.items() if k != node.id}
            if not isinstance(param, Param) or not _is_data(param.default, others):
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
    return (
        isinstance(s.expr, ast.Call) and getattr(s.expr.func, "id", None) not in _CALLS
    )


def _mismatch(old, new, named):
    """Why new can't stand where old is, or None: it keeps old's kind, and a
    variable's units and shape."""
    if (kind := _kind(old, named)) != _kind(new, named):
        return f"must stay a {kind}"
    if kind not in ("variable", "use"):
        return None
    if _dims(units := _units(old, named)) != _dims(_units(new, named)):
        return f"must have the same dimensions as [{units}]"
    declared = isinstance(old, Var | Use) and isinstance(new, Var | Use)
    if declared and _text(old.shape) != _text(new.shape):  # data's is its value's
        return "must keep its shape"
    return None


def _check_replacement(definition, old, new, named):
    "An override keeps the kind it replaces, and a variable's units, shape and growth."
    try:
        why = _mismatch(old, new, named)
    except _MATH_ERRORS as e:
        raise definition.error(str(e), new) from None
    if why:
        raise definition.error(f"override {new.name} {why}", new)
    if (growth := getattr(old, "growth", None)) != getattr(new, "growth", None):
        raise definition.error(
            f"override {new.name} must keep its growth ({growth or 'none'});"
            f" set {growth_fraction_name(new.name)} to change an allowance",
            new,
        )


def _units(s, named):
    "A variable's units: its data's, or as declared."
    if isinstance(s, Assign):
        ones = dict.fromkeys(named, 1)  # a param is a plain number, whatever its value
        return _literal(s.expr, _BUILTINS | ones)[1] or ""
    return s.units


def _dims(units):
    "Units' dimensions, to compare: None for a given submodel's use."
    if units is None:
        return None
    return ureg.Quantity(1, units if units not in ("", "-") else "").dimensionality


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


class _Module:
    "One file's names: the models and consts it defines, and the files it imports."

    def __init__(self, path, loaded, root, text=None):
        """root is a folder every file read must be inside, None for anywhere, or
        _NOWHERE for text given no root; text, if given, is what path holds.

        Its name, in errors and the IR, is its path from the problem's folder: the
        folder of the first file loaded. Its key is that without .gpm, the file in
        file::Name wherever a definition is named from outside every file."""
        base = next(iter(loaded), path.resolve()).parent
        self.name = Path(os.path.relpath(path.resolve(), base)).as_posix()
        self.key = self.name.removesuffix(".gpm")
        if isinstance(root, Path) and not path.resolve().is_relative_to(root):
            raise GPMError("this file isn't inside its root", self.name)
        loaded[path.resolve()] = self
        text = path.read_text() if text is None else text
        self.path, self.file = path, parse(text, self.name)
        self.names, self.imports, self.consts = {}, {}, {}
        for d in (*self.file.models, *self.file.consts):
            if d.name in self.names:
                raise GPMError(f"{d.name} is defined twice", self.name, d.line)
            self.names[d.name] = d if isinstance(d, Assign) else _Def(d, self)
        for imp in self.file.imports:
            if root is _NOWHERE:
                raise GPMError(
                    "text imports nothing without a root", "<text>", imp.line
                )
            target = path.parent / imp.path
            if isinstance(root, Path) and not target.resolve().is_relative_to(root):
                message = f'import "{imp.path}" leaves its root'
                raise GPMError(message, self.name, imp.line)
            if imp.name in self.imports:
                message = f"two imports are named {imp.name}: rename one with as"
                raise GPMError(message, self.name, imp.line)
            self.imports[imp.name] = loaded.get(target.resolve()) or _Module(
                target, loaded, root
            )

    def definition(self, name, files=None):
        "The model Tank or lib::Tank names, where files are this one's imports if None."
        value = self.find(name, self.imports if files is None else files)
        if not isinstance(value, _Def):
            raise TypeError(f"{name} isn't a model")
        return value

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
        value = module.names[own]
        return module.const(value) if isinstance(value, Assign) else value

    def const_ref(self, name):
        "The ref of the const that name, written in this file, means; None if none."
        file, _, own = name.rpartition("::")
        module = self.imports.get(file) if file else self
        if module and isinstance(module.names.get(own), Assign):
            return f"{module.key}::{own}"
        return None

    def const(self, s):
        "The variable a const of this file is: no model owns it, so its ref is file::name."
        if s.name not in self.consts:
            if not isinstance(s.expr, ast.Constant | Quantity):
                raise ValueError(f"const {s.name} is a number, with its units")
            magnitude, units = _literal(s.expr, _BUILTINS)
            self.consts[s.name] = Variable(
                s.name, units, s.description, value=magnitude, namespace=self.key
            )
        return self.consts[s.name]


def _names(node):
    "A path's parts, as its scopes name them: (points[2], P) for points[2].P."
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        return (*_names(node.value), node.attr)
    *head, last = _names(node.value)
    return (*head, f"{last}[{ast.unparse(node.slice)}]")


def _ndim(definition, name):
    "How many axes definition declares name with, read from its syntax."
    lines, _ = definition.body()
    declared = (s for s in lines if getattr(s, "name", None) == name)
    shape = getattr(next(declared, None), "shape", None)
    if shape is None:
        return 0
    return len(shape.elts) if isinstance(shape, ast.Tuple) else 1


class _Reading:
    "A scope as one of its lines reads it: the scope's names, then the line's file's."

    def __init__(self, scope, module):
        self.scope, self.module = scope, module

    def __getitem__(self, name):
        if name in self.scope.statements:
            return self.scope[name]
        return self.module[name]


class _Array:
    "A placed array of submodels: points[2] is one, points.x is x across them."

    def __init__(self, elements):
        self.elements = elements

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


def _read_variables(value):
    "Whether value reads a variable, element by element."
    return [bool(getattr(v, "vks", None)) for v in np.ravel(value)]


class _Scope:
    "A placed submodel while it is built: its path and lazily resolved names."

    def __init__(self, definition, path, args, shared, at=None):
        """shared is (values, chosen, settings), one of each for the whole problem:
        values set from above, by key; each Set line by the full path it targets;
        and where each value or param choice that won was set, by path.

        at holds where each argument was written, as (file's module, line)."""
        self.definition, self.path, self.args = definition, path, args
        self.module, self.shared = definition.module, shared
        self.values, self.chosen, self.settings = shared
        self.at = at or {}
        self.statements, self.children, self.resolved = {}, {}, {}
        self.own = {}  # each key this scope owns, and the line declaring it
        self.resolving, self.computed_inputs, self.sets = [], [], []
        self.params, self.bindings = {}, {}  # each param's value; each use's path
        self.array = None  # (name, count), for one element of an array
        self.objective_line = None  # what it minimizes, counted only at the root
        lines, files = definition.body()
        self.files = dict(files)  # each line's file, by id
        for s in lines:
            if isinstance(s, Objective):
                self.objective_line = s
            elif isinstance(s, Set):  # the outermost setter wins: it is created first
                self.chosen.setdefault((*path, *_names(s.target)), (self, s))
                self.sets.append(s)
            else:
                self.statements[s.name] = s
        for name, s in _fraction_names(lines):
            if name in self.statements:
                raise self.error(f"{name} is {s.name}'s growth fraction", s)
            self.statements[name] = s

    def check_args(self, placer):
        "Each argument names something here a value can be given to, or errs where given."
        model = self.definition.model.name
        for name in self.args:
            declared = self.statements.get(name)
            if not isinstance(declared, Var | Use | Param | Assign):
                raise placer.error_at(f"{model} has no {name} to set", self.at[name])
            if isinstance(declared, Assign) and _places(declared):
                message = f"{name} is placed in {model}: it takes no value"
                raise placer.error_at(message, self.at[name])

    def error_at(self, message, at):
        "An error where an argument was given: at is (file's module, line)."
        file, line = at
        where = f" (in {'.'.join(self.path)})" if self.path else ""
        return GPMError(message + where, file.name, line)

    def error(self, message, s):
        "An error at statement s, naming its file, its line and this scope's path."
        where = f" (in {'.'.join(self.path)})" if self.path else ""
        file = self.files.get(id(s), self.module)
        return GPMError(message + where, file.name, s.line)

    def reading(self, s):
        "This scope as statement s reads it: its names, then those of s's file."
        return _Reading(self, self.files.get(id(s), self.module))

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
        """A param's value: set by path from above, an argument, or its default.

        A default that is the param's own name means the model of that name in
        its file, as in param Wing = Wing. A model param is set only to a model
        in its default's extends family, and any other only to a plain number.
        """
        value = default = self.default(s)
        at = None
        if (setter := self.chosen.get((*self.path, s.name))) is not None:
            scope, line = setter
            value, at = scope.eval(line.expr, line), scope.where(line)
        elif s.name in self.args:
            value, at = self.args[s.name], self.at[s.name]
        if not getattr(value, "vks", None):  # gpkit holds 2*pi as a constant
            value = getattr(value, "value", value)
        if why := _outside(value, default):
            raise self.error_at(why, at or self.where(s))
        if at is not None:
            self.settings[".".join((*self.path, s.name))] = at
        return value

    def default(self, s):
        "A param's default, as its line writes it."
        if isinstance(s.default, ast.Name) and s.default.id == s.name:
            try:
                return self.files.get(id(s), self.module)[s.name]
            except ValueError as e:
                raise self.error(str(e), s) from None
        return self.eval(s.default, s)

    def resolve(self, s):
        "The value a declaration gives its name."
        if isinstance(s, Constraint | Group):
            raise self.error(f"{s.name} is a constraint, not a value", s)
        if isinstance(s, Param):
            self.params[s.name] = self.param(s)
            return self.params[s.name]
        if isinstance(s, Var) or (isinstance(s, Use) and not self.path):
            if s.units is None:
                raise self.error("a given submodel can't be a problem's root", s)
            return self.variable(s, s.units, self.declared_shape(s) or None, None)
        if isinstance(s, Use):
            if s.name not in self.args:
                raise self.error(f"uses {s.name} is never bound", s)
            if s.units is not None:  # a variable use, whose type is declared
                self.check_type(s, self.args[s.name])
            return self.args[s.name]
        return self.assigned(s)

    def check_type(self, use, value):
        "A value bound to a variable use has its shape and dimensions, or errs where given."
        shape = self.declared_shape(use)
        if np.shape(value) != shape:
            message = f"uses {use.name} has shape {shape}"
            message += f", but is bound to shape {np.shape(value)}"
            raise self.error_at(message, self.at[use.name])
        for v in np.ravel(value):
            given = v.units or DIMLESS_QUANTITY
            if given.dimensionality != _dims(use.units):
                message = f"uses {use.name} must have the same dimensions as"
                message += f" [{use.units}], not [{f'{given.units:~}' or '-'}]"
                raise self.error_at(message, self.at[use.name])

    def declared_shape(self, s):
        "The shape a variable or use declares, () for a scalar."
        if s.shape is None:
            return ()
        size = self.eval(s.shape, s)
        if not isinstance(size, int):
            message = f"{s.name}'s size must be a whole number, from params and numbers"
            raise self.error(message, s)
        return (size,)

    def assigned(self, s):
        "name = expr: a submodel, data's variable, a named expression or computed."
        if s.computed:
            return self.computed(s)
        if _places(s):
            func = self.eval(s.expr.func, s)
            if isinstance(func, _Def):
                return self.place(s, func)
        if s.count is not None:
            raise self.error("an array places a model: name(N) = Model(...)", s)
        if _is_data(s.expr, self.statements):
            try:
                magnitude, units = _literal(s.expr, self.reading(s))
            except _MATH_ERRORS as e:
                raise self.error(str(e), s) from None
            return self.variable(s, units, np.shape(magnitude) or None, magnitude)
        if s.name in self.args:  # at the line that gave it, not this one
            message = f"{s.name} is an expression: set its inputs"
            raise self.error_at(message, self.at[s.name])
        return self.eval(s.expr, s)

    def computed(self, s):
        "computed name = expr: a variable whose Formula is evaluated before each solve."
        tree = _Tree(self.reading(s))
        try:
            formula = Formula(tree.visit(s.expr))
            with np.errstate(all="ignore"):  # its units and shape, from inputs of 1
                probe = evaluate(formula.ast, lambda ref: _ones(tree.inputs[ref]))
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None
        self.computed_inputs.append((s, tree.inputs.values()))
        units = f"{probe.units:~}" if hasattr(probe, "units") else None
        return self.variable(s, units, np.shape(probe) or None, formula)

    def value(self, key):
        "key's value: one set on it or its whole vector, else its own; None if free."
        if key.veckey in self.values:
            whole = self.values[key.veckey]
            return whole[key.idx] if getattr(whole, "shape", None) else whole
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
            raise self.error("a margin is taken from one variable, A", s)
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
        units = None if units in ("", "-") else units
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
        name = getattr(s.target, "id", None)  # a setting on the root's own param
        if isinstance(self.statements.get(name), Param):
            return
        if isinstance(s.target, ast.Attribute):
            owner, name = self.eval(s.target.value, s), s.target.attr
            statements = owner.statements if isinstance(owner, _Scope) else {}
            if isinstance(statements.get(name), Param):
                if (*owner.path, name) in self.chosen:
                    return
                if owner.path[: len(self.path)] != self.path:
                    raise self.error(f"{name} is set from above, where it's placed", s)
                path = ".".join((*owner.path[len(self.path) :], name))
                raise self.error(f"set param {name} by its path: {path}", s)
        self.set(self.eval(s.target, s), self.eval(s.expr, s), s, self.where(s))

    def where(self, s):
        "(module, line): the file statement s was written in, and its line."
        return self.files.get(id(s), self.module), s.line

    def set(self, target, value, s, at):
        """A value set from above on one of the problem's variables, at statement s,
        written at `at`. The outermost is set last, so where it was set is kept."""
        if not hasattr(target, "key"):
            raise self.error("a value is set only on a variable", s)
        if callable(target.key.value):  # a Formula, or one element of its vector
            raise self.error(f"{target.key.name} is computed: set its inputs", s)
        if getattr(value, "vks", None) or isinstance(value, _Scope | _Def | _Module):
            raise self.error(f"{target.key.name} takes a fixed value, not {value}", s)
        key = target.key
        if key.veckey in self.values or any(k.veckey == key for k in self.values):
            raise self.error(
                f"{key.name} takes values whole or by element, not both", s
            )
        if np.shape(value) not in ((), np.shape(target)):
            message = f"{key.name} has shape {np.shape(target)}"
            raise self.error_at(f"{message}, not {np.shape(value)}", at)
        self.values[key] = getattr(value, "value", value)
        self.settings[key.ref] = at

    def place(self, s, definition):
        """A submodel this scope places, or an array of them, its arguments read here.

        An argument to an array broadcasts over it as numpy does, the array's axis
        first: one with an axis more than its declaration has a value per element.
        """
        if s.expr.args:
            raise self.error("arguments to a submodel are named: Model(x = ...)", s)
        args = {kw.arg: self.eval(kw.value, s) for kw in s.expr.keywords}
        for use in definition.body()[0]:
            if not isinstance(use, Use) or use.units is None:
                continue
            given = np.ravel(args.get(use.name, ()))
            if not all(isinstance(v, Signomial) and v.vks for v in given):
                message = f"uses {use.name} takes a variable or an expression of them,"
                message += " not a number or a guess: declare a variable and pass it"
                raise self.error(message, s)
        if s.count is None:
            return self.child(s.name, definition, args, s, ())
        n = self.eval(s.count, s)
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise self.error(f"{s.name} needs a whole number of elements", s)
        each = set()
        for name, value in args.items():
            shape = (len(value),) if isinstance(value, _Array) else np.shape(value)
            if len(shape) == _ndim(definition, name) + 1:
                if shape[0] != n:
                    raise self.error(
                        f"{s.name} has {n} elements, but {name} has {shape[0]} values",
                        s,
                    )
                each.add(name)
        elements = []
        for i in range(n):
            element_args = {k: v[i] if k in each else v for k, v in args.items()}
            name = f"{s.name}[{i}]"
            element = self.child(name, definition, element_args, s, each)
            element.array = (s.name, n)
            elements.append(element)
        return _Array(elements)

    def child(self, name, definition, args, s, each):
        """One submodel placed here, under name, by statement s; each names the
        arguments given element by element, so their written paths aren't theirs."""
        at = dict.fromkeys(args, self.where(s))
        child = _Scope(definition, (*self.path, name), args, self.shared, at)
        child.check_args(self)
        for kw in s.expr.keywords:
            if isinstance(child.statements[kw.arg], Use):
                written = None if kw.arg in each else kw.value
                child.bindings[kw.arg] = self.bound(args[kw.arg], written)
        self.children[name] = child
        return child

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

    def eval(self, node, s):
        "node's value, read in this scope, for statement s."
        try:
            return _Eval(self.reading(s)).visit(node)
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None

    def finish(self):
        "Resolve every name here and below, then apply the values set from here."
        for name, s in self.statements.items():
            if not isinstance(s, Constraint | Group):
                _ = self[name]
        for child in self.children.values():
            child.finish()
        for s in reversed(self.sets):  # the outermost value wins: it is written last
            self.apply(s)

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
        (op,), (right,) = s.expr.ops, s.expr.comparators
        check = s.check or group_check
        left, right = self.eval(s.expr.left, s), self.eval(right, s)
        try:
            self.check_nonzero("left", left)
            self.check_nonzero("right", right)
            c = _OPS[type(op)](left, right)
        except _MATH_ERRORS as e:
            raise self.error(str(e), s) from None
        if isinstance(c, bool):  # == on a posynomial compares; only a monomial builds
            raise self.error("signomial equalities aren't supported", s)
        if not check:
            return c
        if c.oper == "=":
            raise self.error(f"{check} on an equality checks nothing", s)
        return (Tight if check == "tight" else Loose)([c])

    def node(self, cost=None):
        "This scope as a Model node, its children first."
        children = {name: child.node() for name, child in self.children.items()}
        groups = {label: g for label, g in self.groups.items() if g or label}
        kind = self.definition.kind
        return kind._node(self.path, groups, children, self.own, cost=cost)


class _Given:
    """Where a setting load's caller gave was written: no file, so its errors and
    the IR name the setting. A plain name is the problem's file's; file::Name is any
    loaded file's, by its key, so what a setting means depends on no import."""

    def __init__(self, module, files, key):
        self.module, self.files, self.name = module, files, f"settings[{key!r}]"

    def __getitem__(self, name):
        if name in _BUILTINS and name not in self.module.names:
            return _BUILTINS[name]
        return self.module.find(name, self.files)


def _given(module, settings, files):
    """Each setting as the line of the root model it stands for, and where it was
    given: a plain name is an argument to the root, a path is a Set line, and
    minimize or maximize is an objective.

    A value that is a model's key in the IR names that model. It is looked up
    whole, since a key holds a path, parts/tank::Welded, that GPM would divide.
    """
    out = []
    for key, value in settings.items():
        source, text = _Given(module, files, key), str(value)
        file, _, name = text.rpartition("::")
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
            s = replace(s, expr=ast.Name(id=text, ctx=ast.Load()))
        out.append((replace(s, line=None), source))
    return out


def _arguments(lines):
    """(args, at): what each setting gives the root model, read where it was
    given, and where that was."""
    args, at = {}, {}
    for s, source in lines:
        try:
            args[s.name] = _Eval(source).visit(s.expr)
        except _MATH_ERRORS as e:
            raise GPMError(str(e), source.name, s.line) from None
        at[s.name] = (source, s.line)
    return args, at


def _root(module, name, files):
    """The model to solve: the one named, or else the file's one model with an
    objective, its own or inherited."""
    if name is not None:
        try:
            return module.definition(name, files)
        except (ValueError, TypeError) as e:
            raise GPMError(str(e), module.name) from None
    found = [
        module.names[m.name]
        for m in module.file.models
        if any(isinstance(s, Objective) for s in module.names[m.name].body()[0])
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
    args, at = _arguments([g for g in given if isinstance(g[0], Assign)])
    root = _Scope(root_def, (), args, ({}, {}, {}), at)
    root.files.update((id(s), source) for s, source in given)
    root.check_args(root)
    sets = [s for s, _ in given if isinstance(s, Set)]
    for s in sets:  # the caller's are outermost, and the last setter wins
        root.chosen[_names(s.target)] = (root, s)
    objective = root.objective_line
    for s, _ in given:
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
    files are named relative to the loaded file's, and names and paths are the
    identity, so lines only say where each is written. The section holds:

    - files: every file read, the loaded file first
    - definitions, by "file::Model", as a setting names it, the file without
      .gpm: its file, lines, extends, description; names,
      each name it writes itself as [kind, line], a group's constraints as
      their refs name them; inputs of each computed value, paths from the
      model that writes it or a const's ref; and params, each model param's
      choices
    - consts, by ref, "file::name": [file, line]
    - settings, by the path each value or param choice sets: [file, line] of
      the one that won. They describe the files: a value changed after the
      load, by apply_subs or free, shows in substitutions and kind, not here

    A node adds definition, params (the model each model param chose), bindings
    (each use's variable ref, submodel path, or the written path of an
    expression) and array ([name, count], on each element).
    """

    def __init__(self, modules):
        self.modules = modules
        self.defs = [m.names[d.name] for m in modules for d in m.file.models]

    def file(self, module):
        "A file's name relative to the problem's, or <settings> for load's caller."
        return "<settings>" if isinstance(module, _Given) else module.name

    def key(self, definition):
        return f"{definition.module.key}::{definition.model.name}"

    def document(self, root):
        """(section, nodes): the gpm section, and each tree node's additions.

        It defines the root, the models it places, each of their model params'
        choices, and every model these extend."""
        nodes, reached = {}, []
        self.nodes(root, nodes, reached)
        for d in reached:  # grows as it goes
            more = [d.parent()] if d.model.extends else []
            for s in d.model.body:
                more += self.choices(d, s) if isinstance(s, Param) else []
            reached.extend(m for m in more if m not in reached)
        section = {
            "files": [self.file(m) for m in self.modules],
            "definitions": {
                self.key(d): self.definition(d) for d in self.defs if d in reached
            },
        }
        consts = {
            f"{m.key}::{c.name}": [self.file(m), c.line]
            for m in self.modules
            for c in m.file.consts
        }
        settings = {
            path: [self.file(m), line] for path, (m, line) in root.settings.items()
        }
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
        entry = {"file": self.file(d.module), "lines": [d.model.line, d.model.end]}
        if d.model.extends:
            entry["extends"] = self.key(d.parent())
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
        named = _named(d.body()[0])
        for s in d.model.body:
            if isinstance(s, Set | Objective):
                continue
            names[s.name] = [_written_kind(s, named), s.line]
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
        """A model param's choices, its default first: the default's extends family,
        every model below its topmost ancestor, that ancestor included. Empty for a
        param that isn't a model. A choice may still not build or solve; the build
        says why when it is chosen."""
        try:
            default = owner.module.definition(_text(param.default))
        except (ValueError, TypeError):  # a number
            return []
        top = _top(default)
        return [default, *(d for d in self.defs if d is not default and _top(d) is top)]


def _ancestors(d):
    "Each model d extends, nearest first."
    while d.model.extends:
        d = d.parent()
        yield d


def _top(d):
    "The topmost model d extends, or d itself: what names its extends family."
    *_, top = d, *_ancestors(d)
    return top


def _outside(value, default):
    "Why value can't fill a param whose default is default, or None."
    if not isinstance(default, _Def):
        number = isinstance(value, int | float)
        return None if number else "a param is a model or a number without units"
    if not isinstance(value, _Def):
        return f"{value} isn't a model"
    if _top(value) is not _top(default):
        return f"{value.model.name} isn't in {default.model.name}'s extends family"
    return None


_WRITTEN_KINDS = {
    Var: "free", Use: "use", Param: "param", Constraint: "constraint", Group: "group"
}  # fmt: skip


def _written_kind(s, named):
    "What s declares, as the IR names it: data has a value as written, free doesn't."
    if not isinstance(s, Assign):
        return _WRITTEN_KINDS[type(s)]
    if s.computed:
        return "computed"
    if _is_data(s.expr, named):
        return "data"
    return "submodel" if _places(s) else "expression"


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
        "A number numpy gives, a list's sum or element, is as good as one written."
        value = super().visit(node)
        return value.item() if isinstance(value, np.generic) else value

    def generic_visit(self, node):
        raise ValueError(f"{ast.unparse(node)} isn't a GPM expression")

    def visit_Constant(self, node):
        return node.value

    def visit_Quantity(self, node):
        "A gpkit constant, so gpkit does the arithmetic, units and all."
        value = self.visit(node.value)
        return value if node.units == "-" else value * units(node.units)

    def visit_Name(self, node):
        return self.names[node.id]

    def visit_Attribute(self, node):
        base = self.visit(node.value)
        if not isinstance(base, _Scope | _Array):
            raise TypeError(f"{ast.unparse(node.value)} has no parts")
        return base.part(node.attr)

    def visit_Subscript(self, node):
        return self.visit(node.value)[self.visit(node.slice)]

    def visit_Slice(self, node):
        parts = (node.lower, node.upper, node.step)
        return slice(*(None if p is None else self.visit(p) for p in parts))

    def visit_BinOp(self, node):
        op = _OPS.get(type(node.op))
        if op is None:
            raise ValueError("subtraction isn't GP-compatible")
        left, right = self.visit(node.left), self.visit(node.right)
        if op is operator.pow and any(_read_variables(right)):
            name = ast.unparse(node.right)
            raise ValueError(f"{name} is a variable: an exponent is a number or param")
        return op(left, right)

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        return -value if isinstance(node.op, ast.USub) else value

    def visit_List(self, node):
        return np.array([self.visit(e) for e in node.elts])

    def visit_Dict(self, node):
        shares = [self.visit(v) for v in node.values]
        if any(_read_variables(shares)):
            raise ValueError("a guess's shares are numbers or params, not variables")
        return dict(zip(map(self.visit, node.keys), shares))

    def visit_Call(self, node):
        name = getattr(node.func, "id", None)
        if name in FUNCTIONS:
            raise ValueError(f"{name} isn't GP-compatible")
        if name == "linspace" and len(node.args) == 3 and not node.keywords:
            args = [self.visit(a) for a in node.args]
            if not all(isinstance(a, int | float) for a in args):
                raise ValueError("linspace takes numbers: linspace(start, stop, N)")
            return np.linspace(*args)
        if name in ("sum", "guess") and len(node.args) == 1 and not node.keywords:
            arg = self.visit(node.args[0])
            return arg.sum() if name == "sum" else guess(arg)
        if name == "exp_guess" and len(node.args) == 2 and not node.keywords:
            return exp_guess(*(self.visit(a) for a in node.args))
        raise ValueError(f"{ast.unparse(node.func)} isn't a GPM function")


class _Number(_Eval):
    "Data's value: a number or a pint quantity, so that a zero keeps its units."

    def visit_Name(self, node):
        value = super().visit_Name(node)
        return math.pi if value is pi else value

    def visit_Quantity(self, node):
        value = self.visit(node.value)
        return value if node.units == "-" else ureg.Quantity(value, node.units)

    def visit_List(self, node):
        if any(isinstance(n, Quantity) for e in node.elts for n in ast.walk(e)):
            raise ValueError("a list's units follow it: [1, 2] [m]")
        return super().visit_List(node)


_TREE_OPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
}


def _ones(key):
    "A value in key's units and of its shape, for working out a formula's."
    ones = np.ones(key.shape if key.idx is None and key.shape else ())
    return ones if key.units is None else ones * key.units


class _Tree(_Eval):
    "A computed value's expression as a formula tree, recording the variables it reads."

    def __init__(self, names):
        super().__init__(names)
        self.inputs = {}  # by ref

    def leaf(self, node):
        "A name, path or quantity: what it reads as, by its tree."
        value = _Eval(self.names).visit(node)
        self.inputs.update(variables_of(value))
        tree = to_ast(value)
        if isinstance(tree, int | float):
            return ConstNode(tree)
        if not isinstance(tree, ASTNode):  # none, or a scope, model or array
            raise TypeError(f"{ast.unparse(node)} can't be read in a computed value")
        return tree

    visit_Name = visit_Attribute = visit_Quantity = leaf
    visit_List = visit_Dict = _Eval.generic_visit

    def visit_Constant(self, node):
        return ConstNode(node.value)

    def visit_Subscript(self, node):
        idx = _Eval(self.names).visit(node.slice)
        return ExprNode("index", (self.visit(node.value), idx))

    def visit_BinOp(self, node):
        children = (self.visit(node.left), self.visit(node.right))
        return ExprNode(_TREE_OPS[type(node.op)], children)

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        return ExprNode("neg", (value,)) if isinstance(node.op, ast.USub) else value

    def visit_Call(self, node):
        name = getattr(node.func, "id", None)
        if (name in FUNCTIONS or name == "sum") and len(node.args) == 1:
            return ExprNode(name, (self.visit(node.args[0]),))
        raise ValueError(
            f"{ast.unparse(node.func)} can't be called in a computed value"
        )
