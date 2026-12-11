"""GPM definitions to a gpkit Model.

Building runs in two phases.  First each placed submodel gets a scope: its path
and a namespace that resolves each name the first time something reads it, so
declarations are order-independent.  Then each scope becomes a Model node,
leaves first, named by its path; the scopes are discarded.
"""

import ast
import operator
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
from ..model import Model
from ..nomials import ArrayVariable, NomialArray, Variable, guess
from ..units import DimensionalityError, units
from .parse import (
    Assign,
    Constraint,
    GPMError,
    Group,
    ModelDef,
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
_CALLS = {"linspace", "sum", "guess", *FUNCTIONS}  # built-in; any other call places
_LATER = "isn't supported yet"


def load(path, problem=None) -> Model:
    """The Model a GPM file's problem describes, ready to solve.

    problem names the problem's root model, when the file has more than one.
    """
    module = _Module(Path(path), {}, {})
    found = [p for p in module.file.problems if problem in (None, p.model)]
    if len(found) != 1:
        which = "problem" if problem is None else f"problem {problem}"
        raise GPMError(f"expected one {which}, found {len(found)}", str(path))
    return _problem(module, found[0])


class _Def:
    "A model definition, with the file whose names its body reads."

    def __init__(self, model, module):
        self.model, self.module = model, module
        doc = {"__doc__": model.description}
        self.kind = type(model.name, (Model,), doc) if model.name else Model


class _Module:
    "One file's names: its models, consts and imports."

    def __init__(self, path, loaded, consts):
        loaded[path.resolve()] = self
        self.path, self.file = path, parse(path.read_text(), str(path))
        self.names, self.consts = {}, consts  # every file's, by name: a const's ref
        for imp in self.file.imports:
            target = path.parent / imp.path
            module = loaded.get(target.resolve()) or _Module(target, loaded, consts)
            self.claim({imp.alias: module} if imp.alias else module.names, imp.line)
        self.claim({m.name: _Def(m, self) for m in self.file.models})
        self.claim({c.name: c for c in self.file.consts})

    def claim(self, names, line=None):
        for name, value in names.items():
            if self.names.get(name, value) is not value:
                raise GPMError(f"{name} is defined twice", str(self.path), line)
            self.names[name] = value

    def __getitem__(self, name):
        "A name this file defines or imports, then a built-in."
        value = self.names.get(name, _BUILTINS.get(name))
        if value is None:
            raise ValueError(f"{name} isn't defined")
        if isinstance(value, Assign):  # a const: a variable owned by no model
            statement, variable = self.consts.get(name, (value, None))
            if statement is not value:
                raise ValueError(f"const {name} is defined in two files")
            if variable is None:
                if not isinstance(value.expr, ast.Constant | Quantity):
                    raise ValueError(f"const {name} is a number, with its units")
                magnitude, units = _literal(value.expr)
                variable = Variable(name, units, value.description, value=magnitude)
                self.consts[name] = value, variable
            return variable
        return value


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
    body = definition.model.body
    declared = (s for s in body if getattr(s, "name", None) == name)
    shape = getattr(next(declared, None), "shape", None)
    if shape is None:
        return 0
    return len(shape.elts) if isinstance(shape, ast.Tuple) else 1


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


def _literal(node):
    "(magnitude, units) of a number or a quantity, as written."
    if isinstance(node, Quantity):
        return _Eval(None).visit(node.value), node.units
    return node.value, None


class _Scope:
    "A placed submodel while it is built: its path and lazily resolved names."

    def __init__(self, definition, path, args, shared):
        """shared is (values, chosen), one of each for the whole problem: values set
        from above, by key, and each Set line by the full path it targets."""
        self.definition, self.path, self.args = definition, path, args
        self.module, self.shared = definition.module, shared
        self.values, self.chosen = shared
        self.statements, self.children, self.resolved, self.own = {}, {}, {}, []
        self.resolving, self.computed_inputs = [], []
        if definition.model.extends:
            raise self.error(f"extends {_LATER}", definition.model)
        for s in definition.model.body:
            if isinstance(s, Set):  # the outermost setter wins: it is created first
                self.chosen.setdefault((*path, *_names(s.target)), (self, s))
                continue
            if s.name in self.statements:
                raise self.error(f"{s.name} is declared twice", s)
            self.statements[s.name] = s

    def check_args(self, args, placer, s):
        "Each argument names something here a value can be given to, or placer errs at s."
        for name in args:
            if not isinstance(self.statements.get(name), Var | Use | Param | Assign):
                model = self.definition.model.name
                raise placer.error(f"{model} has no {name} to set", s)

    def error(self, message, s):
        "An error at statement s, naming its line and this scope's path."
        where = f" (in {'.'.join(self.path)})" if self.path else ""
        return GPMError(message + where, str(self.module.path), s.line)

    def part(self, name):
        "A name declared in this scope, read through a path: pipe.D."
        if name not in self.statements:
            raise ValueError(f"{'.'.join(self.path)} has no {name}")
        return self[name]

    def __getitem__(self, name):
        "What name means here, resolving it the first time it is read."
        if name in self.resolved:
            return self.resolved[name]
        statement = self.statements.get(name)
        if statement is None:
            return self.module[name]
        if name in self.resolving:
            chain = " -> ".join([*self.resolving[self.resolving.index(name) :], name])
            raise self.error(f"{name} depends on itself: {chain}", statement)
        self.resolving.append(name)
        try:
            self.resolved[name] = self.resolve(statement)
        finally:
            self.resolving.pop()
        return self.resolved[name]

    def resolve(self, s):
        "The value a declaration gives its name."
        if isinstance(s, Constraint | Group):
            raise self.error(f"{s.name} is a constraint, not a value", s)
        if isinstance(s, Param):
            setter = self.chosen.get((*self.path, s.name))
            if setter is not None:  # chosen by path from above
                scope, chosen = setter
                return scope.eval(chosen.expr, chosen)
            if s.name in self.args:
                return self.args[s.name]
            return self.eval(s.default, s)
        if isinstance(s, Var) or (isinstance(s, Use) and not self.path):
            if s.units is None:
                raise self.error("a given submodel can't be a problem's root", s)
            shape = None if s.shape is None else self.eval(s.shape, s)
            return self.variable(s, s.units, shape, None)
        if isinstance(s, Use):
            if s.name not in self.args:
                raise self.error(f"uses {s.name} is never bound", s)
            value = self.args[s.name]
            if s.units is not None:  # a variable use, whose shape is declared
                shape = () if s.shape is None else self.eval(s.shape, s)
                shape = (shape,) if isinstance(shape, int) else tuple(shape)
                if np.shape(value) != shape:
                    raise self.error(
                        f"uses {s.name} has shape {shape},"
                        f" but is bound to shape {np.shape(value)}",
                        s,
                    )
            return value
        return self.assigned(s)

    def assigned(self, s):
        "name = expr: a submodel, a literal's variable, a named expression or computed."
        if s.computed:
            return self.computed(s)
        if (
            isinstance(s.expr, ast.Call)
            and getattr(s.expr.func, "id", None) not in _CALLS
        ):
            func = self.eval(s.expr.func, s)
            if isinstance(func, _Def):
                return self.place(s, func)
        if s.count is not None:
            raise self.error("an array places a model: name[N] = Model(...)", s)
        if isinstance(s.expr, ast.Constant | Quantity):
            magnitude, units = _literal(s.expr)
            return self.variable(s, units, None, magnitude)
        if s.name in self.args:
            raise self.error(f"{s.name} is an expression: set its inputs", s)
        return self.eval(s.expr, s)

    def computed(self, s):
        "computed name = expr: a variable whose Formula is evaluated before each solve."
        tree = _Tree(self)
        try:
            formula = Formula(tree.visit(s.expr))
            with np.errstate(all="ignore"):  # its units and shape, from inputs of 1
                probe = evaluate(formula.ast, lambda ref: _ones(tree.inputs[ref]))
        except (DimensionalityError, TypeError, ValueError) as e:
            raise self.error(str(e), s) from None
        self.computed_inputs.append((s, tree.inputs.values()))
        units = f"{probe.units:~}" if hasattr(probe, "units") else None
        return self.variable(s, units, np.shape(probe) or None, formula)

    def check_inputs(self):
        "Every computed value's inputs are fixed, here and below, once all are set."
        for s, inputs in self.computed_inputs:
            for key in inputs:
                if key.value is None and key not in self.values:
                    raise self.error(
                        f"{s.name} is computed from {key.name}, which isn't fixed", s
                    )
        for child in self.children.values():
            child.check_inputs()

    def variable(self, s, units, shape, value):
        "A variable this scope owns; an argument sets its value."
        units = None if units in ("", "-") else units
        kw = {"lineage": self.path, "value": value}
        if shape is None:
            v = Variable(s.name, units, s.description, **kw)
            self.own.append(v.key)
        else:
            v = ArrayVariable(shape, s.name, units, s.description, **kw)
            self.own.extend(e.key for e in np.ravel(v))
        if s.name in self.args:
            self.set(v, self.args[s.name], s)
        return v

    def apply(self, s):
        "A Set line's value, on a variable; a param it names was chosen as it resolved."
        if isinstance(s.target, ast.Attribute):
            owner = self.eval(s.target.value, s)
            statements = owner.statements if isinstance(owner, _Scope) else {}
            if isinstance(statements.get(s.target.attr), Param):
                return
        self.set(self.eval(s.target, s), self.eval(s.expr, s), s)

    def set(self, target, value, s):
        "A value set from above on one of the problem's variables, at statement s."
        if not hasattr(target, "key"):
            raise self.error("a value is set only on a variable", s)
        if isinstance(target.key.value, Formula):
            raise self.error(f"{target.key.name} is computed: set its inputs", s)
        if getattr(value, "vks", None) or isinstance(value, _Scope | _Def | _Module):
            raise self.error(f"{target.key.name} takes a fixed value, not {value}", s)
        self.values[target.key] = getattr(value, "value", value)

    def place(self, s, definition):
        """A submodel this scope places, or an array of them, its arguments read here.

        An argument to an array broadcasts over it as numpy does, the array's axis
        first: one with an axis more than its declaration has a value per element.
        """
        if s.expr.args:
            raise self.error("arguments to a submodel are named: Model(x = ...)", s)
        args = {kw.arg: self.eval(kw.value, s) for kw in s.expr.keywords}
        if s.count is None:
            return self.child(s.name, definition, args, s)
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
        return _Array(
            [
                self.child(
                    f"{s.name}[{i}]",
                    definition,
                    {k: v[i] if k in each else v for k, v in args.items()},
                    s,
                )
                for i in range(n)
            ]
        )

    def child(self, name, definition, args, s):
        "One submodel placed here, under name, by statement s."
        child = _Scope(definition, (*self.path, name), args, self.shared)
        child.check_args(args, self, s)
        self.children[name] = child
        return child

    def eval(self, node, s):
        "node's value, read in this scope, for statement s."
        try:
            return _Eval(self).visit(node)
        except (DimensionalityError, TypeError, ValueError) as e:
            raise self.error(str(e), s) from None

    def finish(self):
        "Resolve every name here and below, then read the constraints and values."
        for name, s in self.statements.items():
            if not isinstance(s, Constraint | Group):
                _ = self[name]
        self.groups = {"": {}}
        for s in self.statements.values():
            if isinstance(s, Constraint):
                self.groups[""][s.name] = self.constraint(s)
            elif isinstance(s, Group):
                self.groups[s.name] = {
                    m.name: self.constraint(m, s.check) for m in s.members
                }
        for s in self.definition.model.body:
            if isinstance(s, Set):
                self.apply(s)
        for child in self.children.values():
            child.finish()

    def constraint(self, s, group_check=None):
        "A constraint, wrapped in what its check, or its group's, says it should be."
        if s.override:
            raise self.error(f"override {_LATER}", s)
        if s.check and group_check and s.check != group_check:
            raise self.error("a constraint is tight or loose, not both", s)
        check, c = s.check or group_check, self.eval(s.expr, s)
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


def _problem(module, pdef):
    """The root model, the problem's objective, and every value set from above.

    A problem with no root model is the root itself, as atop a component and
    performance split: its body declares what a model's would.
    """
    if pdef.model is None:
        body = tuple(s for s in pdef.body if not isinstance(s, Objective | Set))
        root_def, args = _Def(ModelDef("", None, body, line=pdef.line), module), {}
    else:
        root_def = module[pdef.model]
        if not isinstance(root_def, _Def):
            raise GPMError(f"{pdef.model} isn't a model", str(module.path), pdef.line)
        try:
            args = {
                s.name: _Eval(module).visit(s.expr)
                for s in pdef.body
                if isinstance(s, Assign)
            }
        except (DimensionalityError, TypeError, ValueError) as e:
            raise GPMError(str(e), str(module.path), pdef.line) from None
    root = _Scope(root_def, (), args, ({}, {}))
    root.check_args(args, root, pdef)
    for s in pdef.body:
        if isinstance(s, Set):  # the problem is outermost of all
            root.chosen[_names(s.target)] = (root, s)
        elif pdef.model and not isinstance(s, Assign | Objective):
            raise root.error(f"{type(s).__name__.lower()} {_LATER}", s)
    objectives = [s for s in pdef.body if isinstance(s, Objective)]
    if len(objectives) != 1:
        raise root.error("a problem has one minimize or maximize", pdef)
    root.finish()
    for key in root.own:
        if key.name in module.consts:
            s = root.statements[key.name]
            raise root.error(f"{key.name} is both a const and a root variable", s)
    for s in pdef.body:
        if isinstance(s, Set):
            root.apply(s)
    root.check_inputs()
    (objective,) = objectives
    cost = root.eval(objective.expr, objective)
    model = root.node(cost=cost if objective.sense == "minimize" else 1 / cost)
    model.substitutions.update(root.values)
    return model


class _Eval(ast.NodeVisitor):
    "An expression's value: a number, quantity, gpkit expression, scope or model."

    def __init__(self, names):
        self.names = names

    def generic_visit(self, node):
        raise ValueError(f"{type(node).__name__} {_LATER} here")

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
        if isinstance(base, _Scope | _Array):
            return base.part(node.attr)
        if not isinstance(base, _Module):
            raise TypeError(f"{ast.unparse(node.value)} has no parts")
        return base[node.attr]

    def visit_Subscript(self, node):
        return self.visit(node.value)[self.visit(node.slice)]

    def visit_Slice(self, node):
        parts = (node.lower, node.upper, node.step)
        return slice(*(None if p is None else self.visit(p) for p in parts))

    def visit_BinOp(self, node):
        op = _OPS.get(type(node.op))
        if op is None:
            raise ValueError("subtraction isn't GP-compatible")
        return op(self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node):
        value = self.visit(node.operand)
        return -value if isinstance(node.op, ast.USub) else value

    def visit_List(self, node):
        return np.array([self.visit(e) for e in node.elts])

    def visit_Dict(self, node):
        return {self.visit(k): self.visit(v) for k, v in zip(node.keys, node.values)}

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
        raise ValueError(f"calling {ast.unparse(node.func)} {_LATER} here")

    def visit_Compare(self, node):
        (op,), (right,) = node.ops, node.comparators
        return _OPS[type(op)](self.visit(node.left), self.visit(right))


_TREE_OPS = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
    ast.Pow: "pow",
}


def _ones(key):
    "A value in key's units and of its shape, for working out a formula's."
    return np.ones(key.shape if key.idx is None and key.shape else ()) * key.units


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
    visit_List = visit_Dict = visit_Compare = _Eval.generic_visit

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
