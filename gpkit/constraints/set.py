"Implements ConstraintSet"

import numpy as np

from ..constraintkey import ConstraintKey
from ..display.naming import DisplayScope
from ..display.render import LATEX, TEXT, render
from ..display.spelling import ReprMixin
from ..nomials import NomialArray, Variable
from ..nomials.constraints import ArrayConstraint
from ..util.lineage import lineagestr, segment, segments
from ..varmap import EMPTY_VARSET, Substitutions, VarSet, is_veckey


def flatiter(iterable, yield_if_hasattr=None):
    "Yields contained constraints, optionally including constraintsets."
    if isinstance(iterable, dict):
        iterable = iterable.values()
    for constraint in iterable:
        if not hasattr(constraint, "__iter__") or (
            yield_if_hasattr and hasattr(constraint, yield_if_hasattr)
        ):
            yield constraint
        else:
            try:  # numpy array
                yield from constraint.flat
            except TypeError:  # ConstrainSet
                yield from constraint.flat(yield_if_hasattr)
            except AttributeError:  # probably a list or dict
                yield from flatiter(constraint, yield_if_hasattr)


def walk_owned(cset):
    """Yield (owner, constraint) for every written constraint, in canonical order.

    Ownership changes only at a model's _children; every other container is
    descended through, so what sits inside a wrapper or a list is owned by the
    model holding it.  A vector constraint is one written constraint, not a
    container: `solver_constraints` expands it into the relations it stands for.

    This is the one definition of constraint order.  The constraints keyed in
    to_ir(), model_tree's per-node lists and a report section's constraints are
    all this walk, so they cannot drift apart.
    """
    yield from _walk_owned(cset, cset)


def solver_constraints(constraint):
    "(idx, scalar constraint) for each relation a written one stands for."
    if isinstance(constraint, ArrayConstraint):
        return constraint.elements()
    return [(None, constraint)]


def _walk_owned(items, owner):
    "walk_owned's recursion: items belong to owner until a child model starts."
    children = getattr(owner, "_children", ())
    if isinstance(items, dict):
        items = items.values()
    for item in items:
        if any(item is child for child in children) and getattr(item, "lineage", None):
            yield from _walk_owned(item, item)
        elif not hasattr(item, "__iter__") or isinstance(item, ArrayConstraint):
            yield owner, item
        elif isinstance(item, np.ndarray):
            yield from _walk_owned(item.flat, owner)
        else:
            yield from _walk_owned(item, owner)


def written_keyed_constraints(cset):
    "Yield (owner, ConstraintKey, constraint) for every written constraint."
    for owner in _owners(cset):
        for _, pairs in own_keyed_constraints(owner):
            for key, c in pairs:
                yield owner, key, c


def keyed_constraints(cset):
    """Yield (ConstraintKey, constraint) for every relation the solver gets.

    A vector constraint's elements are keyed under it, so a solve's
    sensitivities -- one per relation -- name which element they belong to.
    """
    for _, key, c in written_keyed_constraints(cset):
        for idx, element in solver_constraints(c):
            yield (key if idx is None else key.element(idx)), element


def own_keyed_constraints(model):
    """Yield (group label, [(ConstraintKey, constraint), ...]) per group of model's own.

    One group labelled "" when the model declared no named ones.  A group given
    as a dict names each constraint by its key; otherwise each is named by its
    position.  The only place a constraint's key is formed, so the IR and the
    report cannot name one differently; a model names its own, with nothing
    threaded down the tree.  The constraints are as written: a vector
    constraint is one, keyed with its shape.
    """
    path = tuple(segments(model.lineage))
    groups = getattr(model, "cgroups", None)
    for label, items in (groups if groups is not None else {"": None}).items():
        prefix = (*path, label) if label else path
        if isinstance(items, dict):
            named = [
                (name, c)
                for name, item in items.items()
                for c in own_constraints(model, [item])
            ]
        else:
            named = list(enumerate(own_constraints(model, items)))
        yield (
            label,
            [(ConstraintKey(prefix, n, shape=_vector_shape(c)), c) for n, c in named],
        )


def shown_as(key, constraint) -> list:
    """(key, constraint) for each row a written constraint is shown as.

    Itself, unless it is a vector constraint with a side never written as one
    expression: then only its elements can be printed, so each is a row.
    """
    if isinstance(constraint, ArrayConstraint) and not constraint.written:
        return [(key.element(idx), c) for idx, c in constraint.elements()]
    return [(key, constraint)]


def _vector_shape(constraint) -> tuple:
    "A vector constraint's shape; () for a scalar one."
    if isinstance(constraint, ArrayConstraint):
        return constraint.constraints.shape
    return ()


def constraint_senss(cset, solution) -> dict:
    """{constraint: sensitivity} for cset's leaf constraints, joined by key.

    A solution names a constraint only by its ConstraintKey; the model is what
    says which constraint a key belongs to, so anything needing the constraint
    itself -- its text, its sides -- joins through here.  Constraints hash by
    identity, so two with the same math stay two.
    """
    senss = solution.sens.constraints_by_key
    return {c: senss[k] for k, c in keyed_constraints(cset) if k in senss}


def constraint_keys(cset) -> dict:
    "{constraint: ConstraintKey} for cset's leaf constraints."
    return {c: k for k, c in keyed_constraints(cset)}


def audit_solution(cset, solution):
    """Run every audit cset's constraint sets make of the solution.

    An audit checks the optimum against something its set states about it --
    that a constraint is active, that a dual vanishes, that no artificial bound
    binds -- and records what it finds in the solution's meta, naming each
    constraint by key.  Run from the root, which is the only place that can say
    how each constraint is keyed.
    """
    keys = constraint_keys(cset)
    for node in _walk_sets(cset):
        if hasattr(node, "audit"):
            node.audit(solution, keys)


def _walk_sets(items):
    "Every ConstraintSet within items, children before their parent."
    if isinstance(items, np.ndarray):
        items = items.flat
    for item in items.values() if isinstance(items, dict) else items:
        if hasattr(item, "__iter__"):
            yield from _walk_sets(item)
    if isinstance(items, ConstraintSet):
        yield items


def _owners(cset):
    "The models holding constraints, first appearance first."
    owners = []
    for owner, _ in walk_owned(cset):
        if not any(owner is seen for seen in owners):
            owners.append(owner)
    return owners


def own_constraints(model, items=None):
    """The written constraints model holds itself, in canonical order.

    Its child models' constraints are theirs, not its own.  Pass *items* to ask
    the same of one named group's contents rather than the whole model.  Costs
    a walk of model's own subtree, so asking it of every node in a tree is
    linear in constraints times depth, not in constraints times nodes.
    """
    if items is None:
        items = model
    return [c for who, c in _walk_owned(items, model) if who is model]


def constraint_varkeys(constraints) -> set:
    """VarKeys appearing in the given constraints.

    Includes variables declared in other models; subtract a model's
    own_varkeys to get only those.
    """
    vkeys: set = set()
    for c in constraints:
        for _, scalar in solver_constraints(c):
            if hasattr(scalar, "vks"):
                vkeys.update(scalar.vks)
    return vkeys


def fixed_values(cset) -> Substitutions:
    """What cset's problem fixes: each variable's declared value, unless freed,
    with cset's substitutions on top.

    The one place declared values are collected, so a declared value never
    replaces a substitution, whatever order the constraints came in. A value is
    not part of a key's identity, and a set keeps whichever equal copy it saw
    first, so every copy is read: one declaring a value beats one declaring
    none, and two declaring different values are refused.
    """
    subs = cset.substitutions
    copies = [*cset.vks, *getattr(getattr(cset, "cost", None), "vks", ())]
    for _, c in walk_owned(cset):
        for _, scalar in solver_constraints(c):
            copies.extend(getattr(scalar, "vks", ()))
    out = Substitutions()
    out.register_keys(cset.vks)
    for vk in copies:
        if vk.value is None or is_veckey(vk) or vk in subs.freed:
            continue
        if vk in out and out[vk] is not vk.value and out[vk] != vk.value:
            raise ValueError(
                f"{vk} is declared with two values, {out[vk]} and {vk.value}"
            )
        out.register_keys([vk])
        out[vk] = vk.value
    out.update(subs)
    return out


class ConstraintSet(list, ReprMixin):
    "Recursive container for ConstraintSets and Inequalities"

    own_varkeys, idxlookup = EMPTY_VARSET, {}
    _varkeys = None

    def __init__(self, constraints, substitutions=None, *, bonusvks=None):
        if isinstance(constraints, dict):
            keys, constraints = constraints.keys(), constraints.values()
            self.idxlookup = {k: i for i, k in enumerate(keys)}
        elif isinstance(constraints, ConstraintSet):
            constraints = [constraints]  # put it one level down
        list.__init__(self, constraints)
        self.vks = VarSet(self.own_varkeys)
        self.substitutions = Substitutions()
        self.substitutions.register_keys(self.vks)
        for i, constraint in enumerate(self):
            if hasattr(constraint, "vks"):
                self._update(constraint)
            elif not (
                hasattr(constraint, "as_hmapslt1") or hasattr(constraint, "as_gpconstr")
            ):
                try:
                    subconstraints = list(flatiter(constraint, "vks"))
                except (TypeError, AttributeError) as e:
                    raise badelement(self, i, constraint) from e
                for subconstraint in subconstraints:
                    if not hasattr(subconstraint, "vks"):
                        raise badelement(self, i, constraint)
                    self._update(subconstraint)
            elif isinstance(constraint, ConstraintSet):
                raise badelement(
                    self, i, constraint, " It had not yet been initialized!"
                )
        if bonusvks:
            self.vks.update(bonusvks)
        if substitutions:
            self.substitutions.merge(substitutions)
        # A substituted variable is a parameter of the problem whether or not a
        # constraint mentions it; setup() already keeps its own unused ones.
        self.vks.update(self.substitutions)

    def _update(self, constraint):
        "Update parameters with a given constraint"
        if getattr(constraint, "oper", None) == "=":
            for vk in constraint.vks:
                if vk.growth is not None:  # its total has no direction to grow
                    raise TypeError(
                        f"{vk} declares growth, so it can't be in an equality;"
                        f" bound it with {vk.name} >= ..."
                    )
        self.vks.update(constraint.vks)
        self.substitutions.register_keys(constraint.vks)
        if hasattr(constraint, "substitutions"):
            self.substitutions.merge(constraint.substitutions)

    def free(self, key):
        "Free a variable (or a vector's elements), whatever it was declared with"
        self.substitutions.free(key)

    def __getitem__(self, key):
        # Named constraint sets (created with a dict argument) use string keys
        # as integer-index aliases stored in idxlookup.  Resolve those first.
        if key in self.idxlookup:
            key = self.idxlookup[key]
        if isinstance(key, int):
            return list.__getitem__(self, key)
        if isinstance(key, str):
            raise TypeError(
                f"String subscript access model['{key}'] is not supported. "
                f"Use model.get_var('{key}') to look up a variable by name."
            )
        return self._choosevar(key, self.varkeys.keys(key))

    def _choosevar(self, key, variables):
        if not variables:
            raise KeyError(key)
        firstvar, *othervars = variables
        veckey = firstvar.key.veckey
        if veckey is None or any(v.key.veckey != veckey for v in othervars):
            if not othervars:
                return Variable(firstvar)
            # prefer this model's own variables over submodel variables
            own = [v for v in variables if v in self.own_varkeys]
            if len(own) == 1:
                return Variable(own[0])
            raise ValueError(
                f"multiple variables are called '{key}'; show them"
                f" with `.varkeys.by_name({str(key)!r})`"
            )

        arr = NomialArray(np.full(veckey.shape, np.nan, dtype="object"))
        for v in variables:
            arr[v.key.idx] = Variable(v)
        arr.key = veckey
        return arr

    @property
    def varkeys(self):
        "The NomialData's varkeys, created when necessary for a substitution."
        if self._varkeys is None:
            self._varkeys = VarSet(self.vks)
        return self._varkeys

    def problem_varkeys(self):
        """VarKeys appearing in at least one constraint in this subtree.

        CostedConstraintSet also includes the cost's varkeys.
        """
        return constraint_varkeys(self.flat())

    flat = flatiter

    def as_hmapslt1(self, subs, _seen=None):
        "Yields hmaps<=1 from self.flat(), checking for duplicate constraints"
        if _seen is None:
            _seen = set()
        for c in flatiter(self, yield_if_hasattr="as_hmapslt1"):
            c_id = id(c)
            if c_id in _seen:
                lineage = getattr(c, "lineage", None)
                raise ValueError(
                    f"Duplicate constraint detected: {c}\n"
                    f"  Lineage: {lineage}\n"
                    "This constraint object appears multiple times in the "
                    "model tree. Each constraint should be included exactly "
                    "once. Check that submodel setup() methods don't return "
                    "shared components that are already included by a parent."
                )
            _seen.add(c_id)
            if isinstance(c, ConstraintSet):
                yield from c.as_hmapslt1(subs, _seen)
            else:
                yield from c.as_hmapslt1(subs)

    def process_result(self, result):
        """Does arbitrary computation / manipulation of a program's result

        There's no guarantee what order different constraints will process
        results in, so any changes made to the program's result should be
        careful not to step on other constraint's toes.

        Potential Uses
        --------------
          - check that an inequality was tight
          - add values computed from solved variables

        """
        for constraint in self.flat(yield_if_hasattr="process_result"):
            if hasattr(constraint, "process_result"):
                constraint.process_result(result)

    def __repr__(self):
        "Returns namespaced string."
        if not self:
            return f"<gpkit.{self.__class__.__name__} object>"
        return (
            f"<gpkit.{self.__class__.__name__} object containing "
            f"{len(self)} top-level constraint(s) and "
            f"{len(self.varkeys)} variable(s)>"
        )

    def _root_scope(self, excluded):
        """The scope a whole printout names variables in, marked as begun.

        Bare flags get the shortest unambiguous name for each of this set's
        variables; a caller's own scope is kept.
        """
        if not isinstance(excluded, DisplayScope):
            excluded = DisplayScope(shown=self.varkeys, excluded=excluded)
        return excluded.also_excluding("root")

    def lines_without(self, excluded):
        "Lines representation of a ConstraintSet."
        root, rootlines = "root" not in excluded, []
        if root:
            excluded = self._root_scope(excluded)
            if hasattr(self, "_rootlines"):
                rootlines = self._rootlines(excluded)
        lines = recursively_line(self, excluded)
        indent = " " if root or getattr(self, "lineage", None) else ""
        return rootlines + [(indent + line).rstrip() for line in lines]

    def str_without(self, excluded=("units",)):
        "String representation of a ConstraintSet."
        return "\n".join(self.lines_without(excluded))

    def latex(self, excluded=("units",)):
        "LaTeX representation of a ConstraintSet."
        lines = []
        root = "root" not in excluded
        if root:
            excluded = self._root_scope(excluded)
            lines.append("\\begin{array}{ll} \\text{}")
            if hasattr(self, "_rootlatex"):
                lines.append(self._rootlatex(excluded))
        for constraint in self:
            if isinstance(constraint, ConstraintSet):
                cstr = constraint.latex(excluded)
            else:
                cstr = render(constraint, LATEX, excluded)
            if cstr[:6] != "    & ":  # require indentation
                cstr = "    & " + cstr + " \\\\"
            lines.append(cstr)
        if root:
            lines.append("\\end{array}")
        return "\n".join(lines)


def build_model_tree(model, additions=None):
    """Build model_tree structure from a Model's explicit _children graph.

    Uses model._children (populated during __init__) as the authoritative
    source for child detection.  Each node lists the refs of the constraints
    it wrote, in written order: identity is the ref, as it is for variables,
    and the order is only how they were written down.

    Parameters
    ----------
    model : ConstraintSet
        The top-level constraint set (typically a Model).
    additions : dict, optional
        Fields to add to each node, by instance_id: what GPM wrote it from.

    Returns
    -------
    dict
        model_tree with class, instance_id, variables, constraints, and
        children for each model node.
    """
    written: dict = {}  # id(owner) -> refs; ids because Models are unhashable
    for owner, key, _ in written_keyed_constraints(model):
        written.setdefault(id(owner), []).append(key.ref)
    all_claimed_vars = set()  # vars claimed by any node

    def _walk(cset):
        "Build tree node for a model/sub-model ConstraintSet."
        # e.g. "Aircraft.Wing" — same format as sol.sens.models keys
        instance_id = lineagestr(getattr(cset, "lineage", None) or ())

        # own_varkeys holds only the keys setup() made, so a vectorized model's
        # elements are there but their parent is not; declaring the elements
        # declares the vector.
        own = cset.own_varkeys
        owned_vars = sorted(vk.ref for vk in set(own) | own.vector_parents())
        all_claimed_vars.update(owned_vars)

        return {
            "class": type(cset).__name__,
            "instance_id": instance_id,
            **(additions or {}).get(instance_id, {}),
            "variables": owned_vars,
            "constraints": written.get(id(cset), []),
            "children": [_walk(child) for child in getattr(cset, "_children", ())],
        }

    tree = _walk(model)

    # Assign unclaimed variables to the root node (handles flat models
    # without setup() where own_varkeys is empty)
    all_keys = set(model.vks) | model.vks.vector_parents()
    unclaimed = sorted(vk.ref for vk in all_keys if vk.ref not in all_claimed_vars)
    if unclaimed:
        tree["variables"] = sorted(set(tree["variables"]) | set(unclaimed))

    return tree


def recursively_line(iterable, excluded):
    "Generates lines in a recursive tree-like fashion, the better to indent."
    named_constraints = {}
    if isinstance(iterable, dict):
        keys, iterable = iterable.keys(), iterable.values()
        named_constraints = dict(enumerate(keys))
    elif hasattr(iterable, "idxlookup"):
        named_constraints = {i: k for k, i in iterable.idxlookup.items()}
    lines = []
    for i, constraint in enumerate(iterable):
        if isinstance(constraint, ArrayConstraint):
            # one line as written, or a line per element if it never was
            rows = [constraint] if constraint.written else constraint.constraints.flat
            clines = [render(row, TEXT, excluded) for row in rows]
        elif hasattr(constraint, "lines_without"):
            clines = constraint.lines_without(excluded)
        elif not hasattr(constraint, "__iter__"):
            clines = render(constraint, TEXT, excluded).split("\n")
        elif iterable is constraint:
            clines = ["(constraint contained itself)"]
        else:
            clines = recursively_line(constraint, excluded)
        if getattr(constraint, "lineage", None) and isinstance(
            constraint, ConstraintSet
        ):
            if not any(clines):
                clines = [" " + "(no constraints)"]  # named model indent
            if lines:
                lines.append("")
            lines.append(segment(constraint.lineage[-1]))
        elif "constraint names" not in excluded and i in named_constraints:
            lines.append(f'"{named_constraints[i]}":')
            clines = ["  " + line for line in clines]  # named constraint indent
        lines.extend(clines)
    return lines


def badelement(cns, i, constraint, cause=""):
    "Identify the bad element and raise a ValueError"
    cause = (
        cause
        if not isinstance(constraint, bool)
        else (" Did the constraint list contain an accidental equality?")
    )
    if len(cns) == 1:
        loc = "the only constraint"
    elif i == 0:
        loc = f"at the start, before {cns[i + 1]}"
    elif i == len(cns) - 1:
        loc = f"at the end, after {cns[i - 1]}"
    else:
        loc = f"between {cns[i - 1]} and {cns[i + 1]}"
    return ValueError(
        f"Invalid ConstraintSet element '{constraint!r}' "
        f"{type(constraint)} was {loc}.{cause}"
    )
