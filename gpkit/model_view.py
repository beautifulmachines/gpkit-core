"""A view of the model tree: what each model holds, as a reader sees it.

model_view(model, solution=None) builds one ModelView per model in the tree:
its description, objective, free and fixed variable rows, and constraint
groups, with values and sensitivities when a solution is given.  Every output
format renders from it -- the report documents in display.report, and the dict
consumers read.
"""

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .ast_nodes import Formula, varnodes
from .constraints.set import (
    constraint_varkeys,
    fixed_values,
    own_keyed_constraints,
    shown_as,
    solver_constraints,
)
from .display import DisplayScope
from .display.render import LATEX, TEXT, names_of, render, render_ast
from .display.spelling import unitstr
from .nomials.constraints import ArrayConstraint
from .util.small_classes import Quantity
from .varinfo import VarInfo, VarKind, classifier
from .varmap import VarSet


@dataclass
class VarEntry:
    """A variable row in a model's view.

    `key` names the variable -- the veckey for a vector -- and is what joins a
    row to a solution or to to_ir()'s variables. Two rows may share one, where a
    section has two names for a variable. It is None for a use or named
    expression that isn't one variable, whose `formula` says what it is. The rest
    are renderings of it against this view's DisplayScope, display-layer fields
    that #366 may move out; prefer `key` over `name` for anything but display.
    """

    key: "VarKey | None"  # noqa: F821
    name: str  # display name, relative to this section's scope
    latex: str  # LaTeX rendering (from DisplayScope.latex)
    value: Any  # float | ndarray | None — never a pint Quantity
    sensitivity: float | None  # shadow price from solution, or None
    units: str  # unit string
    label: str  # human label (from VarKey.label or "")
    source: str = ""  # the model owning a foreign variable, or what a use is bound to
    formula: dict | None = None  # a computed value or expression's {"str", "latex"}

    def to_dict(self) -> dict:
        """JSON-serializable dict."""
        out = {
            "ref": self.key.ref if self.key else None,
            "name": self.name,
            "latex": self.latex,
            "value": _serialize_value(self.value),
            "sensitivity": self.sensitivity,
            "units": self.units,
            "label": self.label,
            "source": self.source,
        }
        if self.formula is not None:
            out["formula"] = self.formula
        return out


@dataclass
class CGroup:
    """A named constraint group within a model's view.

    keys name each constraint the way to_ir() and a solve's per-constraint
    sensitivities name it, so a consumer can join the three -- and the way a
    second build of the same model will name it, so two solves can be compared.
    """

    label: str  # "" for unnamed groups
    constraints: list  # constraint objects in the section's names, for render()
    keys: list  # one ConstraintKey per constraint, same order
    expanded: list = None  # the problem's own constraints, if not those

    def __post_init__(self):
        self.expanded = self.constraints if self.expanded is None else self.expanded


@dataclass
class ModelView:
    """One model in the tree, as a reader sees it; children are its submodels'.

    scope names variables the way this section shows them: anchored at the
    model, resolved against the variables the section displays. It is a
    rendering concern, not semantic data, and is excluded from to_dict().
    """

    title: str
    description: str
    assumptions: list  # list of str
    free_variables: list  # list of VarEntry — optimized by the solver
    fixed_variables: list  # list of VarEntry — prescribed constants
    constraint_groups: list  # list of CGroup
    lineage_path: str = ""  # dotted path e.g. "Aircraft.Wing"
    is_anonymous: bool = False  # True for bare Model(...) instances (no subclass name)
    children: list = field(default_factory=list)  # list of ModelView
    scope: DisplayScope = field(default_factory=DisplayScope)  # NOT in to_dict
    expanded_scope: DisplayScope = field(default_factory=DisplayScope)  # likewise
    references: list = field(default_factory=list)  # list of str
    preamble: str = ""  # this model's own report_preamble(), rendered per section
    objective_str: str = ""  # text representation of cost expression; "" if constant
    objective_latex: str = ""  # LaTeX representation of cost expression
    objective_label: str = ""  # variable label when expr is a single variable; else ""
    objective_value: float | None = None  # magnitude of attained cost; None if unsolved
    objective_units: str = ""  # unit string for the cost expression
    objective_direction: str = "minimize"  # "minimize" or "maximize"

    def _render_constraint_groups(self) -> list:
        """Render constraint groups the same way the text path does."""
        return [
            {
                "label": cg.label,
                "constraints": [
                    {
                        **_forms(shown, self.scope),
                        "expanded": _forms(c, self.expanded_scope),
                        **_constraint_ids(c, key),
                    }
                    for shown, c, key in zip(
                        cg.constraints, cg.expanded, cg.keys, strict=True
                    )
                ],
            }
            for cg in self.constraint_groups
        ]

    def to_dict(self) -> dict:
        """JSON-serializable dict (for format='dict' and future API)."""
        return {
            "title": self.title,
            "lineage_path": self.lineage_path,
            "objective_direction": self.objective_direction,
            "objective_label": self.objective_label,
            "is_anonymous": self.is_anonymous,
            "description": self.description,
            "assumptions": list(self.assumptions),
            "references": list(self.references),
            "preamble": self.preamble,
            "objective_str": self.objective_str,
            "objective_latex": self.objective_latex,
            "objective_value": self.objective_value,
            "objective_units": self.objective_units,
            "free_variables": [v.to_dict() for v in self.free_variables],
            "fixed_variables": [v.to_dict() for v in self.fixed_variables],
            "constraint_groups": self._render_constraint_groups(),
            "children": [c.to_dict() for c in self.children],
        }


# ── Value helpers ─────────────────────────────────────────────────────────────


def _serialize_value(val: Any) -> Any:
    """Make a value JSON-serializable.

    val must be a plain float, numpy array, or None — not a pint Quantity.
    """
    if val is None:
        return None
    if isinstance(val, Quantity):
        raise TypeError(
            f"_serialize_value received a pint Quantity ({val!r}); "
            "VarEntry.value must be a plain numeric"
        )
    try:
        return float(val)
    except (TypeError, ValueError):
        return str(val)


# ── Constraint rendering ──────────────────────────────────────────────────────


def _forms(obj, scope) -> dict:
    "obj as text and LaTeX, its variables named from one scope so the two agree."
    scope = scope.also_excluding("units")
    return {"str": render(obj, TEXT, scope), "latex": render(obj, LATEX, scope)}


def _constraint_ids(c, key) -> dict:
    """What identifies a constraint.

    key and type are what to_ir() records for the
    same constraint, so a consumer reads one name and one vocabulary from both.
    A vector constraint also names its elements, which are what a solution
    keys its sensitivities by.
    """
    out = {"key": key.ref, "type": type(c).__name__}
    if isinstance(c, ArrayConstraint):
        out["element_keys"] = [key.element(idx).ref for idx, _ in solver_constraints(c)]
    return out


# ── Core builder helpers ──────────────────────────────────────────────────────


def _entry_datum(values):
    "One VarInfo column as a VarEntry field: a scalar, an array, or None."
    if len(values) == 1:
        return values[0]
    if all(v is None for v in values):
        return None
    return np.array([np.nan if v is None else v for v in values])


def _formula_read(info, fixed, written):
    """(tree, {ref: key it reads}) for a computed variable's formula, or (None, {}).

    It is shown only while the problem computes the variable, not once a value is
    given or it is freed: as written, if the section's source wrote it, or else as
    evaluated, from fixed, which holds every value a formula reads.
    """
    formula = info.key.value
    if set(info.kinds) != {VarKind.COMPUTED} or not isinstance(formula, Formula):
        return None, {}
    if info.key in written:
        return written[info.key]
    refs = {node.ref for node in varnodes(formula.ast)}
    return formula.ast, {ref: fixed.varset.resolve(ref) for ref in refs}


def _formula(info, fixed, scope, written):
    """A computed variable's formula as str and latex, or None for any other. Its
    inputs are named from scope, as a constraint's are."""
    tree, variables = _formula_read(info, fixed, written)
    if tree is None:
        return None
    scope = scope.also_excluding("units")
    return {
        "str": render_ast(tree, TEXT, names_of(variables, TEXT, scope)),
        "latex": render_ast(tree, LATEX, names_of(variables, LATEX, scope)),
    }


def _make_var_entry(info, scope, fixed, names, written) -> VarEntry:
    """Render a VarInfo against scope, keeping the key it was built from.

    names maps a variable to the key of the section's own name for it, if it has
    one; the source is then the variable's full name. Otherwise it annotates
    exactly what the scope could not locate by name -- the same keys legend()
    covers. A variable at or below this model shows its path already, so a source
    column would only repeat it.
    """
    key, named = info.key, names.get(info.key, info.key)
    if key in names:
        source = DisplayScope(excluded={"vec"}).text(key)  # x, not x[:]
    else:
        source = "" if scope.owns(key) else key.lineagestr()
    return VarEntry(
        key=key,
        name=scope.text(named),
        latex=scope.latex(named),
        value=_entry_datum(info.values),
        sensitivity=_entry_datum(info.sensitivities),
        units=unitstr(key) or "-",
        label=named.label or key.label or "",
        source=source,
        formula=_formula(info, fixed, scope, written),
    )


def _nomial_value(nomial, values):
    """nomial's magnitude in its own units, or None if it has none: a variable in it
    has no value, or it divides by a zero."""
    if any(values[vk] is None for vk in nomial.vks):
        return None
    try:
        return sum(
            c * math.prod(values[vk] ** x for vk, x in exp.items())
            for exp, c in nomial.hmap.items()
        )
    except ZeroDivisionError:
        return None


def _expression_entry(local, classify, scope):
    """(entry, whether it is free) for a use or named expression that isn't one
    variable: it shows its formula, and has no sensitivity."""
    stand_in, value, formula = local
    elements = np.ravel(value)
    infos = classify(VarSet(vk for el in elements for vk in el.vks))
    values = {vk: v for info in infos for vk, v in zip(info.vks, info.values)}
    entry = VarEntry(
        key=None,
        name=scope.text(stand_in.key),
        latex=scope.latex(stand_in.key),
        value=_entry_datum([_nomial_value(el, values) for el in elements]),
        sensitivity=None,
        units=unitstr(stand_in.key) or "-",
        label=stand_in.key.label or "",
        formula=_forms(formula, scope),
    )
    return entry, any(VarKind.FREE in info.kinds for info in infos)


def _build_split_var_entries(
    model, fixed, classify, scope, extra_vks=None
) -> tuple[list[VarEntry], list[VarEntry]]:
    """Build (free_entries, fixed_entries) from model.own_varkeys.

    free_entries  — Optimized Variables: solved by the optimizer (no sens shown).
    fixed_entries — Fixed Variables: prescribed constants with sensitivities.

    Names come from scope, so a variable this model owns shows only the context
    below it and one owned elsewhere shows its path relative to here. A vector is
    one entry, under its veckey; one with free elements is a free entry, and each
    element it fixes is also a fixed entry of its own, with its sensitivity.

    What the model's source names but doesn't own comes after its own variables,
    and extra_vks, the others it shows, last.
    """
    free_entries: list[VarEntry] = []
    fixed_entries: list[VarEntry] = []

    def collect(vks, names):
        for info in classify(vks):
            if names and info.key not in names:  # one element, given a name itself
                info = replace(info, key=info.vks[0])
            entry = _make_var_entry(info, scope, fixed, names, model._formulas)
            if VarKind.FREE not in info.kinds:
                fixed_entries.append(entry)
                continue
            free_entries.append(replace(entry, sensitivity=None))
            for element in zip(info.vks, info.kinds, info.values, info.sensitivities):
                vk, kind, value, sens = element
                if kind is not VarKind.FREE:  # a fixed element of a free vector
                    elem = VarInfo(vk, (vk,), (kind,), (value,), (sens,))
                    fixed_entries.append(_make_var_entry(elem, scope, fixed, names, {}))

    collect(model.own_varkeys, {})
    for local in sorted(model._local, key=lambda loc: loc[0].key.name.casefold()):
        stand_in, value, _ = local
        if hasattr(value, "key"):  # another name for a variable, and its elements
            pairs = zip(np.ravel(value), np.ravel(stand_in), strict=True)
            names = {v.key: name.key for v, name in pairs}
            collect(VarSet(names), {**names, value.key: stand_in.key})
        else:
            entry, free = _expression_entry(local, classify, scope)
            (free_entries if free else fixed_entries).append(entry)
    if extra_vks:
        owned = {(vk.veckey or vk) for vk in model.own_varkeys}
        collect(VarSet(vk for vk in extra_vks if (vk.veckey or vk) not in owned), {})

    return free_entries, fixed_entries


def _build_constraint_groups(model) -> list[CGroup]:
    """Build CGroup list from model.cgroups or a single unnamed group.

    CGroup.constraints holds the written (single-equation) constraints this
    model owns, in canonical order -- child models keep their own for their own
    sections, containers like Tight, Loose or SignomialEquality are walked
    through, and a vector constraint is one item (or its elements, if a side was
    never written as one expression: shown_as). Raw objects are stored; the
    renderers call gpkit.display.render on them.

    Keys come from own_keyed_constraints, the same call the IR names constraints
    with, so the two cannot name a constraint differently.
    """
    named = model.cgroups is not None
    groups = []
    for label, pairs in own_keyed_constraints(model):
        if pairs or named:  # an empty group is still a group if it was named
            keys, expanded, shown = [], [], []
            for key, c in pairs:
                as_written = (model._written or {}).get((label, key.name), c)
                for row_key, row in shown_as(key, c):
                    keys.append(row_key)
                    expanded.append(row)
                    shown.append(
                        as_written if row is c else as_written.constraints[row_key.idx]
                    )
            groups.append(CGroup(label, shown, keys, expanded))
    return groups


def _build_objective(model, solution, scope) -> dict:
    """Return objective keyword args for ModelView for the model's cost.

    The cost names its variables through the section's scope, as constraints
    do, so a variable reads the same in the objective as everywhere else in
    the section.

    All fields are empty/None when the cost has no variables (i.e. it is a
    trivial constant placeholder rather than a real optimization objective).
    Detects the 1/expr pattern and flips direction to "maximize".
    """
    if not model.cost.vks:
        return {
            "objective_str": "",
            "objective_latex": "",
            "objective_label": "",
            "objective_value": None,
            "objective_units": "",
            "objective_direction": "minimize",
        }
    obj = model.objective_info(solution=solution)
    scope = scope.also_excluding("units")
    return {
        "objective_str": render(obj.expr, TEXT, scope),
        "objective_latex": render(obj.expr, LATEX, scope),
        "objective_label": (obj.variable.label or "") if obj.variable else "",
        "objective_value": obj.value,
        "objective_units": obj.units,
        "objective_direction": obj.sense,
    }


# ── Core builder ─────────────────────────────────────────────────────────────


def model_view(
    model,
    solution=None,
    _parent_path: str = "",
    _fixed=None,
    _classify=None,
) -> ModelView:
    """The ModelView tree of *model*.

    Parameters
    ----------
    model : Model
        Root model of the view.
    solution : Solution, optional
        If provided, variable entries include solved values and sensitivities.
    """
    if _fixed is None:  # the root's: what its problem fixes decides every section
        _fixed = fixed_values(model)
        _classify = classifier(_fixed, solution)
    is_anon = model.is_anonymous
    own_name = "" if is_anon else type(model).__name__
    lineage_path = model.lineagestr() if own_name else _parent_path
    cgroups = _build_constraint_groups(model)
    # The section shows its constraints, its objective and its computed values'
    # formulas, so variables from any that this model doesn't own are listed too.
    # What a name stands for elsewhere is in its row; only a formula that this
    # model writes adds rows for the variables it reads.
    formulas = [
        f
        for _, value, f in model._local
        if f is not value and not hasattr(value, "key")
    ]
    local = {el.key for name, *_ in model._local for el in np.ravel(name)}
    inputs = {
        vk
        for info in _classify(model.own_varkeys)
        for key in _formula_read(info, _fixed, model._formulas)[1].values()
        for vk in _fixed.varset.keys(key)  # a vector's elements; not a stand-in
    }
    extra_vks = (
        constraint_varkeys(c for cg in cgroups for c in cg.constraints)
        .union(model.cost.vks, inputs)
        .union(*(el.vks for f in formulas for el in np.ravel(f)))
        .difference(model.own_varkeys, local)
    )
    # One set feeds both what the section shows and how much lineage each name
    # needs, so the two cannot disagree.
    # abbreviate: the variable tables below list every foreign key with its
    # owning model in VarEntry.source, so they are the legend short names need.
    scope = DisplayScope(
        anchor=model.lineage,
        shown=model.own_varkeys | extra_vks | local,
        abbreviate=True,
    )
    expanded = constraint_varkeys(c for cg in cgroups for c in cg.expanded)
    expanded_scope = replace(scope, shown=model.own_varkeys | expanded | model.cost.vks)
    free_vars, fixed_vars = _build_split_var_entries(
        model, _fixed, _classify, scope, extra_vks=extra_vks
    )
    if is_anon:
        desc = {"summary": "", "assumptions": [], "references": []}
        preamble = ""
    else:
        desc = type(model).description()
        preamble = type(model).report_preamble()
    return ModelView(
        title=own_name or "Model",
        description=desc["summary"],
        assumptions=desc["assumptions"],
        references=desc["references"],
        lineage_path=lineage_path,
        is_anonymous=is_anon,
        free_variables=free_vars,
        fixed_variables=fixed_vars,
        constraint_groups=cgroups,
        scope=scope,
        expanded_scope=expanded_scope,
        preamble=preamble,
        **_build_objective(model, solution, scope),
        children=[
            model_view(child, solution, lineage_path, _fixed, _classify)
            for child in model.submodels
        ],
    )
