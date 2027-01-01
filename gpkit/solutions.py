"Classes for representing solutions"

import math
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .display import tables
from .display.naming import display_names
from .display.spelling import unitstr
from .ir import IR_VERSION, diff_solutions, ir_units
from .units import Quantity
from .varkey import VarKey
from .varmap import VarMap, is_veckey


class SolveStatus(StrEnum):
    "Possible values of Solution.meta['status']. Members compare equal to their string value."

    OPTIMAL = "optimal"
    OPTIMAL_WITH_WARNINGS = "optimal_with_warnings"


@dataclass(frozen=True, slots=True)
class RawSolution:
    "Standardized raw data produced by a solver"

    x: Sequence
    nu: Sequence
    la: Sequence
    cost: float
    status: str
    meta: dict

    def __post_init__(self):
        self.validate()

    def validate(self):
        "Run basic validation"
        for vec, name in ((self.x, "x"), (self.nu, "nu"), (self.la, "la")):
            s = vec.shape
            if len(s) != 1:
                raise ValueError(f"Expected 1-D {name}; got shape {s}")
        _ = float(self.cost)
        assert len(self.nu) >= len(self.la)


@dataclass(frozen=True, slots=True)
class Sensitivities:
    "Container for a Solution's sensitivities"

    constraints_by_key: dict  # {ConstraintKey: sensitivity}; the model has the math
    terms_by_key: dict  # {ConstraintKey: (dual, ...)} -- per monomial, both sides
    cost_terms: tuple  # (dual, ...) over the cost's terms; sums to 1
    models: dict
    variables: VarMap
    variablerisk: VarMap  # only used for breakdowns
    computed: dict  # {value: (its sensitivity, {constant: dlog value / dlog constant})}

    def __getitem__(self, key: VarKey) -> float:
        return self.variables[key]


@dataclass(frozen=True, slots=True)
class MarginSolution:
    "Value and per-constant sensitivities for a MarginObjective"

    name: str
    value: float  # A* − B*
    plus_value: float  # A*
    minus_value: float  # B*
    units: str  # unit string from plus_var.key.units (may be empty)
    sensitivities: dict  # {VarKey: ∂(margin)/∂c} for each constant; NaN if unknown

    def to_ir(self) -> dict:
        "Serialize to a dict, with sensitivities keyed by VarKey.ref; null if unknown."
        return {
            "name": self.name,
            "value": float(self.value),
            "plus_value": float(self.plus_value),
            "minus_value": float(self.minus_value),
            "units": self.units,
            "sensitivities": {
                vk.ref: None if np.isnan(s) else float(s)
                for vk, s in self.sensitivities.items()
            },
        }

    def table(self, cost_sens=None) -> str:
        """Format sensitivities, ordered by |GP cost sensitivity| when provided.

        Parameters
        ----------
        cost_sens : dict, optional
            {VarKey: ∂log(cost)/∂log(c)} from sol.sens.variables.  When given,
            rows are ordered by descending |cost_sens| — a dimensionless,
            unit-invariant ranking of each constant's influence.  When omitted,
            rows are ordered by the margin sensitivity value (most negative first).
        """
        u = f" {self.units}" if self.units else ""
        lines = [
            (
                f"\n{self.name}: {self.value:.4g}{u}"
                f"  (plus={self.plus_value:.4g}{u}, minus={self.minus_value:.4g}{u})"
            ),
        ]
        if not self.sensitivities:
            return "\n".join(lines)
        if cost_sens is not None:
            label = "by |GP sensitivity|"
            rank = {vk: -abs(cost_sens.get(vk, 0)) for vk in self.sensitivities}
        else:
            label = "most negative first"
            rank = self.sensitivities
        # unknowns last; rounded so that ties print as ties, then broken by ref
        items = sorted(
            self.sensitivities.items(),
            key=lambda kv: (
                bool(np.isnan(kv[1])),
                float(f"{np.nan_to_num(rank[kv[0]]):.4g}"),
                kv[0].ref,
            ),
        )
        lines.append(f"  ∂({self.name})/∂c [{label}]:")
        names = display_names([vk for vk, _ in items])
        for vk, s in items:
            if self.units and vk.units:
                c_units = unitstr(vk)
                c_fmt = f"({c_units})" if "/" in c_units else c_units
                su = f" {self.units}/{c_fmt}"
            else:
                su = u
            value = "unknown" if np.isnan(s) else f"{s:+.4g}{su}"
            lines.append(f"    {names[vk]:20s}  {value}")
        return "\n".join(lines)


def _value_ir(value, units: str) -> dict:
    "A number and the units it is expressed in, which are the declared ones."
    ir = {"value": float(value)}
    if units:
        ir["units"] = units
    return ir


def _varmap_ir(vmap: VarMap) -> dict:
    "Vector elements appear individually; Model.to_ir() holds the parent."
    # Units as the model IR spells them, so the two documents join cleanly.
    return {vk.ref: _value_ir(v, vk.to_ir().get("units", "")) for vk, v in vmap.items()}


def _subject_ir(warning: dict) -> dict:
    "A warning's subject as its ref, dropping the fields that are empty."
    ir = {}
    # a VarKey or a ConstraintKey; a Variable names its VarKey
    ref = getattr(getattr(warning["subject"], "key", warning["subject"]), "ref", None)
    if ref is not None:
        ir["subject"] = ref
    if warning["value"] is not None:
        ir["value"] = float(warning["value"])
    return ir


def _array_index(parts, lineage):
    "The subscripts a path leaves out: (2,) for points.pump and points[2].pump."
    if len(parts) != len(lineage):
        return None
    index = []
    for part, segment in zip(parts, lineage):
        if part == segment:
            continue
        if not isinstance(segment, str) or not segment.endswith("]"):
            return None
        name, _, i = segment[:-1].rpartition("[")
        if name != part or not i.isdecimal():
            return None
        index.append(int(i))
    return tuple(index)


@dataclass(frozen=True, slots=True)
class Solution:
    "A single GP solution, with mappings back to variables and constraints"

    cost: Quantity  # in the objective's units; dimensionless if it has none
    primal: VarMap
    constants: VarMap
    sens: Sensitivities
    meta: dict
    derived: "MarginSolution | None" = None

    @property
    def variables(self):
        "All variables: primal (free) + constants (substituted)"
        vmap = VarMap(self.primal)
        vmap.update(self.constants)
        return vmap

    def __getitem__(self, key: VarKey) -> "Quantity":
        "A variable's value, or an expression's with the solution substituted in"
        if hasattr(key, "sub") and not hasattr(key, "key"):
            return self._substituted(key)
        try:
            vk, value = self.primal.item(key)
        except KeyError:
            if key in self.constants:
                return self.constants.quantity(key)
            if (value := self._array_value(key)) is not None:
                return value
            raise KeyError(f"no variable '{key}' found in the solution") from None
        # a vector's fixed elements read as nan from primal; fill them in
        if is_veckey(vk) and np.isnan(value).any() and vk in self.constants:
            value = np.where(np.isnan(value), self.constants[vk], value)
        return Quantity(value, vk.units or "dimensionless")

    def _array_value(self, path):
        """Read a GPM path like points.pump.P in index order, across fixed and free variables."""
        if not isinstance(path, str) or "." not in path:
            return None
        *parts, name = path.split(".")
        found = {}
        for values in (self.primal, self.constants):
            for key in values.varset.by_name(name):
                if index := _array_index(parts, key.lineage):
                    found[index] = key
        # Only a complete rectangular array of like-shaped values has a single result.
        if len({(len(i), key.shape) for i, key in found.items()}) != 1:
            return None
        shape = tuple(max(axis) + 1 for axis in zip(*found))
        if len(found) != math.prod(shape):
            return None
        values = np.stack([self[found[i]] for i in np.ndindex(shape)])
        return values.reshape(shape + values.shape[1:])

    def _substituted(self, expr):
        "A scalar expression's value, with the solution substituted in"
        if hasattr(expr, "shape"):
            raise TypeError(
                f"sol[...] takes a scalar expression, not {expr}; for a vector, "
                "compute with its values instead, e.g. 2*sol[v]"
            )
        subbed = expr.sub(self.variables, require_positive=False)
        if subbed.vks:
            raise KeyError(f"the solution has no value for {subbed.vks} in {expr}")
        # .cs, not .c: substituting a zero leaves a Signomial, which has no .c
        (c,) = subbed.cs
        return c if isinstance(c, Quantity) else Quantity(c, "dimensionless")

    def almost_equal(self, other, tol=1e-6):
        """Checks for almost-equality between two solutions.
        tol is treated as relative for primal; absolute for sensitivities
        """
        return not diff_solutions(other.to_ir(), self.to_ir(), tol)["changed"]

    def diff(self, baseline, **kwargs):
        "printable difference table between this and other"
        return tables.diff(self, baseline, **kwargs)

    def save(self, filename, **pickleargs):
        """Pickle the solution and save it to a file. Load again with e.g:
        >>> import pickle
        >>> with open("solution.pkl", "rb") as fil:
                sol = pickle.load(fil)
        """
        with open(filename, "wb") as fil:
            pickle.dump(self, fil, **pickleargs)

    def to_ir(self) -> dict:
        """Serialize this Solution to a JSON-serializable dict of results.

        Keyed by VarKey.ref and ConstraintKey.ref so it joins Model.to_ir() rather
        than restating it: structure stays in the model IR, values are in each
        variable's declared units, and anything empty is omitted.

        `sensitivities.terms` and `cost_terms` are the per-monomial duals: a
        constraint's lambda (1 for the cost) times each written monomial's
        elasticity, dlog(side)/dlog(monomial), at the solution. A constraint's
        index its sides as the model IR serializes them, left then right, a
        function's side by its argument; they are positive on the less-than side
        and negative on the greater. So the less side's sum to
        `constraints[ref]`, and summing dual times exponents over every
        constraint and the cost gives `variables`.

        `sensitivities.computed` holds each computed value's sensitivity and its
        log-derivative with respect to each constant it reads; `variables` omits
        it, since its inputs' sensitivities already include its share. A
        constant's sensitivity is its own part plus, for each computed value it
        feeds, that value's sensitivity times the derivative.
        """
        ir = {
            "gpkit_ir_version": IR_VERSION,
            "cost": _value_ir(self.cost.magnitude, ir_units(self.cost)),
            "primal": _varmap_ir(self.primal),
            "sensitivities": {
                "variables": {
                    vk.ref: float(s) for vk, s in self.sens.variables.items()
                },
                "constraints": {
                    key.ref: float(s) for key, s in self.sens.constraints_by_key.items()
                },
                "terms": {
                    key.ref: [float(n) for n in nu]
                    for key, nu in self.sens.terms_by_key.items()
                },
                "cost_terms": [float(n) for n in self.sens.cost_terms],
                "models": {k: float(v) for k, v in self.sens.models.items()},
            },
            "meta": {
                "status": str(self.meta["status"]),
                "soltime": float(self.meta["soltime"]),
                "warnings": self._warnings_ir(),
            },
        }
        if self.constants:
            ir["constants"] = _varmap_ir(self.constants)
        if self.sens.computed:
            ir["sensitivities"]["computed"] = {
                v.ref: {
                    "sensitivity": float(sens),
                    "derivatives": {c.ref: float(d) for c, d in derivs.items()},
                }
                for v, (sens, derivs) in self.sens.computed.items()
            }
        if self.derived is not None:
            ir["derived"] = self.derived.to_ir()
        return ir

    def _warnings_ir(self) -> dict:
        "Warnings with each subject named by ref instead of held as an object."
        return {
            category: [{"message": w["message"], **_subject_ir(w)} for w in warns]
            for category, warns in self.meta["warnings"].items()
        }

    def table(self, fmt="text", **kwargs) -> str:
        """A table of what this solution holds, as text or markdown ("md").

        Constraints and the cost's expression belong to the model, so the table
        that shows them is model.table(sol).
        """
        lines = []
        if fmt == "text" and "tables" not in kwargs and self.derived is not None:
            lines.append(self.derived.table())
        return "\n".join(lines) + tables.table(self, fmt=fmt, **kwargs)


class Sweep(list[Solution]):
    """Solutions of one model, each at a different value of the swept variables.

    `swept` names those variables; each solution holds its value of them in
    `constants`, so the sweep records what was varied and nothing twice.
    """

    def __init__(self, solutions=(), swept=()):
        super().__init__(solutions)
        self.swept = tuple(swept)

    def __repr__(self) -> str:
        if not self:
            return "Sweep([])"
        return f"Sweep(n={len(self)})"

    def diff(self, baseline, **kwargs):
        "printable difference table between this and other"
        return tables.diff(self, baseline, **kwargs)

    def save(self, filename, **pickleargs):
        "Pickle the Sweep and save it to filename"
        with open(filename, "wb") as fil:
            pickle.dump(self, fil, **pickleargs)

    def table(self, **kwargs):
        "A text table of what these solutions hold; model.table(sols) adds more."
        return tables.table(self, **kwargs)
