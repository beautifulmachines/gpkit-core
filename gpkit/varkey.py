"""Defines the VarKey class"""

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .ast_nodes import Formula
from .exceptions import DuplicatePath
from .units import qty, to_magnitude
from .util.lineage import lineage_ir, lineagestr, segments
from .util.small_classes import Count


def marks_vector(idx, shape, excluded) -> bool:
    'Whether a name stands for a whole vector: "[:]" in text, bold in latex.'
    return bool(shape) and not idx and "vec" not in excluded and "idx" not in excluded


def decorated(name: str, idx=None, shape=(), excluded=()) -> str:
    "name with the index suffix a vector element or vector parent is written with."
    if "idx" in excluded:
        return name
    if idx:
        return name + f"[{','.join(map(str, idx))}]"
    if marks_vector(idx, shape, excluded):
        return name + "[:]"
    return name


def growth_fraction_name(name: str) -> str:
    "The name of the fixed fraction a growth variable called name declares."
    return f"f_growth_{name}"


@dataclass(frozen=True, eq=False)
class VarKey:
    """An object to correspond to each 'variable name'.

    Arguments
    ---------
    name : str
        Name of this Variable.

    **kwargs :
        lineage, units, label, idx, shape, veckey, value, choices, namespace

    Returns
    -------
    VarKey with the given name and attributes.
    """

    unique_id = Count().next

    # Init fields
    name: str = ""
    lineage: tuple = None
    units: Any = None
    unitrepr: str = ""  # preserved through replace(); set from units if empty
    label: str = ""
    idx: tuple = None
    shape: tuple = ()
    veckey: "VarKey" = None
    value: Any = None
    choices: tuple = None
    growth: float = None
    growth_of: "VarKey" = None  # set on a growth fraction: the key it grows
    namespace: str = ""  # physics in physics::g: the file of a const no model owns

    # Derived fields (computed in __post_init__)
    key: "VarKey" = field(default=None, init=False, repr=False)
    keys: frozenset = field(default=frozenset(), init=False, repr=False)
    ref: str = field(default="", init=False, repr=False)
    _hashvalue: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        # Normalize name
        name = self.name or "\\fbox{%s}" % VarKey.unique_id()
        object.__setattr__(self, "name", name)

        # Normalize lineage (None → ())
        if self.lineage is None:
            object.__setattr__(self, "lineage", ())

        # Normalize units and derive unitrepr (if not already set)
        if self.units in ("", "-", None):
            object.__setattr__(self, "units", None)
            if not self.unitrepr:
                object.__setattr__(self, "unitrepr", "-")
        else:
            # Capture original string before normalizing (if unitrepr not set)
            if not self.unitrepr and isinstance(self.units, str):
                object.__setattr__(self, "unitrepr", self.units)
            units = qty(self.units)
            object.__setattr__(self, "units", units)
            # If still no unitrepr (units was already a Quantity), derive it.
            # Full names, not symbols: a symbol need not parse back ("$" doesn't),
            # and unitrepr is what to_ir() and to_toml() hand out.
            if not self.unitrepr:
                object.__setattr__(self, "unitrepr", f"{units.units:C}")

        # Set key = self
        object.__setattr__(self, "key", self)

        # Compute ref and hash
        ref = self._compute_ref()
        object.__setattr__(self, "ref", ref)
        object.__setattr__(self, "_hashvalue", hash(ref))

        # The strings a lookup may name this key by (VarSet.resolve)
        path = self._path(modelnums=False)
        keys = {self.name, decorated(path, self.idx, self.shape, {"vec"})}

        # Auto-create veckey if idx is set but veckey is not
        if self.idx is not None:
            if self.veckey is None:
                vk = replace(self, idx=None, veckey=None)
                object.__setattr__(self, "veckey", vk)
            else:
                keys.add(self.veckey)
                keys.add(path)

        object.__setattr__(self, "keys", frozenset(keys))

        # A scalar value is stored in these units; a vector's elements store theirs
        value = self.value
        if value is not None and not callable(value) and not np.shape(value):
            object.__setattr__(self, "value", to_magnitude(self, value))

    def __reduce__(self):
        """Pickle support: serialize unitrepr (string) not units (Quantity)."""
        value = self.value
        if callable(value):
            value = f"unpickleable function {value}"
        state = {
            "name": self.name,
            "lineage": self.lineage or None,
            "units": self.unitrepr if self.unitrepr != "-" else None,
            "label": self.label or None,
            "idx": self.idx,
            "shape": self.shape or None,
            "value": value,
            "choices": self.choices,
            "growth": self.growth,
            "growth_of": self.growth_of,
            "namespace": self.namespace or None,
        }
        return (VarKey, (), {k: v for k, v in state.items() if v is not None})

    def __setstate__(self, state):
        """Unpickle: reconstruct VarKey from state dict."""
        new_vk = VarKey(**state)
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, getattr(new_vk, name))

    @property
    def qualname(self):
        "The name with the file it is defined in, if it is a const: physics::g."
        return f"{self.namespace}::{self.name}" if self.namespace else self.name

    def _path(self, modelnums=True):
        "The full dotted path to this key's name: Aircraft.Wing.S."
        return ".".join([*segments(self.lineage, modelnums), self.qualname])

    def __str__(self):
        "The full path and index, Aircraft.Wing.c[1]; display.naming names it in context."
        return decorated(self._path(), self.idx, self.shape)

    __repr__ = __str__

    def lineagestr(self, modelnums=True):
        "The dotted path to the model this key belongs to."
        return lineagestr(self.lineage, modelnums)

    def _compute_ref(self):
        """Canonical identity: [lineage.]name[idx][#shape], or namespace::name for a
        const. Units are an attribute."""
        ref = self._path()
        if self.idx:
            ref += f"[{','.join(map(str, self.idx))}]"
        if self.shape:
            ref += f"#{','.join(map(str, self.shape))}"
        return ref

    def __hash__(self):
        return self._hashvalue

    def to_ir(self):
        "Serialize this VarKey to an IR dict."
        ir = {"name": self.name}
        if self.lineage:
            ir["lineage"] = lineage_ir(self.lineage)
        if self.namespace:
            ir["namespace"] = self.namespace
        # As declared, not canonicalized: this is what to_toml() writes back out,
        # and a spelling pint accepted on the way in it can read on the way back.
        if self.unitrepr and self.unitrepr != "-":
            ir["units"] = self.unitrepr
        if self.label:
            ir["label"] = self.label
        if self.idx is not None:
            ir["idx"] = list(self.idx)
            if self.veckey is not None:
                ir["veckey_ref"] = self.veckey.ref
        if self.shape:
            ir["shape"] = list(self.shape)
        if isinstance(self.value, Formula):
            ir["formula"] = self.value.ast.to_ir()
        return ir

    @property
    def growth_fraction(self):
        "f_growth_<name>: the fixed fraction of this key's growth, linked to it by key."
        parent = self.veckey or self  # a vector's elements share one fraction
        return VarKey(
            name=growth_fraction_name(parent.name),
            lineage=parent.lineage,
            label=f"growth allowance of {parent.name}, as a fraction",
            value=parent.growth,
            growth_of=parent,
        )

    @property
    def models(self):
        "Returns a tuple of just the names of models in self.lineage"
        return tuple(segments(self.lineage, modelnums=False))

    def __eq__(self, other):
        if isinstance(other, str):
            return self.ref == other
        if not isinstance(other, VarKey):
            return NotImplemented
        if self.ref != other.ref:
            return False
        if self.units != other.units:
            raise DuplicatePath(
                f"{self.ref} is declared twice, in [{self.unitrepr}] and "
                f"[{other.unitrepr}]; each path must name only one variable"
            )
        if self.growth_of != other.growth_of:
            grown = self.growth_of or other.growth_of
            raise DuplicatePath(
                f"{self.ref} is the fraction of {grown}'s growth, so no other "
                "variable may be declared there"
            )
        return True
