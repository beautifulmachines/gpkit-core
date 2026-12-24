"Implements the NomialMap class"

import numpy as np

from .. import units
from ..ir import ir_units
from ..units import DimensionalityError, qty
from ..util.small_classes import EMPTY_HV, HashVector, Strings
from .substitution import parse_subs

DIMLESS_QUANTITY = qty("dimensionless")


class NomialMap(HashVector):
    """Class for efficent algebraic represention of a nomial

    A NomialMap is a mapping between hashvectors representing exponents
    and their coefficients in a posynomial.

    For example,  {{x : 1}: 2.0, {y: 1}: 3.0} represents 2*x + 3*y, where
    x and y are VarKey objects.
    """

    units = None

    def to_ir(self):
        "Serialize this NomialMap to an IR dict."
        terms = []
        for exp_hv, coeff in self.items():
            term = {"coeff": float(coeff)}
            if exp_hv:  # non-empty exponent vector (not a constant)
                term["exps"] = {
                    vk.ref: int(x) if x == int(x) else float(x)
                    for vk, x in exp_hv.items()
                }
            terms.append(term)
        ir = {"terms": terms}
        if self.units:
            ir["units"] = ir_units(self)
        return ir

    def copy(self):
        "Return a copy of this"
        return self.__class__(self)

    def units_of_product(self, thing, thing2=None):
        "Sets units to those of `thing*thing2`. Ugly optimized code."
        if thing is None and thing2 is None:
            self.units = None
        elif hasattr(thing, "units"):
            if hasattr(thing2, "units"):
                self.units, dimless_convert = units.of_product(thing, thing2)
                if dimless_convert:
                    for key in self:
                        self[key] *= dimless_convert
            else:
                self.units = qty(thing.units)
        elif hasattr(thing2, "units"):
            self.units = qty(thing2.units)
        elif thing2 is None and isinstance(thing, Strings):
            self.units = qty(thing)
        else:
            self.units = None

    def to(self, to_units):
        "Returns a new NomialMap of the given units"
        sunits = self.units or DIMLESS_QUANTITY
        nm = self * sunits.to(to_units).magnitude  # note that * creates a copy
        nm.units_of_product(to_units)
        if nm.units == DIMLESS_QUANTITY:  # held as None, so that a number adds to it
            nm.units = None
        return nm

    def __add__(self, other):
        "Adds NomialMaps together"
        if self.units != other.units:
            try:
                other *= float(other.units / self.units)
            except (TypeError, AttributeError) as exc:  # one of those is None
                raise DimensionalityError(self.units, other.units) from exc
        hmap = HashVector.__add__(self, other)
        hmap.units = self.units
        return hmap

    def diff(self, varkey):
        "Differentiates a NomialMap with respect to a varkey"
        out = NomialMap()
        out.units_of_product(self.units, 1 / varkey.units if varkey.units else None)
        for exp in self:
            if varkey in exp:
                x = exp[varkey]
                c = self[exp] * x
                exp = exp.copy()
                if x == 1:
                    exp.hashvalue ^= hash((varkey, 1))
                    del exp[varkey]
                else:
                    exp.hashvalue ^= hash((varkey, x)) ^ hash((varkey, x - 1))
                    exp[varkey] = x - 1
                out[exp] = c
        return out

    def sub(self, substitutions, varkeys, parsedsubs=False):
        """Applies substitutions to a NomialMap

        Parameters
        ----------
        substitutions : (dict-like)
            list of substitutions to perform

        varkeys : (set-like)
            varkeys that are present in self
            (required argument so as to require efficient code)

        parsedsubs : bool
            flag if the substitutions have already been parsed
            to contain only keys in varkeys

        """
        if parsedsubs or not substitutions:
            fixed = substitutions
        else:
            fixed = parse_subs(varkeys, substitutions)
        if not fixed:
            return self

        cp = NomialMap()
        cp.units = self.units
        for exp, c in self.items():
            new_exp, c = fold_fixed(exp, c, fixed)
            cp[new_exp] = cp.get(new_exp, 0) + c  # merge terms with equal exps
        for exp, c in list(cp.items()):
            if np.isnan(c):  # 0*inf or inf - inf, after finite values overflow
                names = sorted({str(vk) for e in self for vk in e if vk in fixed})
                raise ValueError(f"substituting {', '.join(names)} is undefined (nan)")
            if c == 0:
                del cp[exp]  # terms that vanished or cancelled
        if not cp:
            cp[EMPTY_HV] = 0.0
        return cp


def fold_fixed(exp, c, fixed):
    """Fold a term's fixed factors into its coefficient, e.g. with a fixed,
    c * a**p * x**q becomes (c * a**p) * x**q. Returns the term's exps and
    coefficient; fixed holds finite numbers in each key's units."""
    new_exp = HashVector()
    for vk, x in exp.items():
        if vk not in fixed:
            new_exp[vk] = x
            continue
        c *= float(fixed[vk]) ** float(x)  # not numpy's, where 0**-1 is inf
    return new_exp, c
