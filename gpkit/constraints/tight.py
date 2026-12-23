"Implements Tight"

from ..display.render import TEXT, render
from ..nomials.map import DIMLESS_QUANTITY
from ..util.globals import SignomialsEnabled
from ..util.small_scripts import appendsolwarning
from .set import ConstraintSet


class Tight(ConstraintSet):
    "ConstraintSet whose inequalities must result in an equality."

    reltol = 1e-3

    def __init__(self, constraints, *, reltol=None, **kwargs):
        super().__init__(constraints)
        self.reltol = reltol or self.reltol
        self.__dict__.update(kwargs)  # NOTE: for Berk's use in labelling

    def audit(self, result, keys):
        "Checks that all constraints are satisfied with equality"
        for constraint in self.flat():
            with SignomialsEnabled():
                left = DIMLESS_QUANTITY * constraint.left.sub(result.variables).value
                right = DIMLESS_QUANTITY * constraint.right.sub(result.variables).value
            leftval, rightval = left.magnitude, right.to(left.units).magnitude
            rel_diff = abs(1 - leftval / rightval)
            if rel_diff >= self.reltol:
                cstr = render(constraint, TEXT, {"units", "lineage"})
                appendsolwarning(
                    f"{leftval:.4g} {constraint.oper} {rightval:.4g} : {cstr}",
                    result,
                    "Unexpectedly Loose Constraints",
                    subject=keys.get(constraint),
                    value=rel_diff,
                )
