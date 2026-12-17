"MarginObjective: maximize a fixed variable less a posynomial"

from .units import DimensionalityError


class MarginObjective:
    """Maximize plus_var − minus: a fixed variable less a posynomial.

    Set it as a model's cost, ``self.cost = MarginObjective(...)``. With plus_var
    fixed, maximizing the margin is minimizing minus, so minus, in plus_var's
    units, is the cost the solver gets. ``Solution.derived`` holds the margin's
    value and its sensitivity to each constant.
    """

    def __init__(self, name, plus_var, minus):
        self.name = name
        self.plus_var = getattr(plus_var, "key", plus_var)
        if self.plus_var.shape and self.plus_var.idx is None:
            raise ValueError(f"{name}: {self.plus_var.name} is a whole vector")
        self.minus = minus
        if minus.units != self.plus_var.units:
            try:
                self.minus = minus.to(self.plus_var.units or "dimensionless")
            except DimensionalityError:
                raise ValueError(
                    f"{name}: {minus} doesn't share {self.plus_var.name}'s units"
                ) from None
