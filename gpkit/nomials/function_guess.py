"""A function on a constraint's greater-than side, solved by successive tangents.

Each GP replaces f(m) with the monomial matching its value and log-log slope at
the previous solution.  For f log-log convex (log f(e^y) convex in y) and m a
monomial, that tangent lies below f everywhere, so each GP is conservative and
the cost never rises.
"""

import numpy as np

from ..ast_nodes import FUNCTIONS, GUESSED, ConstNode, ExprNode, to_ast
from ..exceptions import InvalidGPConstraint
from ..util.globals import NamedVariables
from ..util.lineage import lineage_ir
from ..util.small_classes import Numbers
from ..varmap import VarSet
from .constraints import SingleEquationConstraint
from .math import Monomial, PosynomialInequality, Signomial

STEP = 1e-30  # a complex step this small gives the slope exactly


class FunctionGuess:
    """f(m), for a log-log convex f of a dimensionless monomial m.

    A whole greater-than side: p <= f(m), or f(m) >= p.  The first GP is built
    at m = guess.
    """

    def __init__(self, op, arg, guess):
        if not isinstance(arg, Monomial):
            raise TypeError(f"{op} takes a monomial; {arg} is not one")
        if arg.units is not None:
            raise ValueError(f"{op} takes a dimensionless argument; {arg} is not")
        if not (isinstance(guess, Numbers) and guess > 0):
            raise ValueError(f"{op}'s guess is a value of {arg}, so a number > 0")
        self.op, self.arg, self.guess, self.vks = op, arg, guess, arg.vks
        self.ast = ExprNode(op, (to_ast(arg), ConstNode(guess)))

    def __ge__(self, other):
        if isinstance(other, Signomial):
            return FunctionGuessInequality(other, self)
        return NotImplemented

    def __le__(self, other):
        raise TypeError(
            f"{self.op} is a greater-than side: write p <= {self.op}(...)"
            f" or {self.op}(...) >= p"
        )

    __eq__ = __le__
    __hash__ = None

    def sub(self, substitutions):
        "f(m) with values substituted into m"
        return FunctionGuess(self.op, self.arg.sub(substitutions), self.guess)

    @property
    def value(self):
        "f(m), once every variable in m has a value"
        return FUNCTIONS[GUESSED[self.op]](self.arg.value)

    def _at(self, point):
        "m0, m's value if point sets it, else the guess; f(m0); dlog f/dlog m there"
        ((exp, c),) = self.arg.hmap.sub(point, self.arg.vks).items()
        m0 = self.guess if exp else c
        with np.errstate(over="ignore", invalid="ignore"):
            z = FUNCTIONS[GUESSED[self.op]](complex(m0, m0 * STEP))
            return m0, z.real, z.imag / (STEP * z.real)

    def elasticities(self, point):
        "dlog f(m)/dlog m at m0, on m's exponents"
        return [(self.arg.exp, self._at(point)[2])]

    def tangent(self, point):
        "f0·(m/m0)^a, exact in value and slope at m0"
        m0, f0, slope = self._at(point)
        with np.errstate(over="ignore", invalid="ignore"):
            tangent = f0 * (self.arg / m0) ** slope
        if not 0 < tangent.c < np.inf:
            raise OverflowError(
                f"{self.arg} is {m0:.4g} at this GP, too far out for the tangent of"
                f" {self.op} to be a floating-point monomial; a guess nearer the"
                " solution keeps it in range"
            )
        return tangent


class FunctionGuessInequality(SingleEquationConstraint):
    """p <= f(m), solved as a sequence of GPs, each with f(m) replaced by its
    tangent monomial at the previous solution."""

    oper = "<="
    v_ss = generated = None

    def __init__(self, left, right):
        super().__init__(left, self.oper, right)
        self.guess = right.guess  # the first GP is the modeler's own design
        self.vks = VarSet(self.left.vks)
        self.vks.update(right.vks)
        self.lineage = tuple(NamedVariables.lineage)
        self.as_gpconstr({})  # so a units mismatch raises where it is written

    def as_hmapslt1(self, _substitutions):
        "Never a GP constraint, whatever is substituted"
        raise InvalidGPConstraint(f"{self} is solved by localsolve, not solve")

    def as_gpconstr(self, point):
        "The GP-compatible constraint at point"
        gpc = PosynomialInequality(self.left, self.oper, self.right.tangent(point))
        gpc.local_elasticities = {"right": dict(self.right.elasticities(point))}
        return gpc

    def to_ir(self):
        """Serialize this constraint; its greater-than side is the function as
        written, and the monomial argument that a solution's term duals index"""
        ir = {"type": type(self).__name__, "oper": self.oper}
        ir["left"] = self.left.to_ir()
        ir["right"] = {
            "ast": self.right.ast.to_ir(),
            "argument": self.right.arg.to_ir(),
        }
        if self.lineage:
            ir["lineage"] = lineage_ir(self.lineage)
        return ir


def exp_guess(arg, guess):
    """exp(arg) on a constraint's greater-than side, for a dimensionless
    monomial arg; the first GP is built at arg = guess: p <= exp_guess(m, 3)."""
    return FunctionGuess("exp_guess", arg, guess)
