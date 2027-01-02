"Scripts for generating, solving and sweeping programs"

import numpy as np

from ..constraints.set import audit_solution, fixed_values
from ..solutions import SolveStatus
from ..varmap import VarMap, scalar_value

_STEP = 1e-30  # the complex step: small enough that it is exact to machine precision


class _Reads(VarMap):
    "Constants as a computing function sees them, recording each one it reads."

    def __init__(self, data, varset, step=None):  # noqa: PLW0231
        self._data, self._varset, self.read = data, varset, set()
        if step is not None:  # this constant's value, times 1 + i*_STEP
            self._data = {**data, step: data[step] * (1 + 1j * _STEP)}

    def item(self, key):
        key, value = super().item(key)
        elements = [key] if key in self._data else self._varset.by_vec(key).flat
        self.read.update(vk for vk in elements if vk in self._data)
        return key, value


def evaluate_computed(constants, computed):
    """Write each computed value into constants; return its log-derivatives.

    {v: {c: dlog v / dlog c}} over the constants c that v's function reads, by
    the complex step Im f(c(1 + ih)) / (h Re f), which is exact when f is
    analytic. A vector's function is called once for all its elements.
    """
    constants.register_keys(computed)  # so a Formula can resolve a computed input
    data, varset, calls, derivs = dict(constants.items()), constants.varset, {}, {}

    def call(fn, step):
        "fn's value, cached by identity: a Formula holding a slice can't be hashed"
        if (id(fn), step) not in calls:
            reads = _Reads(data, varset, step)
            calls[id(fn), step] = fn(reads), reads.read
        return calls[id(fn), step]

    for v, f in computed.items():
        batch = getattr(f, "original_fn", None) if v.veckey else None

        def value(step=None, v=v, f=f, batch=batch):
            out, read = call(batch or f, step)
            if batch:
                out = (out if hasattr(out, "shape") else np.array(out))[v.idx]
            if v.units and getattr(out, "units", None) is None and out != 0:
                raise ValueError(
                    f"The function computing {v} must return a value with units"
                    f" (compatible with '{v.units}'),"
                    f" e.g. `return value * gpkit.ureg('{v.units}')`."
                )
            return scalar_value(v, out), read

        constants[v], read = value()
        if constants[v] <= 0:
            raise ValueError(f"{v} is {constants.quantity(v)}, which isn't positive")
        if read:
            with np.errstate(divide="ignore", invalid="ignore"):
                derivs[v] = {
                    c: np.imag(value(c)[0]) / (_STEP * constants[v]) for c in read
                }
    return derivs


def progify(program, return_attr=None):
    """Generates function that returns a program() and optionally an attribute.

    Arguments
    ---------
    program: NomialData
        Class to return, e.g. GeometricProgram or SequentialGeometricProgram
    return_attr: string
        attribute to return in addition to the program
    """

    def programfn(self, constants=None, **initargs):
        "Return program version of self"
        if not constants:
            constants, computed = fixed_values(self).split_computed()
            if computed:
                computed_derivs = evaluate_computed(constants, computed)
                if computed_derivs:
                    initargs.setdefault("computed_derivs", computed_derivs)
        margin = self.margin_objective
        if margin is not None and margin.plus_var not in constants:
            raise ValueError(
                f"{margin.name}: {margin.plus_var.name} is free, and a margin is"
                " taken from a fixed value"
            )
        if negative := {vk for vk, value in constants.items() if value < 0}:
            used = {*self.problem_varkeys(), *([margin.plus_var] if margin else [])}
            if names := ", ".join(sorted(map(str, negative & used))):
                raise ValueError(f"only a computed value may read a negative: {names}")
        prog = program(self.cost, self, constants, **initargs)
        prog.model = self  # NOTE SIDE EFFECTS
        if return_attr:
            return prog, getattr(prog, return_attr)
        return prog

    return programfn


def solvify(genfunction):
    "Returns function for making/solving/sweeping a program."

    def solvefn(self, solver=None, *, verbosity=1, **kwargs):
        """Forms a mathematical program and attempts to solve it.

        Arguments
        ---------
        solver : string or function (default None)
            If None, uses the default solver found in installation.
        verbosity : int (default 1)
            If greater than 0 prints runtime messages.
            Is decremented by one and then passed to programs.
        **kwargs : Passed to solve and program init calls

        Returns
        -------
        sol : Solution

        Raises
        ------
        ValueError if the program is invalid.
        RuntimeWarning if an error occurs in solving or parsing the solution.
        """
        # NOTE SIDE EFFECTS: self.program and self.solution set below
        self.program, progsolve = genfunction(self, **kwargs)
        result = progsolve(solver, verbosity=verbosity, **kwargs)
        if kwargs.get("process_result", True):
            self.process_result(result)
            audit_solution(self, result)
        result.meta["status"] = (
            SolveStatus.OPTIMAL_WITH_WARNINGS
            if result.meta.get("warnings")
            else SolveStatus.OPTIMAL
        )
        self.solution = result
        return result

    return solvefn
