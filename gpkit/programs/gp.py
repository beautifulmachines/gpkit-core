"""Implement the GeometricProgram class"""

import sys
import threading
import warnings as pywarnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from time import time

import numpy as np

from ..constraints.set import (
    ConstraintSet,
    keyed_constraints,
    solver_constraints,
    walk_owned,
)
from ..display.spelling import unitstr
from ..exceptions import (
    DualInfeasible,
    Infeasible,
    InvalidLicense,
    InvalidPosynomial,
    PrimalInfeasible,
    UnboundedGP,
    UnknownInfeasible,
)
from ..nomials.constraints import SingleEquationConstraint
from ..nomials.map import DIMLESS_QUANTITY
from ..solutions import MarginSolution, Sensitivities, Solution, SolveStatus
from ..solvers import default_solver
from ..util.lineage import lineagestr
from ..util.small_classes import CootMatrix, HashVector, SolverLog
from ..util.small_scripts import appendsolwarning, mag
from ..varmap import Substitutions, VarMap

DEFAULT_SOLVER_KWARGS = {"cvxopt": {"kktsolver": "ldl"}}
SOLUTION_TOL = {"cvxopt": 1e-3, "mosek_cli": 1e-4, "mosek_conif": 1e-3}

# Solver libraries (e.g. cvxopt) print progress directly to sys.stdout rather
# than accepting a stream argument, so capturing their output means swapping
# sys.stdout out and back in -- a process-global mutation. This lock makes
# that swap/solve/restore atomic across threads; without it, one solve's
# restore can race and stomp another's, leaking a SolverLog into sys.stdout
# for the rest of the process.
_STDOUT_SWAP_LOCK = threading.Lock()


class MonoEqualityIndexes:
    "Class to hold MonoEqualityIndexes"

    def __init__(self):
        self.all = set()
        self.first_half = set()


def _link_up(c):
    "What c stands in for: its parent, else the constraint that generated it"
    return c.parent if c.parent is not None else c.generated_by


def _side_duals(side, la, point, v_ss, local=None):
    """la times each of side's elasticities: those of its local approximation
    if it had one, else at point; each is added into v_ss by its exponents"""
    duals = []
    for exp, elasticity in side.elasticities(point):
        elasticity = local[exp] if local else elasticity
        duals.append(la * elasticity)
        for vk, x in exp.items():
            v_ss[vk] = la * elasticity * x + v_ss.get(vk, 0)
    return duals


def _senss_by_key(model, constraint_senss) -> dict:
    """Constraint sensitivities keyed by ConstraintKey.

    A key says which constraint a number belongs to, so the numbers still mean
    something once serialized, and two solves of the same model can be
    compared.  The constraints themselves stay with the model.

    Built during the solve because it cannot be recovered afterwards: a solution
    references its model weakly and pickling drops the reference, so there may
    be no model left to walk by the time anyone serializes.
    """
    if model is None:
        return {}
    return {
        k: constraint_senss[c]
        for k, c in keyed_constraints(model)
        if c in constraint_senss
    }


def _senss_by_model(model, constraint_senss) -> dict:
    """Each model's sum of |constraint sensitivity| over the constraints it owns.

    Ownership comes from the same walk that keys constraints, so a constraint
    the program generated for itself -- PCCP's slack, say -- belongs to no
    model and is counted by none.
    """
    if model is None:
        return {}
    senss = defaultdict(float)
    for owner, written in walk_owned(model):
        for _, c in solver_constraints(written):
            if c in constraint_senss:
                senss[lineagestr(owner)] += abs(constraint_senss[c])
    return dict(senss)


def _get_solver(solver, kwargs):
    """Map a solver name (or callable) to its name and optimize function.

    Solver modules are imported here rather than at module scope because
    mosek need not be installed to use cvxopt, or vice versa.
    """
    if solver == "cvxopt":
        from ..solvers.cvxopt import optimize  # noqa: PLC0415
    elif solver == "mosek_cli":
        from ..solvers.mosek_cli import optimize_generator  # noqa: PLC0415

        optimize = optimize_generator(**kwargs)
    elif solver == "mosek_conif":
        from ..solvers.mosek_conif import optimize  # noqa: PLC0415
    elif callable(solver):
        solver, optimize = solver.__name__, solver
    else:
        raise ValueError(f"Unknown solver '{solver}'.")
    return solver, optimize


@dataclass(frozen=True, slots=True)
class CompiledGP:
    """
    Immutable numerical snapshot of a GP ready for a solver.

    Parameters
    ----------
    c : (n_mon,) coefficients of each monomial
    A : (n_mon, n_var) exponents of each monomial
    m_idxs (n_posy,): row indices of each posynomial's monomials
    """

    c: Sequence
    A: CootMatrix
    m_idxs: Sequence[range]

    @classmethod
    def from_hmaps(cls, hmaps, varcols):
        "Generates nomial and solve data (A, p_idxs) from posynomials."
        m_idxs, c = [], []
        m_idx = 0
        row, col, data = [], [], []
        for hmap in hmaps:
            m_idxs.append(range(m_idx, m_idx + len(hmap)))
            c.extend(hmap.values())
            for exp in hmap:
                if not exp:  # space out A matrix with constants for mosek
                    assert m_idx < len(hmap)  # constants only expected in cost
                    row.append(m_idx)
                    col.append(0)
                    data.append(0)
                else:
                    row.extend([m_idx] * len(exp))
                    col.extend([varcols[var] for var in exp])
                    data.extend(exp.values())
                m_idx += 1
        return cls(c=c, A=CootMatrix(row, col, data), m_idxs=m_idxs)

    def __post_init__(self):
        self.validate()

    def validate(self):
        "simple validation checks"
        nrow, _ = self.A.shape
        if len(self.c) != nrow:
            raise ValueError(f"c has {len(self.c)} rows but A has {nrow}.")
        last_stop = 0
        for rng in self.m_idxs:
            if not isinstance(rng, range):
                raise TypeError("m_idxs must contain range objects")
            if rng.start != last_stop:
                raise ValueError("Posynomial rows must be contiguous in A")
            last_stop = rng.stop
        if last_stop != nrow:
            raise ValueError(f"m_idxs maps {last_stop} rows but A has {nrow}.")

    @property
    def k(self):
        "length of each posynomial"
        return tuple(len(p) for p in self.m_idxs)

    @property
    def p_idxs(self):
        "posynomial index of each monomial"
        return np.repeat(range(len(self.m_idxs)), self.k)

    def compute_z(self, x):
        "z values for a given primal solution"
        return np.log(self.c) + self.A.dot(x)

    def check_solution(self, rawsol, tol, abstol=1e-20):
        """Run checks to mathematically confirm solution solves this GP

        Arguments
        ---------
        rawsol: RawSolution
            solution returned by solver

        Raises
        ------
        Infeasible if any problems are found
        """
        A = self.A.tocsr()

        def almost_equal(num1, num2):
            "local almost equal test"
            return (
                num1 == num2
                or abs((num1 - num2) / (num1 + num2)) < tol
                or abs(num1 - num2) < abstol
            )

        # check primal sol #
        primal_exp_vals = self.c * np.exp(A.dot(rawsol.x))  # c*e^Ax
        if not almost_equal(primal_exp_vals[self.m_idxs[0]].sum(), rawsol.cost):
            raise Infeasible(
                f"Primal computed cost {primal_exp_vals[self.m_idxs[0]].sum()} "
                f"did not match solver-returned cost {rawsol.cost}."
            )
        for mi in self.m_idxs[1:]:
            if primal_exp_vals[mi].sum() > 1 + tol:
                raise Infeasible(
                    "Primal solution violates constraint: "
                    f"{primal_exp_vals[mi].sum()} is greater than 1"
                )
        # check dual sol #
        # if self.integersolve:
        #     return
        # note: follows dual formulation in section 3.1 of
        # http://web.mit.edu/~whoburg/www/papers/hoburg_phd_thesis.pdf
        if not almost_equal(rawsol.nu[self.m_idxs[0]].sum(), 1):
            raise Infeasible(
                "Dual variables associated with objective sum"
                f" to {rawsol.nu[self.m_idxs[0]].sum()}, not 1"
            )
        if any(rawsol.nu < 0):
            minnu = min(rawsol.nu)
            if minnu < -tol / 1000:
                raise Infeasible(
                    f"Dual solution has negative entries as large as {minnu}."
                )
        if any(np.abs(A.T.dot(rawsol.nu)) > tol):
            raise Infeasible("Dual: nu^T * A did not vanish.")
        b = np.log(self.c)
        dual_cost = sum(
            rawsol.nu[mi].dot(b[mi] - np.log(rawsol.nu[mi] / rawsol.la[i]))
            for i, mi in enumerate(self.m_idxs)
            if rawsol.la[i]
        )
        if not almost_equal(np.exp(dual_cost), rawsol.cost):
            raise Infeasible(
                f"Dual cost {np.exp(dual_cost)} differs from primal cost {rawsol.cost}"
            )

    def compute_la(self, nu):
        "compute lambda from nu"
        assert np.shape(nu) == (len(self.c),)
        return np.array([sum(nu[mi]) for mi in self.m_idxs])

    def compute_nu(self, la, x):
        "compute nu from lambda and primal solution x"
        assert np.shape(la) == (len(self.m_idxs),)
        z = self.compute_z(x)
        nu_by_posy = [
            la[p_i] * np.exp(z[m_is]) / sum(np.exp(z[m_is]))
            for p_i, m_is in enumerate(self.m_idxs)
        ]
        return np.hstack(nu_by_posy)


class GeometricProgram:
    """Standard mathematical representation of a GP.

    Attributes with side effects
    ----------------------------
    `solver_out` and `solve_log` are set during a solve
    `result` is set at the end of a solve if solution status is optimal

    Examples
    --------
    >>> gp = gpkit.constraints.gp.GeometricProgram(
                        # minimize
                        x,
                        [   # subject to
                            x >= 1,
                        ], {})
    >>> gp.solve()
    """

    _result = solve_log = solver_out = model = None
    choicevaridxs = integersolve = None

    def __init__(
        self,
        cost,
        constraints,
        substitutions,
        *,
        checkbounds=True,
        computed_derivs=None,
        **_,
    ):
        self.cost, self.substitutions = cost, Substitutions(substitutions)
        self.computed_derivs = computed_derivs or {}
        cost_hmap = cost.hmap.sub(self.substitutions, cost.vks)
        if not all(0 < c < np.inf for c in cost_hmap.values()):
            raise InvalidPosynomial("a GP's cost needs positive, finite coefficients")
        hmapgen = ConstraintSet.as_hmapslt1(constraints, self.substitutions)
        self.hmaps = [cost_hmap] + list(hmapgen)
        self.gen()  # Generate various maps into the posy- and monomials
        if checkbounds:
            self.check_bounds(err_on_missing_bounds=True)

    def check_bounds(self, err_on_missing_bounds=False):
        "Checks if any variables are unbounded, through equality constraints."
        missingbounds = {}
        if not self.vars:  # temporary band-aid for problems with no variables
            return missingbounds
        A = self.data.A.tocsc()
        nrow, ncol = A.shape
        ineq_idxs = [i for i in range(nrow) if i not in self.meq_idxs.all]
        A = A[ineq_idxs, :]  # only take credit for inequalities, not ==
        for j in range(ncol):
            istart, iend = A.indptr[j], A.indptr[j + 1]
            if not np.any(A.data[istart:iend] > 0):
                missingbounds[(self.vars[j], "upper")] = "."
            if not np.any(A.data[istart:iend] < 0):
                missingbounds[(self.vars[j], "lower")] = "."
        if not missingbounds:
            return {}  # all bounds found in inequalities
        meq_bounds = gen_meq_bounds(missingbounds, self.exps, self.meq_idxs)
        fulfill_meq_bounds(missingbounds, meq_bounds)
        if missingbounds and err_on_missing_bounds:
            raise UnboundedGP(
                "\n\n".join(
                    f"{v} has no {b} bound{x}" for (v, b), x in missingbounds.items()
                )
            )
        return missingbounds

    def gen(self):
        "compile this program and set meq_idxs"
        variables = {}  # a dict as an ordered set, so column order is reproducible
        self.meq_idxs = MonoEqualityIndexes()
        self.exps = []
        m_idx = 0
        for hmap in self.hmaps:
            if getattr(hmap, "from_meq", False):
                self.meq_idxs.all.add(m_idx)
                if len(self.meq_idxs.all) > 2 * len(self.meq_idxs.first_half):
                    self.meq_idxs.first_half.add(m_idx)
            self.exps.extend(hmap)
            for exp in hmap:
                variables.update(dict.fromkeys(exp))
                m_idx += 1
        self.varcols = {vk: i for i, vk in enumerate(variables)}
        self.vars = tuple(variables)
        self.choicevaridxs = {vk: i for i, vk in enumerate(variables) if vk.choices}
        self.data = CompiledGP.from_hmaps(self.hmaps, self.varcols)

    def solve(self, solver=None, *, verbosity=1, gen_result=True, **kwargs):  # noqa: PLR0912
        """Solves a GeometricProgram and returns the solution.

        Arguments
        ---------
        solver : str or function (optional)
            By default uses a solver found during installation.
            If "mosek_conif", "mosek_cli", or "cvxopt", uses that solver.
            If a function, passes that function cs, A, p_idxs, and k.
        verbosity : int (default 1)
            If greater than 0, prints solver name and solve time.
        gen_result : bool (default True)
            If True, makes a Solution from solver output.
        **kwargs :
            Passed to solver constructor and solver function.


        Returns
        -------
        Solution (or RawSolution if gen_result is False)
        """
        solvername, solverfn = _get_solver(solver or default_solver(), kwargs)
        if verbosity > 0:
            print(f"Using solver '{solvername}'")
            print(f" for {len(self.vars)} free variables")
            print(f"  in {len(self.data.k)} posynomial inequalities.")

        solverargs = {**DEFAULT_SOLVER_KWARGS.get(solvername, {}), **kwargs}
        if self.choicevaridxs and solvername == "mosek_conif":
            solverargs["choicevaridxs"] = self.choicevaridxs
            self.integersolve = True
        starttime = time()
        solver_out, infeasibility = {}, None
        with _STDOUT_SWAP_LOCK:
            original_stdout = sys.stdout
            try:
                sys.stdout = SolverLog(original_stdout, verbosity=verbosity - 2)
                solver_out = solverfn(self.data, meq_idxs=self.meq_idxs, **solverargs)
                solver_out.meta["soltime"] = time() - starttime
                if verbosity > 0:
                    print(f"Solving took {solver_out.meta['soltime']:.3g} seconds.")
            except Infeasible as e:
                infeasibility = e
            except InvalidLicense as e:
                raise InvalidLicense(
                    f'license for solver "{solvername}" is invalid.'
                ) from e
            except Exception as e:
                raise UnknownInfeasible("Something unexpected went wrong.") from e
            finally:
                self.solve_log = sys.stdout
                sys.stdout = original_stdout
                self.solve_log.close()
                self.solver_out = solver_out

        if infeasibility:
            if isinstance(infeasibility, PrimalInfeasible):
                msg = (
                    "The model had no feasible points; relaxing some"
                    " constraints or constants will probably fix this."
                )
            elif isinstance(infeasibility, DualInfeasible):
                msg = (
                    "The model ran to an infinitely low cost"
                    " (or was otherwise dual infeasible); bounding"
                    " the right variables will probably fix this."
                )
            elif isinstance(infeasibility, UnknownInfeasible):
                msg = (
                    "Solver failed for an unknown reason. Relaxing"
                    " constraints/constants, bounding variables, or"
                    " using a different solver might fix it."
                )
            else:
                raise ValueError("Unexpected infeasibility {infeasibility}")
            msg += (
                " Running `.debug()` or increasing verbosity may pinpoint the trouble."
            )
            raise infeasibility.__class__(msg) from infeasibility

        if not gen_result:
            return solver_out
        # else, generate a Solution object
        self._result = self.generate_result(solver_out, verbosity=verbosity - 2)
        return self.result

    @property
    def result(self):
        "Creates and caches a result from the raw solver_out"
        if not self._result:
            self._result = self.generate_result(self.solver_out)
        return self._result

    def generate_result(self, solver_out, *, verbosity=0, dual_check=True):
        "Generates a Solution object and checks it."
        if verbosity > 0:
            soltime = solver_out.meta["soltime"]
            tic = time()
        # result packing #
        result = self._compile_result(solver_out)  # NOTE: SIDE EFFECTS
        if verbosity > 0:
            rpackpct = (time() - tic) / soltime * 100
            print(f"Result packing took {rpackpct:.2g}% of solve time.")
            tic = time()
        # solution checking #
        try:
            tol = SOLUTION_TOL.get(solver_out.meta["solver"], 1e-5)
            self.data.check_solution(solver_out, tol)
        except Infeasible as chkerror:
            msg = str(chkerror)
            if not ("Dual" in msg and not dual_check):
                appendsolwarning(msg, result, "Solution Inconsistency")
                if verbosity > -4:
                    print(f"Solution check warning: {msg}")
        if verbosity > 0:
            print(
                f"Solution checking took "
                f"{((time() - tic) / soltime * 100):.2g}% of solve time."
            )
        return result

    def _written(self, las, point):
        """{written constraint: (lambda, term duals, column)}, from a lambda
        for each solved posynomial.

        Each lambda goes back up the steps that made its posynomial from a
        written constraint (see `la_from`). There, every monomial of each side
        as written gets lambda times its elasticity: the one a local
        approximation was built with, if it was, else at point. They are plus
        on the less side, minus on the greater."""
        lams, sided = defaultdict(float), {}
        for la_i, hmap in zip(las, self.hmaps[1:]):
            c, lam, local = hmap.parent, la_i * hmap.la_scale, {}
            while isinstance(up := _link_up(c), SingleEquationConstraint):
                local |= c.local_elasticities
                lam, c = up.la_from(c, lam, point), up
            key = c if up is None else up  # one with no written relation is named
            lams[key] += lam  # an equality's two directions, signed, add up
            sided[key] = c, local

        written = {}
        for key, lam in lams.items():
            (c, local), v_ss = sided[key], HashVector()
            sign = -1 if c.oper == ">=" else 1  # +1 where the left is the less side
            terms = _side_duals(c.left, sign * lam, point, v_ss, local.get("left"))
            terms += _side_duals(c.right, -sign * lam, point, v_ss, local.get("right"))
            written[key] = lam, tuple(terms), v_ss
        return written

    def _calculate_sensitivities(self, la, varvals) -> Sensitivities:
        "The solution's Sensitivities, from the solver's lambda."
        cost_v_ss = HashVector()
        cost_terms = _side_duals(self.cost, 1.0, varvals, cost_v_ss)
        gpv_ss = cost_v_ss.copy()
        absv_ss = {vk: abs(x) for vk, x in cost_v_ss.items()}

        constraint_senss, constraint_terms = {}, {}
        for key, (lam, terms, v_ss) in self._written(la[1:], varvals).items():
            key.v_ss, constraint_senss[key], constraint_terms[key] = v_ss, lam, terms
            for vk, x in key.v_ss.items():
                gpv_ss[vk] = x + gpv_ss.get(vk, 0)
                absv_ss[vk] = abs(x) + absv_ss.get(vk, 0)

        # A computed value's sensitivity passes to its inputs
        computed_senss = {}
        for v in [v for v in gpv_ss if self.computed_derivs.get(v)]:
            dlogcost_dlogv = computed_senss[v] = gpv_ss.pop(v)
            dlogcost_dlogabsv = absv_ss.pop(v)
            for c, dlogv_dlogc in self.computed_derivs[v].items():
                gpv_ss[c] = gpv_ss.get(c, 0) + dlogcost_dlogv * dlogv_dlogc
                absv_ss[c] = absv_ss.get(c, 0) + abs(dlogcost_dlogabsv * dlogv_dlogc)

        return Sensitivities(
            constraints_by_key=_senss_by_key(self.model, constraint_senss),
            terms_by_key=_senss_by_key(self.model, constraint_terms),
            cost_terms=tuple(cost_terms),
            models=_senss_by_model(self.model, constraint_senss),
            variables=VarMap(gpv_ss),
            variablerisk=VarMap(absv_ss),
            computed={
                v: (computed_senss.get(v, 0.0), dict(d))
                for v, d in self.computed_derivs.items()
                if d
            },
        )

    def _propagate_computed_derivs(self, sens_dict):
        """Apply the chain rule through computed values to sens_dict in-place.

        Pops each computed value's key and accumulates its sensitivity into the
        constants it was computed from.
        """
        for v in [v for v in sens_dict if self.computed_derivs.get(v)]:
            dsens_dlogv = sens_dict.pop(v)
            for c, dlogv_dlogc in self.computed_derivs[v].items():
                sens_dict[c] = sens_dict.get(c, 0) + dsens_dlogv * dlogv_dlogc

    def _margin_solution(self, margin, varvals, cost_senss):
        """A margin A − B whose B was the cost, and each constant c's
        ∂(A − B)/∂c = (A·[c is A] − B·∂log B/∂log c) / c."""
        plus_vk = margin.plus_var
        plus_val = float(varvals[plus_vk])
        # B itself, not the solved cost: an SGP's slack rides on that
        minus_val = float(mag(margin.minus.sub(varvals).value))
        const_senss = {plus_vk: plus_val}
        self._propagate_computed_derivs(const_senss)
        for vk, s in cost_senss.items():
            if vk not in self.varcols:
                const_senss[vk] = const_senss.get(vk, 0.0) - minus_val * s
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("ignore")
            for vk, s in const_senss.items():
                c_val = float(self.substitutions[vk])
                # at zero, the terms c scales were dropped, so its derivative is unknown
                const_senss[vk] = s / c_val if c_val else np.nan
        return MarginSolution(
            name=margin.name,
            value=plus_val - minus_val,
            plus_value=plus_val,
            minus_value=minus_val,
            units=unitstr(plus_vk) if plus_vk.units else "",
            sensitivities=const_senss,
        )

    def _compile_result(self, solver_out):
        primal = solver_out.x
        if len(self.vars) != len(primal):
            raise RuntimeWarning("The primal solution was not returned.")
        varvals = VarMap(zip(self.vars, np.exp(primal)))
        varvals.update(self.substitutions)

        sens = self._calculate_sensitivities(solver_out.la, varvals)
        margin = getattr(self.model, "margin_objective", None)
        derived = None
        if margin is not None:
            derived = self._margin_solution(margin, varvals, sens.variables)

        result = Solution(
            cost=float(solver_out.cost) * (self.cost.units or DIMLESS_QUANTITY),
            primal=VarMap(zip(self.vars, np.exp(primal))),
            constants=VarMap(self.substitutions),
            sens=sens,
            meta={
                "soltime": solver_out.meta["soltime"],
                "warnings": {},
                # solvefn upgrades this once process_result has added its warnings
                "status": SolveStatus.OPTIMAL,
            },
            derived=derived,
        )
        if self.integersolve or self.choicevaridxs:
            self._warn_about_choicevars(solver_out, result)
        return result

    def _warn_about_choicevars(self, solver_out, result):
        "This is essentially archived code, until it can be tested with mosek"
        choicevars = sorted(self.choicevaridxs.keys())
        if self.integersolve:
            appendsolwarning(
                f"This model has the discretized choice variables {choicevars}"
                " and hence no dual solution. You can fix those variables to"
                " their optimal values and get sensitivities to the resulting"
                " continuous problem by updating your model's substitions with"
                " `sol['choicevariables']`.",
                result,
                "No Dual Solution",
            )
        if self.choicevaridxs:
            appendsolwarning(
                f"This model has the discretized choice variables {choicevars},"
                f" but since the '{solver_out.meta['solver']}' solver doesn't"
                " support discretization they were treated as continuous"
                " variables.",
                result,
                "Freed Choice Variables",
            )


def gen_meq_bounds(missingbounds, exps, meq_idxs):  # noqa: PLR0912
    "Generate conditional monomial equality bounds"
    meq_bounds = defaultdict(set)
    for i in meq_idxs.first_half:
        p_upper, p_lower, n_upper, n_lower = set(), set(), set(), set()
        for key, x in exps[i].items():
            if (key, "upper") in missingbounds:
                if x > 0:
                    p_upper.add((key, "upper"))
                else:
                    n_upper.add((key, "upper"))
            if (key, "lower") in missingbounds:
                if x > 0:
                    p_lower.add((key, "lower"))
                else:
                    n_lower.add((key, "lower"))
        # (consider x*y/z == 1)
        # for a var (e.g. x) to be upper bounded by this monomial equality,
        #   - vars of the same sign (y) must be lower bounded
        #   - AND vars of the opposite sign (z) must be upper bounded
        p_ub = n_lb = frozenset(n_upper).union(p_lower)
        n_ub = p_lb = frozenset(p_upper).union(n_lower)
        for keys, ub in ((p_upper, p_ub), (n_upper, n_ub)):
            for key, _ in keys:
                needed = ub.difference([(key, "lower")])
                if needed:
                    meq_bounds[(key, "upper")].add(needed)
                else:
                    del missingbounds[(key, "upper")]
        for keys, lb in ((p_lower, p_lb), (n_lower, n_lb)):
            for key, _ in keys:
                needed = lb.difference([(key, "upper")])
                if needed:
                    meq_bounds[(key, "lower")].add(needed)
                else:
                    del missingbounds[(key, "lower")]
    return meq_bounds


def fulfill_meq_bounds(missingbounds, meq_bounds):
    "Bounds variables with monomial equalities"
    still_alive = True
    while still_alive:
        still_alive = False  # if no changes are made, the loop exits
        for bound in set(meq_bounds):
            if bound not in missingbounds:
                del meq_bounds[bound]
                continue
            for condition in meq_bounds[bound]:
                if not any(bound in missingbounds for bound in condition):
                    del meq_bounds[bound]
                    del missingbounds[bound]
                    still_alive = True
                    break
    for var, bound in meq_bounds:
        boundstr = ", but would gain it from any of these sets: "
        for condition in list(meq_bounds[(var, bound)]):
            meq_bounds[(var, bound)].remove(condition)
            newcond = condition.intersection(missingbounds)
            if newcond and not any(
                c.issubset(newcond) for c in meq_bounds[(var, bound)]
            ):
                meq_bounds[(var, bound)].add(newcond)
        boundstr += " or ".join(
            str(list(condition)) for condition in meq_bounds[(var, bound)]
        )
        missingbounds[(var, bound)] = boundstr
