"Implements the GPkit interface to CVXOPT"

from contextvars import ContextVar

import numpy as np
from cvxopt import cvxprog, matrix, spmatrix
from cvxopt.solvers import gp

from gpkit.exceptions import DualInfeasible, UnknownInfeasible

from ..solutions import RawSolution

# The log of the solve running in this thread or task; None outside a gpkit solve
_current_log = ContextVar("cvxopt_log", default=None)


def _print_to_log(*args):
    "Print to the current solve's log, or as usual if there is none"
    print(*args, file=_current_log.get())


# cvxopt can only print its progress, so its solver module gets its own `print`
cvxprog.print = _print_to_log


def optimize(prob, meq_idxs, log, use_leqs=True, **kwargs):  # noqa: PLR0912, PLR0915
    """Interface to the CVXOPT solver

    Definitions
    -----------
    "[a,b] array of floats" indicates array-like data with shape [a,b]
    n is the number of monomials in the gp
    m is the number of variables in the gp
    p is the number of posynomial constraints in the gp

    Arguments
    ---------
    c : floats array of shape n
        Coefficients of each monomial
    A : floats array of shape (n, m)
        Exponents of the various free variables for each monomial.
    k : ints array of shape p+1
        k[0] is the number of monomials (rows of A) present in the objective
        k[1:] is the number of monomials present in each constraint
    log : SolverLog
        Gets cvxopt's progress text

    Returns
    -------
    dict
        Contains the following keys
            "success": bool
            "objective_sol" float
                Optimal value of the objective
            "primal_sol": floats array of size m
                Optimal value of free variables. Note: not in logspace.
            "dual_sol": floats array of size p
                Optimal value of the dual variables, in logspace.
    """
    log_c = np.log(np.array(prob.c))
    A = prob.A.tocsr()
    maxcol = A.shape[1] - 1
    lse_mons, lin_mons, leq_mons = [], [], []
    lse_posys, lin_posys, leq_posys = [], [], []
    constraint_hashes = set()
    for i, mons in enumerate(prob.m_idxs):
        A_m = A[mons, :].tocoo()
        chash = hash(
            (tuple(log_c[mons]), tuple(A_m.data), tuple(A_m.row), tuple(A_m.col))
        )
        if chash in constraint_hashes:
            continue  # already got it
        if i:  # skip cost posy
            constraint_hashes.add(chash)
        if use_leqs and mons.start in meq_idxs.all:
            if mons.start in meq_idxs.first_half:
                leq_posys.append(i)
                leq_mons.extend(mons)
        elif i != 0 and len(mons) == 1:
            lin_mons.extend(mons)
            lin_posys.append(i)
        else:
            lse_mons.extend(mons)
            lse_posys.append(i)
    if leq_mons:
        A_leq = A[leq_mons, :].tocoo()
        log_c_leq = log_c[leq_mons]
        kwargs["A"] = spmatrix(
            [float(r) for r in A_leq.data] + [0],
            [int(r) for r in A_leq.row] + [0],
            [int(r) for r in A_leq.col] + [maxcol],
            tc="d",
        )
        kwargs["b"] = matrix(-log_c_leq)
    if lin_mons:
        A_lin = A[lin_mons, :].tocoo()
        log_c_lin = log_c[lin_mons]
        kwargs["G"] = spmatrix(
            [float(r) for r in A_lin.data] + [0],
            [int(r) for r in A_lin.row] + [0],
            [int(r) for r in A_lin.col] + [maxcol],
            tc="d",
        )
        kwargs["h"] = matrix(-log_c_lin)
    k_lse = [len(prob.m_idxs[i]) for i in lse_posys]
    A_lse = A[lse_mons, :].tocoo()
    log_c_lse = log_c[lse_mons]
    F = spmatrix(
        [float(r) for r in A_lse.data] + [0],
        [int(r) for r in A_lse.row] + [0],
        [int(r) for r in A_lse.col] + [maxcol],
        tc="d",
    )
    g = matrix(log_c_lse)
    token = _current_log.set(log)
    try:
        solution = gp(k_lse, F, g, **kwargs)
    except ValueError as e:
        if not str(e).startswith("Rank("):  # cvxopt's only ValueError about the math
            raise
        raise DualInfeasible() from e
    finally:
        _current_log.reset(token)
    if solution["status"] != "optimal":
        raise UnknownInfeasible("solution status " + repr(solution["status"]))
    la = np.zeros(len(prob.k))
    la[lin_posys] = list(solution["zl"])
    la[lse_posys] = [1.0] + list(solution["znl"])
    for leq_posy, yi in zip(leq_posys, solution["y"]):
        if yi >= 0:
            la[leq_posy] = yi
        else:  # flip it around to the other "inequality"
            la[leq_posy + 1] = -yi
    primal = np.ravel(solution["x"])
    return RawSolution(
        status=solution["status"],
        cost=np.exp(solution["primal objective"]),
        x=primal,
        la=la,
        nu=prob.compute_nu(la, primal),
        meta={"solver": "cvxopt"},
    )
