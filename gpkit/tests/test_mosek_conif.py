"""MOSEK interface handles a GP whose constraints are all multi-term."""

import sys
import types

import numpy as np
import pytest
from scipy.sparse import coo_matrix


class _FakeTask:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def method(*args, **kwargs):
            self.calls.append((name, args))
            if name == "getsolsta":
                return _FAKE_MOSEK.solsta.optimal
            if name == "getprimalobj":
                return 0.0
            return None

        return method


class _FakeEnv:
    def __init__(self):
        self.task = _FakeTask()

    def Task(self, *args):  # noqa: N802 - mirrors the MOSEK API
        return self.task

    def set_Stream(self, *args):  # noqa: N802 - mirrors the MOSEK API
        return None

    def __exit__(self, *args):
        return False


class _FakeMosek(types.SimpleNamespace):
    def __init__(self):
        super().__init__()
        self.Error = type("Error", (Exception,), {})
        self.Env = _FakeEnv
        self.boundkey = types.SimpleNamespace(fr=0, fx=1, up=2, lo=3, ra=4)
        self.conetype = types.SimpleNamespace(pexp=0)
        self.variabletype = types.SimpleNamespace(type_int=0)
        self.objsense = types.SimpleNamespace(minimize=0)
        self.streamtype = types.SimpleNamespace(log=0, msg=1)
        self.iparam = types.SimpleNamespace(infeas_report_auto=0)
        self.onoffkey = types.SimpleNamespace(on=0)
        self.rescode = types.SimpleNamespace(
            err_missing_license_file=0, err_license_version=1, err_license_expired=2
        )
        self.soltype = types.SimpleNamespace(itr=0, itg=1)
        self.solsta = types.SimpleNamespace(
            optimal=0, prim_infeas_cer=1, dual_infeas_cer=2, integer_optimal=3
        )


_FAKE_MOSEK = _FakeMosek()


class _FakeProb:
    c = [1.0, 2.0, 3.0, 4.0]
    k = [2, 2]
    p_idxs = [0, 0, 1, 1]

    def __init__(self):
        self.A = coo_matrix(
            (np.ones(4), ([0, 1, 2, 3], [0, 1, 0, 1])), shape=(4, 2)
        ).tocoo()
        self.used_A = None

    def compute_nu(self, la, x):
        return np.zeros(4)


def test_optimize_without_single_term_constraints(monkeypatch):
    monkeypatch.setitem(sys.modules, "mosek", _FAKE_MOSEK)
    sys.modules.pop("gpkit.solvers.mosek_conif", None)
    from gpkit.solvers.mosek_conif import optimize

    prob = _FakeProb()
    solution = optimize(prob, verbose=False)

    assert solution.status == "optimal"
    assert solution.meta == {"solver": "mosek_conif"}
    assert np.asarray(solution.cost) == pytest.approx(1.0)
