"""The step solver's linear algebra and Jacobian reuse, the step budget setting, and the
notice when the solver stops advancing."""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from owlfluids.core import kernel, sparse_lu
from owlfluids.examples import gn2_blowdown
from owlfluids.examples.generate import engine_test_stand
from owlfluids.sim.simulation import Simulation


@pytest.fixture(scope="module")
def stand():
    """The test stand mid-run: LOX and fuel flowing, the purge lines still shut."""
    sim = Simulation(engine_test_stand(), step_budget=200)
    sim.run(0.1)
    sim.open("V-OXP", "V-FUP")
    sim.run(1.0)
    sim.close("V-OXV", "V-FUV")
    sim.run(0.5)
    sim.open("V-OXM", "V-FUM")
    sim.run(0.3)
    return sim


def _rhs_args(sim, x):
    net = sim.net
    return (x, sim.f0, net.NI, sim.NF, net.LI, sim.LF, sim.LV, sim.fl, sim.W, sim.nout, sim.lout, sim.FN, sim.FV,
            sim.NS)


def _jacobian(sim, x, full):
    net = sim.net
    kernel.rhs(*_rhs_args(sim, x))
    return kernel._jacobian(x, net.NI, sim.NF, net.LI, sim.LF, sim.LV, sim.fl, sim.W, sim.FN, sim.FV, sim.NS,
                            net.xscale, sim.st, sim.sc, sim.jvals, sim.lout, full)


def test_sparse_lu_solves_the_newton_matrix(stand):
    sim, net = stand, stand.net
    n = net.n_states
    _jacobian(sim, sim.x.copy(), True)
    assert kernel._factor(1e-3, sim.jvals, sim.st, sim.la)
    assert sim.la[9][0] == 0  # the sparse factors, not the banded fallback
    a = (sp.eye(n) - 1e-3 * sp.csc_matrix((sim.jvals, net.col_rows, net.col_ptr), shape=(n, n))).tocsc()
    b = np.random.default_rng(1).normal(size=n)
    x = b.copy()
    kernel._solve(sim.la, x)
    ref = spl.spsolve(a, b)
    assert np.max(np.abs(x - ref)) < 1e-9 * np.max(np.abs(ref))
    # a network is close to a tree: the planned order keeps the factors near the matrix's size,
    # where the band holds several times as much
    assert net.sparse.nnz < 1.5 * len(net.col_rows)


def test_sparse_lu_refuses_a_pivot_that_cancels():
    """I - hJ = [[0, 1], [1, 0]] needs a row swap: the sparse factorization says so (the
    kernel then factors on the band with pivoting)."""
    col_ptr = np.array([0, 2, 4])
    col_rows = np.array([0, 1, 0, 1])
    plan = sparse_lu.plan(2, col_ptr, col_rows)
    h = 1e-3
    jvals = np.array([1.0, -1.0, -1.0, 1.0]) / h  # CSC: column 0 then column 1
    lu = np.zeros(plan.nnz)
    assert not sparse_lu.factor(h, jvals, plan.arrays(), lu, np.zeros(2))
    jvals[0] = 0.0  # [[1, 1], [1, 0]]: fine without pivoting
    assert sparse_lu.factor(h, jvals, plan.arrays(), lu, np.zeros(2))
    b = np.array([3.0, 1.0])
    sparse_lu.solve(plan.arrays(), lu, b, np.zeros(2))
    assert b == pytest.approx([1.0, 2.0])


def test_partial_jacobian_remakes_what_moved(stand):
    """A refresh remakes the columns where the network moved since they were made, exactly as
    a whole Jacobian would, and keeps the rest; where nothing moved it makes nothing."""
    sim = stand
    x0 = sim.x.copy()
    _jacobian(sim, x0, True)
    assert _jacobian(sim, x0, False) == 0
    old = sim.jvals.copy()
    sim.step(5)  # the stand moves on: some nodes and lines change, most do not
    x1 = sim.x.copy()
    _jacobian(sim, x0, True)  # refs and columns at x0 again
    made = _jacobian(sim, x1, False)
    partial = sim.jvals.copy()
    cmask = sim.sc[14].copy()
    assert 0 < made < len(x1)
    _jacobian(sim, x1, True)
    whole = sim.jvals.copy()
    col_ptr = sim.net.col_ptr
    for j in range(len(x1)):
        span = slice(col_ptr[j], col_ptr[j + 1])
        np.testing.assert_array_equal(partial[span], whole[span] if cmask[j] else old[span])


def test_step_budget_setting():
    system = gn2_blowdown()
    system.settings["step_budget"] = 40
    a = Simulation(system)
    assert a.step_budget == 40
    b = Simulation(system)
    a.run(0.2)
    b.run(0.2)
    assert np.array_equal(a.x, b.x)  # a fixed budget: the same run every time, on any computer
    system.settings["step_budget"] = "auto"
    assert Simulation(system, step_budget=25).step_budget == 25  # the argument wins


def test_held_state_is_reported():
    """Steps the solver can neither converge nor force are held: a run of them freezes every
    value, and the simulation says so rather than letting it pass for a steady state."""
    sim = Simulation(gn2_blowdown(), step_budget=40)
    sim.run(0.02)
    n0 = len(sim.notices)
    for _ in range(10):  # as though every step of 10 chunks of 10 were held
        sim.t += 10 * sim.dt
        sim.stats[6] += 10
        sim._check_held(10, sim.stats[6] - 10)
    assert len(sim.notices) == n0 + 1 and "not been able to advance" in sim.notices[-1]
    sim.run(0.01)  # it moves again
    assert "advancing again" in sim.notices[-1]
    assert sim.solver_stats()["held_steps"] == 100
