"""The real-time gate: a 60-component stand must step well inside 1 ms."""
import time

import numpy as np
import pytest

from owlfluids.examples.generate import engine_test_stand
from owlfluids.sim.simulation import Simulation


@pytest.mark.slow
def test_engine_stand_runs_faster_than_real_time():
    system = engine_test_stand()
    sim = Simulation(system)
    assert sim.net.n_states >= 66
    sim.run(0.05)  # compile and settle
    times = []

    def run(duration):
        for _ in range(int(round(duration / 0.01))):
            t0 = time.perf_counter()
            sim.run(0.01)
            times.append(time.perf_counter() - t0)

    run(0.1)
    sim.open("V-OXP", "V-FUP")
    run(1.0)
    sim.close("V-OXV", "V-FUV")
    run(0.5)
    sim.open("V-OXM", "V-FUM")
    run(1.0)
    sim.close("V-OXM", "V-FUM")
    run(0.3)
    shut = sim.mass_flow("V-OXM")  # the line below it still rings: the column parts and slams back
    sim.open("V-P1", "V-P2", "V-P3", "V-P4")  # GN2 purges of both feeds and the chambers
    run(1.0)
    t = np.array(times) / 0.01  # wall seconds per simulated second
    # generous margins for slow CI machines; typical is ~0.1 mean, ~0.5 worst
    assert t.mean() < 0.5
    assert t.max() < 1.5
    assert shut == pytest.approx(0.0, abs=0.05)


def _machine() -> str:
    """CPU and C library, for failure messages: these counts can differ from machine to machine."""
    import platform

    from llvmlite import binding

    return f"{binding.get_host_cpu_name()} / {platform.platform()}"


def _feed_transient(budget):
    """Injector pressure every 10 ms for 1 s after the main valves open."""
    sim = Simulation(engine_test_stand(), step_budget=budget)
    sim.run(0.1)
    sim.open("V-OXP", "V-FUP")
    sim.run(1.0)
    sim.close("V-OXV", "V-FUV")
    sim.run(0.5)
    sim.open("V-OXM", "V-FUM")
    out = []
    for _ in range(100):
        sim.run(0.01)
        out.append(sim.read("PT-OXI"))
    return np.array(out), sim.solver_stats()["forced_steps"]


@pytest.mark.slow
def test_small_budget_keeps_the_valve_transient():
    """A slow machine gets a small work budget; the LOX feed transient must still match."""
    ref, forced_ref = _feed_transient(200)
    small, forced_small = _feed_transient(12)
    assert forced_ref < 10
    assert forced_small < 300, f"{forced_small} forced steps on {_machine()}"
    # liquid reaches the injector: from about 17 psi to its hammer peak, then over 30 psi. The
    # peak itself (80-110 psi at these 10 ms samples) is too narrow to time a threshold at 100
    arrival = [np.argmax(p > 50 * 6894.757) for p in (ref, small)]
    assert ref[arrival[0]] > 50 * 6894.757 and small[arrival[1]] > 50 * 6894.757
    assert abs(arrival[0] - arrival[1]) <= 3  # within 30 ms
    assert np.mean(small[-30:]) == pytest.approx(np.mean(ref[-30:]), rel=0.03)


@pytest.mark.slow
def test_stand_purge_converges():
    """With a generous budget, GN2 purging the LOX feed after a run rarely forces a step.

    LOX trapped at saturation under the purge gas is still a hard spot, and the count
    varies from machine to machine (0 to about 30 here), so this guards against the
    ~190 (13 % of the purge) the stand took before the chop covered purge nodes.
    """
    sim = Simulation(engine_test_stand(), step_budget=200)
    sim.run(0.1)
    sim.open("V-OXP", "V-FUP")
    sim.run(1.0)
    sim.close("V-OXV", "V-FUV")
    sim.run(0.5)
    sim.open("V-OXM", "V-FUM")
    sim.run(1.0)
    sim.close("V-OXM", "V-FUM")
    sim.run(0.3)
    sim.open("V-P1", "V-P2", "V-P3", "V-P4")
    sim.run(1.5)
    stats = sim.solver_stats()
    assert stats["forced_steps"] < 75, f"{stats} on {_machine()}"


@pytest.mark.slow
def test_lox_main_shuts_at_every_budget():
    """No flow through the shut LOX main valve, whatever the work budget.

    Small liquid junctions downstream used to stall on a chord Newton that accepted
    updates tens of psi wide (the tolerance was a share of their whole mass), and the
    meter read up to +-5 kg/s through the shut valve at some budgets. The line into the
    valve is checked: still, at the tank's pressure. (The line below it rings for a while:
    its column of LOX parts from the shut valve and slams back.)
    """
    bad = []
    for budget in range(12, 41, 2):
        sim = Simulation(engine_test_stand(), step_budget=budget)
        sim.run(0.15)
        sim.open("V-OXP", "V-FUP")
        sim.run(1.0)
        sim.close("V-OXV", "V-FUV")
        sim.run(0.5)
        sim.open("V-OXM", "V-FUM")
        sim.run(1.0)
        sim.close("V-OXM", "V-FUM")
        sim.run(0.3)
        v = sim.mass_flow("F-OXF1.out -- V-OXM.in")  # the line into the shut valve
        dp = (sim.pressure("V-OXM.in") - sim.pressure("TK-OX.bottom")) / 6894.757
        if abs(v) > 0.05 or abs(dp) > 0.5:
            bad.append((budget, round(v, 2), round(dp, 1)))
    assert not bad, f"line into the shut LOX main (budget, kg/s, psi off the tank): {bad}"
