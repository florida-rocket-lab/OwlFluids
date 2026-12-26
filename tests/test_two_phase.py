"""Two-phase tanks (LN2 dewar, nitrous) and line chilldown."""
import CoolProp.CoolProp as CP
import numpy as np
import pytest

from owlfluids.examples import ln2_wet_dress, n2o_blowdown
from owlfluids.io.system import System
from owlfluids.sim.simulation import Simulation

PSI = 6894.757

# fixed work budget, so forced-step counts don't depend on the CI machine's speed
BUDGET = 200


def _dewar(**kw):
    s = System("dewar")
    s.add("D", "tank", fluid="nitrogen", volume="180 L", fill=0.8, pressure="22 psi", heat_transfer=5.0, **kw)
    s.add("V", "valve", cv=1.0)
    s.add("A", "boundary", fluid="nitrogen")
    s.connect("D.top", "V.in")
    s.connect("V.out", "A.port")
    return Simulation(s, step_budget=BUDGET)


@pytest.mark.slow
def test_closed_ln2_dewar_self_pressurizes_along_saturation():
    """With fast condensation at the surface it is the homogeneous (equilibrium) limit."""
    sim = _dewar(condensation_coefficient=1e5)
    m0 = sim.total_mass()  # the dewar and the line to its shut vent valve
    p_prev = sim.pressure("D")
    for _ in range(3):
        sim.run(60.0)
        p, t = sim.pressure("D"), sim.temperature("D.bottom")
        assert p > p_prev
        assert sim._level("D") == pytest.approx(0.8, abs=0.01)
        assert p == pytest.approx(CP.PropsSI("P", "T", t, "Q", 0, "Nitrogen"), rel=0.02)
        p_prev = p
    assert sim.total_mass() == pytest.approx(m0, rel=1e-9)
    # venting the vapor space drops the pressure and draws vapor, not liquid
    sim.open("V")
    sim.run(10.0)
    assert sim.pressure("D") < p_prev
    assert sim.solver_stats()["forced_steps"] == 0


@pytest.mark.slow
def test_a_stratified_dewar_self_pressurizes_faster_than_the_equilibrium_limit():
    """Heat into the vapor through the dry wall only slowly condenses on a calm liquid."""
    fast, calm = _dewar(condensation_coefficient=1e5), _dewar()
    fast.run(120.0)
    calm.run(120.0)
    t = calm.temperature("D.bottom")
    assert calm.pressure("D") > fast.pressure("D") > 22 * PSI
    assert calm.pressure("D") > CP.PropsSI("P", "T", t, "Q", 0, "Nitrogen")
    assert calm.solver_stats()["forced_steps"] == 0


@pytest.mark.slow
def test_nitrous_blowdown_holds_near_vapor_pressure_and_cools():
    sim = Simulation(n2o_blowdown(), step_budget=BUDGET)
    p0, t0 = sim.pressure("K"), sim.temperature("K")
    assert p0 == pytest.approx(CP.PropsSI("P", "T", 293.15, "Q", 0, "NitrousOxide"), rel=0.02)
    sim.open("V")
    sim.run(4.0)
    assert sim.temperature("K") < t0 - 0.5  # evaporative cooling
    assert sim.pressure("K") == pytest.approx(CP.PropsSI("P", "T", sim.temperature("K"), "Q", 0, "NitrousOxide"),
                                              rel=0.02)
    assert 0.1 < sim.mass_flow("INJ") < 0.3
    assert sim.solver_stats()["forced_steps"] == 0


@pytest.mark.slow
@pytest.mark.parametrize("port", ["bottom", "top"])
def test_co2_bottle_drains_liquid_or_vapor_along_its_vapor_pressure(port):
    """A siphon (bottom) or vapor (top) draw from a saturated CO2 bottle at 20 C, about 830 psi."""
    s = System("co2")
    s.add("K", "tank", fluid="LCO2", volume="10 L", fill=0.8, temperature="20 C")
    s.add("V", "valve", cv=0.3, open_time="20 ms")
    s.add("INJ", "orifice", cda="10 mm2")
    s.add("ATM", "boundary", fluid="co2")
    s.connect(f"K.{port}", "V.in", length="0.3 m")
    s.connect("V.out", "INJ.in", length="0.5 m")
    s.connect("INJ.out", "ATM.port", length=0)
    sim = Simulation(s, step_budget=BUDGET)
    assert sim.pressure("K") == pytest.approx(CP.PropsSI("P", "T", 293.15, "Q", 0, "CO2"), rel=0.02)
    m0 = sim.mass("K")
    sim.open("V")
    sim.run(4.0)
    t = sim.temperature("K")
    assert t < 293.15 - 1.0  # evaporative cooling
    assert sim.pressure("K") == pytest.approx(CP.PropsSI("P", "T", t, "Q", 0, "CO2"), rel=0.02)
    drawn = (m0 - sim.mass("K")) / 4.0
    assert (0.15 < drawn < 0.3) if port == "bottom" else (0.05 < drawn < 0.15)
    assert sim.solver_stats()["forced_steps"] == 0


@pytest.mark.slow
def test_tank_wall_keeps_a_draining_nitrous_bottle_warmer():
    """A bottle's shell feeds heat into the boiling nitrous; it starts at the fluid's temperature."""
    out = {}
    for wall in (None, "15 kg"):
        s = System("bottle")
        kw = {"wall_mass": wall, "wall_material": "aluminum"} if wall else {}
        s.add("K", "tank", fluid="nitrous", volume="10 L", fill=0.8, temperature="20 C", **kw)
        s.add("V", "valve", cv=0.15)
        s.add("A", "boundary", fluid="nitrous")
        s.connect("K.bottom", "V.in")
        s.connect("V.out", "A.port")
        sim = Simulation(s, step_budget=BUDGET)
        if wall:  # on the liquid, which wets most of it
            assert sim.x[sim.net.NI[sim.node("K.liquid"), 3] + 2] == pytest.approx(293.15)
        m0 = sim.mass("K")
        sim.open("V")
        sim.run(20.0)
        t = sim.temperature("K.bottom")
        assert sim.pressure("K") == pytest.approx(CP.PropsSI("P", "T", t, "Q", 0, "NitrousOxide"), rel=0.02)
        out[wall] = (t, m0 - sim.mass("K"))
        assert sim.solver_stats()["forced_steps"] == 0
    assert out["15 kg"][0] > out[None][0] + 0.2
    assert out["15 kg"][1] == pytest.approx(out[None][1], rel=0.05)  # about the same nitrous drawn


@pytest.mark.slow
def test_ln2_chills_a_warm_line_until_liquid_reaches_the_end():
    """The line is one volume with the steel of 5 m of 1/2 in x 0.065 in tubing."""
    s = System("chill")
    s.add("TK", "tank", fluid="nitrogen", pressurant="nitrogen", volume="200 L", fill=0.8,
          pressure="60 psi", temperature="80 K")
    s.add("V1", "valve", cv=2.0, open_time="100 ms")
    s.add("L1", "volume", volume="0.35 L", wall_mass="2.3 kg", film_coefficient=2300)
    s.add("O1", "orifice", cda="20 mm2")
    s.add("A", "boundary", fluid="nitrogen")
    for a, b in [("TK.bottom", "V1.in"), ("V1.out", "L1.a"), ("L1.b", "O1.in"), ("O1.out", "A.port")]:
        s.connect(a, b)
    sim = Simulation(s, step_budget=BUDGET)
    i_wall = sim.net.node_names.index("L1")
    sx = sim.net.NI[i_wall, 3] + 2
    assert sim.x[sx] == pytest.approx(293.15)
    sim.open("V1")
    walls, tank = [], []
    for _ in range(6):
        sim.run(5.0)
        walls.append(sim.x[sx])
        tank.append(sim.mass("TK"))
    quality = []
    for _ in range(20):  # the last 10 s
        sim.run(0.5)
        quality.append(sim.quality("O1.in"))
    walls.append(sim.x[sx])
    tank.append(sim.mass("TK"))
    assert all(b < a for a, b in zip(walls, walls[1:], strict=False))  # the wall only cools
    assert walls[-1] < 130.0
    assert np.mean(quality) < 0.1  # liquid (or nearly) at the outlet by the end
    # the flow over the last 10 s: the outlet sputters as the liquid flashes, so one sample swings
    # 0.08-0.21 kg/s; vapor alone would be ~0.03. The unpressed tank's warm GN2 ullage cools on the LN2
    assert (tank[-2] - tank[-1]) / 10.0 > 0.13
    assert sim.solver_stats()["forced_steps"] < 60  # violent boiling in the first seconds


@pytest.mark.slow
def test_wet_dress_example_runs_cleanly():
    sim = Simulation(ln2_wet_dress(), step_budget=BUDGET)
    sim.open("V-P")
    sim.run(5.0)
    assert sim.read("PT-TK") > 100 * PSI
    sim.open("V-M")
    sim.run(10.0)
    assert sim.read("TC-INJ") < 90.0
    assert sim.read("TC-LINE") < 250.0
    assert 0.5 < sim.read("FM-LN2") < 1.5
    assert sim.solver_stats()["forced_steps"] == 0


@pytest.mark.slow
def test_vented_co2_bottle_freezes_at_its_triple_point_then_falls_to_ambient():
    """Liquid CO2 vented to the atmosphere cools to its triple point (60 psig), holds there
    while it freezes, then the dry ice sublimes down to 1 atm at -78.5 C."""
    s = System("co2 vent")
    s.add("K", "tank", fluid="LCO2", volume="20 L", fill=0.3, temperature="20 C")
    s.add("V", "valve", cv=1.5, open_time="20 ms")
    s.add("ATM", "boundary", fluid="co2")
    s.connect("K.top", "V.in", length="0.3 m", diameter="8 mm")
    s.connect("V.out", "ATM.port", length="0.3 m", diameter="8 mm")
    sim = Simulation(s, step_budget=BUDGET)
    sim.open("V")
    seen = []
    for _ in range(30):
        sim.run(5.0)
        seen.append(sim.pressure("K") / PSI - 14.7)
    assert min(seen) < 1.0  # used to stall at about 61 psig
    assert any(55 < p < 65 for p in seen)  # the triple-point plateau
    assert sim.temperature("K.liquid") == pytest.approx(194.7, abs=2.0)
    assert sim.mass("K") > 0.5  # dry ice left behind
    assert sim.solver_stats()["forced_steps"] == 0
