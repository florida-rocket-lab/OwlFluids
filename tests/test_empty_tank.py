"""An empty tank (fill 0) of any fluid: warm lines at the start, then filled, pressed and chilled."""
import CoolProp.CoolProp as CP
import pytest

from owlfluids.io.system import System
from owlfluids.sim.simulation import Simulation

PSI = 6894.757


def _run_tank(**tank):
    """A warm, empty 20 L nitrous run tank, filled at the bottom from a 750 psi nitrous bottle."""
    s = System("run tank")
    s.settings["sensor_noise"] = "off"
    s.add("OT", "tank", fluid="nitrous", volume="10 L", temperature="20 C", fill=0.9)
    s.add("FV", "valve", cv=0.3, actuator="solenoid")
    s.add("RT", "tank", fluid="nitrous", volume="20 L", **tank)
    s.add("VV", "valve", cv=0.3, actuator="solenoid")
    s.add("ATM", "boundary", fluid="nitrous")
    s.connect("OT.bottom", "FV.in")
    s.connect("FV.out", "RT.bottom")
    s.connect("RT.top", "VV.in")
    s.connect("VV.out", "ATM.port")
    s.sense("TS", "temperature", line=("FV.out", "RT.bottom"))
    return s


@pytest.mark.parametrize("tank", [{"fill": 0}, {"fill": 0, "temperature": "20 C"},
                                  {"pressure": "1 atm", "temperature": "20 C"},
                                  {"fill": 0, "pressurant": "nitrous"}],
                         ids=["fill-0", "fill-0-warm", "gas", "own-pressurant"])
def test_the_line_under_an_empty_tank_starts_warm(tank):
    """It holds the tank's warm gas, not liquid at the boiling point (-127 F for nitrous at 1 atm)."""
    sim = Simulation(_run_tank(**tank))
    sim.run(2.0)
    assert sim.read("TS") == pytest.approx(293.15, abs=2.0)
    assert sim._level("RT") < 1e-4


@pytest.mark.slow
def test_an_empty_nitrous_tank_fills_with_liquid_at_its_boiling_point_and_chills_as_it_vents():
    """What flashes as it comes in rises into the ullage; the liquid collects at the boiling point
    for the tank's pressure (it used to take the flash's energy and overheat past critical)."""
    sim = Simulation(_run_tank(fill=0))
    sim.open("FV")
    sim.run(20.0)
    assert sim._level("RT") > 0.05
    p, t = sim.pressure("RT"), sim.temperature("RT.bottom")
    t_boil = CP.PropsSI("T", "P", p, "Q", 0, "NitrousOxide")
    assert t == pytest.approx(t_boil, abs=3.0)
    # shut the fill and vent the vapor: the liquid boils and chills along its saturation line
    sim.close("FV")
    sim.open("VV")
    sim.run(20.0)
    p2, t2 = sim.pressure("RT"), sim.temperature("RT.bottom")
    assert p2 < 0.8 * p and t2 < t - 5.0
    assert t2 == pytest.approx(CP.PropsSI("T", "P", p2, "Q", 0, "NitrousOxide"), abs=3.0)


def test_nitrogen_presses_an_empty_nitrous_tank_through_its_own_lines():
    """The press line holds nitrous vapor and nitrogen: its friction is by what fills it, both gases
    (it was by the nitrous share alone, near nothing once purged, and the press stalled at 1 g/s)."""
    s = System("press")
    s.add("N2", "boundary", fluid="nitrogen", pressure="500 psi")
    s.add("PV", "valve", cv=0.3, actuator="solenoid")
    s.add("T1", "tee")
    s.add("RT", "tank", fluid="nitrous", volume="20 L", fill=0)
    s.connect("N2.port", "PV.in")
    s.connect("PV.out", "T1.a", length="1 m")
    s.connect("T1.b", "RT.top", length="1 m")
    sim = Simulation(s)
    sim.open("PV")
    sim.run(5.0)
    assert sim.pressure("RT") > 100 * PSI


@pytest.mark.slow
def test_one_nitrous_tank_fills_chills_then_presses_with_nitrogen_in_one_run():
    """A nitrous-only run tank (no pressurant) is filled from empty and chilled by venting, then
    nitrogen presses it through a check valve and a relief tee: the nitrogen stays nitrogen in
    its ullage, so the press is about as fast as on a tank set up with a nitrogen pressurant."""
    s = _run_tank(fill=0)
    s.add("N2", "tank", fluid="nitrogen", volume="66 L", pressure="2400 psig", temperature="20 C")
    s.add("PV", "valve", cv=0.5, actuator="solenoid")
    s.add("OR", "orifice", cda="10 mm2")
    s.add("CV", "check_valve", cv=0.5)
    s.add("T1", "tee")
    s.add("RV", "relief_valve", cda="44 mm2", set_pressure="1070 psig")
    s.add("RVA", "boundary", fluid="nitrogen")
    s.connect("N2.bottom", "PV.in")
    s.connect("PV.out", "OR.in")
    s.connect("OR.out", "CV.in")
    s.connect("CV.out", "T1.a")
    s.connect("T1.b", "RV.in")
    s.connect("RV.out", "RVA.port")
    s.connect("T1.c", "RT.top")
    sim = Simulation(s)
    assert any("RT: nitrogen can be pushed into its nitrous" in w for w in sim.net.warnings)
    sim.open("FV", "VV")
    sim.run(30.0)
    sim.close("FV")
    sim.run(10.0)
    sim.close("VV")
    sim.run(1.0)
    level, p0 = sim._level("RT"), sim.pressure("RT.top")
    assert level > 0.1
    sim.open("PV")
    sim.run(3.0)
    p3 = sim.pressure("RT.top")
    assert p3 - p0 > 300 * PSI  # the nitrogen is not counted as nitrous vapor
    assert sim._level("RT") == pytest.approx(level, abs=0.01)  # so it does not recondense into the liquid


@pytest.mark.parametrize("fluid", ["water", "ethanol", "nitrous", "oxygen"])
@pytest.mark.parametrize("pressurant", [None, "nitrogen"])
def test_a_tank_of_any_fluid_can_start_empty(fluid, pressurant):
    """fill 0 with no pressure: 1 atm of warm gas (air, for a liquid with no vapor of its own)."""
    s = System("empty")
    kw = {"pressurant": pressurant} if pressurant else {}
    s.add("TK", "tank", fluid=fluid, volume="10 L", fill=0, **kw)
    s.add("V", "valve", cv=0.5)
    s.add("A", "boundary", fluid=fluid)
    s.connect("TK.bottom", "V.in")
    s.connect("V.out", "A.port")
    sim = Simulation(s)
    sim.run(0.5)
    assert sim.pressure("TK") == pytest.approx(101325.0, rel=0.01)
    assert sim.temperature("TK.top") == pytest.approx(293.15, abs=2.0)
    assert sim._level("TK") < 1e-3


def test_an_empty_water_tank_fills_under_its_air():
    s = System("water")
    s.add("SUP", "boundary", fluid="water", pressure="30 psi")
    s.add("V", "valve", cv=0.5)
    s.add("TK", "tank", fluid="water", volume="10 L", fill=0)
    s.connect("SUP.port", "V.in")
    s.connect("V.out", "TK.bottom")
    sim = Simulation(s)
    sim.open("V")
    sim.run(10.0)
    assert 0.05 < sim._level("TK") < 0.9  # water collects; the trapped air compresses
    assert sim.pressure("TK.top") > 1.05 * 101325.0


@pytest.mark.slow
def test_an_empty_co2_tank_fills_near_equilibrium():
    """CO2 has no liquid at 1 atm, so an empty CO2 tank's liquid used to be held at a density
    from below the triple point (1285 kg/m3), and the vapor flashing off a bottom fill went
    to the ullage past the cold pool: the tank ran about 250 psi above the pressure its mass
    and energy hold, and a fill from a CO2 bottle stopped about 3x too soon (test data)."""
    import owlfluids.core.layout as L

    s = System("co2 fill")
    s.settings["sensor_noise"] = "off"
    s.add("OT", "tank", fluid="co2", volume="49.8 L", temperature="70 F", fill=0.85)
    s.add("FV", "valve", cv=0.69, actuator="solenoid")
    s.add("RT", "tank", fluid="co2", volume="33.35 L", diameter="7.928 in", temperature="70 F",
          pressure="1 atm", fill=0)
    s.connect("OT.bottom", "FV.in", length="1 m", diameter="0.3 in")
    s.connect("FV.out", "RT.bottom", length="1 m", diameter="0.3 in")
    sim = Simulation(s)
    net = sim.net
    ull, liq = net.comp_nodes["RT"]
    assert net.NF[liq, L.NF_RHOREF] < CP.PropsSI("D", "T", CP.PropsSI("Ttriple", "CO2"), "Q", 0, "CO2")
    # the tables' energy reference, from the bottle's saturated liquid
    b = sim.node("OT.bottom")
    sx = net.NI[b, L.N_SX]
    off = sim.x[sx + 1] / sim.x[sx] - CP.PropsSI("U", "T", sim.temperature("OT.bottom"), "Q", 0, "CO2")
    sim.open("FV")
    sim.run(15.0)
    m = u = 0.0
    for k in (ull, liq):
        sx = net.NI[k, L.N_SX]
        m += sim.x[sx]
        u += sim.x[sx + 1]
    p_eq = CP.PropsSI("P", "D", m / 0.03335, "U", u / m - off, "CO2")
    assert m > 3.0
    assert sim.pressure("RT") == pytest.approx(p_eq, rel=0.15)
