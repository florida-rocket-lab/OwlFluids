"""Headless simulation: build a network, command valves, advance time, read sensors.

This is the scripting API that tests use directly. ``Simulation`` runs as fast as
the CPU allows; ``owlfluids.sim.realtime`` paces the same object to the wall clock.

    sim = Simulation.from_file("examples/gn2_blowdown.yaml")
    sim.open("V-1")
    sim.run_until(lambda s: s.read("PT-1") < 500 * PSI, timeout=60)
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .. import units
from ..components import get_type
from ..core import kernel
from ..core import layout as L
from ..core.network import Network, build_network
from ..fluids import props
from ..io.system import OLD_TANK_PORT, TANK_PORTS, System, tank_side_port
from . import sensors as sensor_model

HELD_NOTICE = 0.05  # s of held steps before the simulation says it has stopped advancing
MIN_BUDGET = 8.0  # smallest work per step: one Jacobian and two Newton iterations

SENSOR_TYPES = ("pressure", "temperature", "mass_flow", "valve_position", "quality", "density", "mass",
                "wall_temperature", "level")
PART_SENSORS = ("level", "mass", "valve_position", "wall_temperature")  # see core/lines.py


class Simulation:
    def __init__(self, system: System, seed: int | None = None, step_budget: float | None = None):
        """``step_budget``: work per step in right-hand-side evaluations; by default the
        system's ``step_budget`` setting, and when that is "auto" it is timed on this machine
        (see ``_step_budget``). Give a number for runs that must come out the same on every
        machine. ``seed``: sensor noise seed (default: the
        system's ``noise_seed`` setting); every reset restarts the same noise."""
        self.system = system
        if step_budget is None:
            setting = str(system.setting("step_budget")).strip().lower()
            step_budget = None if setting in ("auto", "", "none") else float(setting)
        self._fixed_budget = step_budget
        self.net: Network = build_network(system)
        self.dt = self.net.dt
        self.seed = int(system.setting("noise_seed") if seed is None else seed)
        self.realistic = str(system.setting("sensor_noise")).strip().lower() not in ("off", "false", "none", "0")
        self._regs = {}  # regulator id -> (its link, each behavior's size and whether it starts on)
        for c in system.components:
            ct = get_type(c.type)
            if ct.type_name == "regulator":
                self._regs[c.id] = (self.net.comp_links[c.id][0], ct.behaviors(c))
        self._alloc()
        self.reset()

    @classmethod
    def from_file(cls, path: str | Path, **kw) -> Simulation:
        return cls(System.load(path), **kw)

    # ------------------------------------------------------------------ setup
    def _alloc(self) -> None:
        net = self.net
        n = net.n_states
        nn, nl = net.NI.shape[0], net.LI.shape[0]
        self.W = np.zeros((nn, kernel.N_W))
        self._init_scratch()
        self.nout = np.zeros((nn, L.N_NO))
        self.lout = np.zeros((nl, L.N_LO))
        self.FN = np.full((nl, 4), -1, dtype=np.int64)
        self.FV = np.zeros((nl, kernel.N_FV))
        self.NS = np.zeros((nn, 3))
        self.jvals = np.zeros(len(net.col_rows))
        self.f0 = np.zeros(n)
        self.st = (net.col_ptr, net.col_rows, net.color_ptr, net.color_cols, net.sowner, net.nl_ptr, net.nl_idx)
        self.sc = (np.zeros(n), np.zeros(n), np.zeros(nn, dtype=np.int64), np.zeros(nl, dtype=np.int64),
                   np.zeros(nn, dtype=np.int64), np.zeros(nl, dtype=np.int64), np.zeros((nn, kernel.N_W)),
                   np.zeros(4, dtype=np.int64), np.zeros(kernel.N_FV), np.zeros(3), np.zeros(1, dtype=np.int64),
                   net.xscale.copy(), np.zeros(n), np.zeros(nn),
                   np.zeros(n, dtype=np.int64), np.zeros(nn, dtype=np.int64), np.zeros((nn, 4)), np.zeros((nl, 2)),
                   np.zeros(n))
        # linear algebra: the banded fallback's order, band and pivots, then the sparse LU's
        # plan, factors and scratch, and which of the two holds the factors (and how often
        # the banded one had to)
        self.la = (net.iperm, net.kl, net.ku, np.zeros((n, 2 * net.kl + net.ku + 1)), np.zeros(n, dtype=np.int64),
                   net.sparse.arrays(), np.zeros(net.sparse.nnz), np.zeros(n), np.zeros(n),
                   np.zeros(2, dtype=np.int64))
        self.bvec = np.zeros(n)
        self.xnew = np.zeros(n)
        self._empty_h = np.zeros((0, max(nn, 1)))
        self._empty_l = np.zeros((0, max(nl, 1)))
        self.fl = self.net.fluids.arrays()
        self.rhs_seconds = 0.0
        self.step_budget = float(self._fixed_budget) if self._fixed_budget else self._step_budget()
        # nodes whose fluid uses the property tables, which stop at tables.T_MAX
        from ..fluids import tables
        from ..fluids.registry import MODEL_TABLE

        table_node = (net.fluids.model[net.NI[:, L.N_FLUID]] == MODEL_TABLE) & (net.NI[:, L.N_KIND] != L.NODE_BOUNDARY)
        self._t_limit = np.where(table_node, tables.T_MAX - 1.0, np.inf)

    def _init_scratch(self) -> None:
        # a mixed node's volume split starts from the network's initial one
        mixed = self.net.NI[:, L.N_GX] >= 0
        for j, cols in enumerate(((kernel.W_U, kernel.W_U0), (kernel.W_LT, kernel.W_LT0), (kernel.W_T, kernel.W_T0),
                                  (kernel.W_REG, kernel.W_REG0))):
            for c in cols:
                self.W[mixed, c] = self.net.mix_init[mixed, j]

    def _step_budget(self, share: float = 0.35) -> float:
        """Work one step may spend, in right-hand-side evaluations.

        Sized so a step uses at most ``share`` of dt on this machine: one
        evaluation is timed when the simulation is built, and a Newton iteration
        costs about 1.5 evaluations once the linear solve is counted. A slower CPU
        gets a smaller budget (more forced steps) rather than falling behind real time.
        """
        net = self.net
        args = (net.x0.copy(), self.f0, net.NI, net.NF.copy(), net.LI, net.LF, net.LV.copy(), self.fl,
                self.W, self.nout, self.lout, self.FN, self.FV, self.NS)
        kernel.rhs(*args)  # compile
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(20):
                kernel.rhs(*args)
            runs.append((time.perf_counter() - t0) / 20)
        # the median, not the best: leaves margin when other threads (GUI, Synnax) share the CPU
        self.rhs_seconds = cost = sorted(runs)[len(runs) // 2]
        budget = share * self.dt / (1.5 * max(cost, 1e-9))
        if budget < MIN_BUDGET:
            # below this a step cannot build a Jacobian and still iterate: the floor holds,
            # so hard transients can run behind the wall clock on this machine
            self._slow_note = (f"this computer is too slow to guarantee real time for this system: a step costs "
                               f"{1.5 * cost * MIN_BUDGET / self.dt:.0%} of its time at the smallest work budget; "
                               "hard transients may run behind the clock")
        return float(min(max(budget, MIN_BUDGET), 1000.0))

    def reset(self) -> None:
        """Back to the initial conditions of the system."""
        net = self.net
        self.x = net.x0.copy()
        self._init_scratch()
        self.LV = net.LV.copy()
        self.LF = net.LF.copy()  # regulator setpoints change during a run
        self.NF = net.NF.copy()
        self.t = 0.0
        self._t_goal = 0.0
        self.steps = 0
        self.ctl = np.zeros(16)
        self.ctl[1] = -1.0
        self.ctl[4] = 2.0  # a whole Jacobian to start
        self.ctl[9] = self.step_budget
        self.stats = np.zeros(7)
        self._held_since = None  # when the solver started holding the state, while it does
        self._held_said = False
        self.notices: list[str] = []  # physics the model cannot represent, newest last
        if getattr(self, "_slow_note", None):
            self.notices.append(self._slow_note)
        self._limited = np.zeros(self.net.NI.shape[0], dtype=bool)
        self.rng = np.random.default_rng(self.seed)
        self._sensors = {}
        for s in self.system.sensors:
            st = _SensorState(s, self._sensor_source(s))
            st.lag = s.lag if s.lag is not None else (sensor_model.default_lag(s.type) if self.realistic else 0.0)
            st.modelled = s.noise is None and self.realistic
            st.links = self._sensor_links(st)
            self._sensors[s.id] = st
        self._advance(0)
        for st in self._sensors.values():
            st.value = st.held = self._raw(st)
            self._sample_noise(st)
        self._reg_on = {r: {b: on for b, (_, on) in spec.items()} for r, (_, spec) in self._regs.items()}
        for k, _ in self._regs.values():
            self._inlet_reference(k)

    # ------------------------------------------------------------------ time
    def step(self, n: int = 1) -> None:
        self._advance(n)

    def run(self, duration: float, chunk: float = 0.01) -> None:
        """Advance simulated time by ``duration`` seconds.

        Time moves in whole steps of dt. What a duration leaves over carries to the next
        call, so many runs shorter than a step still add up (a loop of run(dt / 4) takes
        a step every fourth call rather than never moving).
        """
        goal = max(self._t_goal, self.t) + units.parse(duration, "time")
        steps = int(math.floor((goal - self.t) / self.dt + 1e-6))
        self._t_goal = goal
        per = max(1, int(round(chunk / self.dt)))
        while steps > 0:
            k = min(per, steps)
            self._advance(k)
            steps -= k

    def run_until(self, predicate: Callable[[Simulation], bool], timeout: float, chunk: float = 0.001) -> bool:
        """Advance until ``predicate(sim)`` is true; False if ``timeout`` (s) passes first."""
        end = self.t + units.parse(timeout, "time")
        per = max(1, int(round(chunk / self.dt)))
        while self.t < end - 1e-12:
            if predicate(self):
                return True
            self._advance(per)
        return bool(predicate(self))

    def _advance(self, n: int) -> None:
        net = self.net
        held0 = self.stats[6]
        kernel.advance(self.x, n, self.dt, net.NI, self.NF, net.LI, self.LF, self.LV, self.fl, self.W,
                       self.nout, self.lout, self.FN, self.FV, self.NS, net.xscale, self.st, self.sc,
                       self.la, self.jvals, self.f0, self.bvec, self.xnew,
                       self.ctl, self.stats,
                       self._empty_h, self._empty_h, self._empty_l, 0)
        self.t = (self.steps + n) * self.dt
        self.steps += n
        hot = self.nout[:, L.O_T] >= self._t_limit
        if hot.any() and (hot & ~self._limited).any():
            for i in np.nonzero(hot & ~self._limited)[0]:
                self.notices.append(f"{self.net.node_names[i]} reached the {self._t_limit[i] + 1:.0f} K limit of the "
                                    "property tables at t = {:.3f} s; hotter gas reads too cold and at too low a "
                                    "pressure".format(self.t))
            self._limited |= hot
        if n:
            self._check_held(n, held0)
            mdot = self.lout[:, L.LO_MDOT]
            for st in self._sensors.values():
                flow = sensor_model.flow_factor(float(np.abs(mdot[st.links]).sum()) / 2) if len(st.links) else 0.0
                if st.update(self._raw(st), n * self.dt, self.t, flow):
                    self._sample_noise(st)

    def _check_held(self, n: int, held0: float) -> None:
        """Say so when the solver stops moving: a step it can neither converge nor force onto a
        physical state is held, and a run of them freezes every value while time runs on. An
        automated test would otherwise read the flat lines as a steady state."""
        held = self.stats[6] - held0
        if held >= 0.5 * n:
            if self._held_since is None:
                self._held_since = self.t - n * self.dt
            elif self.t - self._held_since >= HELD_NOTICE and not self._held_said:
                self._held_said = True
                self.notices.append(f"the solver has not been able to advance the state since "
                                    f"t = {self._held_since:.3f} s: every value is frozen since then and is not "
                                    "a result (see solver_stats()['held_steps'])")
        elif held == 0:
            if self._held_said:
                self.notices.append(f"the solver is advancing again at t = {self.t:.3f} s, after holding the state "
                                    f"from t = {self._held_since:.3f} s")
            self._held_since = None
            self._held_said = False

    @property
    def substeps(self) -> int:
        return int(self.stats[0])

    def solver_stats(self) -> dict:
        """Counters since reset: sub-steps, Newton iterations, Jacobians, failed and forced steps, steps
        taken without converging, and steps whose state was held (not advanced at all)."""
        s = self.stats
        return {"steps": self.steps, "substeps": int(s[0]), "newton_iterations": int(s[1]),
                "jacobians": int(s[2]), "failed_substeps": int(s[3]), "forced_steps": int(s[4]),
                "unconverged": int(s[5]), "held_steps": int(s[6])}

    # ------------------------------------------------------------------ commands
    def valves(self) -> list[str]:
        return list(self.net.valves)

    def automated_valves(self) -> list[str]:
        """Valves automation may command (Synnax): every valve but the manual ones."""
        return [v for v in self.net.valves if get_type(self.system.component(v).type).automated]

    def manual_valves(self) -> list[str]:
        """Hand valves, worked by the operator from the valve panel only."""
        return [v for v in self.net.valves if not get_type(self.system.component(v).type).automated]

    def regulators(self) -> list[str]:
        return [c.id for c in self.system.components if get_type(c.type).type_name == "regulator"]

    def setpoint(self, regulator: str) -> float:
        """A regulator's outlet setpoint now, Pa absolute."""
        return float(self.LF[self._regulator(regulator), L.LF_P1])

    def set_setpoint(self, regulator: str, pressure) -> None:
        """Turn a regulator's knob: its new outlet setpoint (absolute; text with units, or Pa)."""
        k = self._regulator(regulator)
        self.LF[k, L.LF_P1] = max(units.parse(pressure, "pressure"), 0.0)
        self._inlet_reference(k)

    def regulator_behaviors(self, regulator: str) -> dict[str, bool]:
        """Which of a regulator's droop, lockup, creep and supply_effect are on now."""
        self._regulator(regulator)
        return dict(self._reg_on[regulator])

    def set_regulator_behavior(self, regulator: str, behavior: str, on: bool = True) -> None:
        """Turn one of a regulator's behaviors on or off during a run (its size comes from the system file).

        ``behavior``: droop (off: an ideal regulator), lockup (the outlet climbs above setpoint as the
        flow stops), creep (a leaking seat lets a dead-ended outlet rise toward the inlet) or
        supply_effect (the outlet rises as the inlet falls, from the inlet pressure now).
        """
        k = self._regulator(regulator)
        spec = self._regs[regulator][1]
        if behavior not in spec:
            raise KeyError(f"no regulator behavior {behavior!r}; behaviors: {', '.join(spec)}")
        on = bool(on)
        if behavior == "supply_effect" and on and not self._reg_on[regulator][behavior]:
            self._inlet_reference(k)  # it holds the setpoint now, and drifts as the inlet moves
        if behavior == "droop" and on:
            self.LV[k, L.V_BIAS] = 0.0  # the reset lets go: the droop is back at once
        self._reg_on[regulator][behavior] = on
        now = {b: (size, self._reg_on[regulator][b]) for b, (size, _) in spec.items()}
        (self.LF[k, L.LF_P2], self.LF[k, L.LF_LOCK], self.LF[k, L.LF_LEAK], self.LF[k, L.LF_SPE],
         self.LF[k, L.LF_RESET]) = get_type("regulator").columns(now)

    def _inlet_reference(self, k: int) -> None:
        """The supply pressure effect counts from the regulator's inlet pressure now."""
        self.LF[k, L.LF_PREF] = self.nout[self.net.LI[k, L.L_A], L.O_P]

    def _regulator(self, regulator: str) -> int:
        links = self.net.comp_links.get(regulator, [])
        if not links or self.net.LI[links[0], L.L_CTRL] != L.CTRL_REGULATOR:
            raise KeyError(f"no regulator {regulator!r}; regulators: {', '.join(self.regulators())}")
        return links[0]

    def command(self, valve: str, position) -> None:
        """Command a valve: True/"open", False/"closed", or a position 0-1."""
        k = self._valve(valve)
        if isinstance(position, str):
            position = {"open": 1.0, "opened": 1.0, "close": 0.0, "closed": 0.0}[position.lower()]
        self.LV[k, L.V_CMD] = min(max(float(position), 0.0), 1.0)

    def set_position(self, valve: str, position: float) -> None:
        """Put a valve at ``position`` at once, skipping its stroke (a measured position from hardware)."""
        k = self._valve(valve)
        p = min(max(float(position), 0.0), 1.0)
        self.LV[k, L.V_CMD] = p
        self.LV[k, L.V_POS] = p
        a = int(self.LV[k, L.V_AIR])
        if a >= 0:
            # the measured valve has its actuator charged or vented to match, so it stays there
            no = self.LV[a, L.V_NO] > 0.5
            f = 1.0 - p if no else p
            p_lo = units.ATM + self.net.LF[a, L.LF_P1]
            p_hi = units.ATM + self.net.LF[a, L.LF_P2]
            self.LV[a, L.V_PACT] = units.ATM if f <= 0.0 else p_lo + f * (p_hi - p_lo)
            self.LV[k, L.V_TGT] = p

    def open(self, *valves: str) -> None:
        for v in valves:
            self.command(v, 1.0)

    def close(self, *valves: str) -> None:
        for v in valves:
            self.command(v, 0.0)

    def valve_command(self, valve: str) -> float:
        return float(self.LV[self._valve(valve), L.V_CMD])

    def valve_position(self, valve: str) -> float:
        return float(self.LV[self._valve(valve), L.V_POS])

    def actuator_pressure(self, valve: str) -> float | None:
        """Absolute pressure (Pa) in a pneumatic valve's actuator; None for a valve without an air supply."""
        k = self.net.actuators.get(valve)
        if k is None:
            self._valve(valve)
            return None
        return float(self.LV[k, L.V_PACT])

    def air_draw(self, valve: str) -> float:
        """Mass flow (kg/s) a pneumatic valve's actuator is drawing from its supply now."""
        k = self.net.actuators.get(valve)
        return 0.0 if k is None else float(self.LV[k, L.V_Q])

    def burst_disks(self) -> list[str]:
        return list(self.net.bursts)

    def burst(self, disk: str) -> bool:
        """Whether a burst disk has ruptured (it stays open until a reset)."""
        k = self.net.bursts.get(disk)
        if k is None:
            raise KeyError(f"no burst disk {disk!r}; burst disks: {', '.join(self.net.bursts)}")
        return bool(self.LV[k, L.V_CMD] > 0.5)

    def pumps(self) -> list[str]:
        return list(self.net.pumps)

    def pump_running(self, pump: str) -> bool:
        """Whether a pump's pressure switch has it on."""
        if pump not in self.net.pumps:
            raise KeyError(f"no pump {pump!r}; pumps: {', '.join(self.net.pumps)}")
        return bool(self.LV[self.net.pumps[pump], L.V_CMD] > 0.5)

    def set_boundary(self, comp: str, pressure=None, temperature=None) -> None:
        """Change a pressure boundary during a run (a supply regulator setting, say)."""
        self.apply_boundary(self.boundary_state(comp, pressure, temperature))

    def boundary_state(self, comp: str, pressure=None, temperature=None) -> tuple:
        """Validate a boundary change and work out its state, without applying it."""
        nodes = self.net.comp_nodes.get(comp, [])
        i = next((i for i in nodes if self.net.NI[i, L.N_KIND] == L.NODE_BOUNDARY), None)
        if i is None:
            raise KeyError(f"{comp} is not a pressure boundary")
        p = units.parse(pressure, "pressure") if pressure is not None else float(self.NF[i, L.NF_BP])
        t = units.parse(temperature, "temperature") if temperature is not None else float(self.NF[i, L.NF_BT])
        rho, u = self.net.fluids.rho_u_from_pt(int(self.net.NI[i, L.N_FLUID]), p, t)
        return i, p, t, rho, u

    def apply_boundary(self, state: tuple) -> None:
        i, p, t, rho, u = state
        self.NF[i, L.NF_BP], self.NF[i, L.NF_BT], self.NF[i, L.NF_BRHO], self.NF[i, L.NF_BU] = p, t, rho, u

    def _valve(self, valve: str) -> int:
        try:
            return self.net.valves[valve]
        except KeyError:
            raise KeyError(f"no commandable valve {valve!r}; valves: {', '.join(self.net.valves)}") from None

    # ------------------------------------------------------------------ reading
    def node(self, ref: str) -> int:
        """Node index for "COMP.port", or "COMP" (its first volume; for a line, the point it joins)."""
        net = self.net
        if ref in net.port_nodes:
            return net.port_nodes[ref]
        if ref in net.node_names:
            return net.node_names.index(ref)
        if net.comp_nodes.get(ref):
            return net.comp_nodes[ref][0]
        if f"{ref}.in" in net.port_nodes:
            return net.port_nodes[f"{ref}.in"]
        cid, _, port = ref.rpartition(".")
        if port in TANK_PORTS and f"{cid}.{TANK_PORTS[port]}" in net.port_nodes:  # an old pressurized tank's port
            return net.port_nodes[f"{cid}.{TANK_PORTS[port]}"]
        if port == OLD_TANK_PORT:  # an old tank side port
            try:
                c = self.system.component(cid)
            except KeyError:
                c = None
            if c is not None and c.type == "tank":
                return net.port_nodes[f"{cid}.{tank_side_port(c.params)}"]
        raise KeyError(f"no node {ref!r}")

    def link(self, ref: str) -> int:
        net = self.net
        if ref in net.link_names:
            return net.link_names.index(ref)
        if ref in net.comp_links:
            ks = net.comp_links[ref]
            return ks[len(ks) // 2]
        raise KeyError(f"no flow element {ref!r}")

    def pressure(self, ref: str) -> float:
        return float(self.nout[self.node(ref), L.O_P])

    def temperature(self, ref: str) -> float:
        return float(self.nout[self.node(ref), L.O_T])

    def quality(self, ref: str) -> float:
        return float(self.nout[self.node(ref), L.O_X])

    def density(self, ref: str) -> float:
        return float(self.nout[self.node(ref), L.O_RHO])

    def mass(self, ref: str) -> float:
        """Fluid mass in a component's volumes (both regions for a tank with a pressurant)."""
        if ref in self.net.comp_nodes:
            return float(sum(self.nout[i, L.O_M] for i in self.net.comp_nodes[ref]))
        return float(self.nout[self.node(ref), L.O_M])

    def total_mass(self) -> float:
        """All the fluid the system holds: its tanks and volumes, and its lines."""
        held = self.net.NI[:, L.N_KIND] != L.NODE_BOUNDARY
        return float(self.nout[held, L.O_M].sum())

    def line_mass(self) -> float:
        """The fluid in the lines (junctions between parts), not in any tank or volume."""
        return float(sum(self.nout[i, L.O_M] for i, o in enumerate(self.net.node_owner)
                         if not o and self.net.NI[i, L.N_KIND] != L.NODE_BOUNDARY))

    def mass_flow(self, ref: str) -> float:
        return float(self.lout[self.link(ref), L.LO_MDOT])

    def read(self, sensor: str) -> float:
        """Sensor value in SI units, with its lag, sample rate and noise applied."""
        st = self._sensors.get(sensor)
        if st is None:
            raise KeyError(f"no sensor {sensor!r}; sensors: {', '.join(self._sensors)}")
        return float(st.reading)

    def _sample_noise(self, st) -> None:
        """Noise is drawn once per sample, so repeated reads agree and runs repeat exactly."""
        v = st.held
        sd = sensor_model.sigma(st.spec.type, v, st.rate, st.flow) if st.modelled else (st.spec.noise or 0.0)
        st.reading = v + self.rng.normal(0.0, sd) if sd > 0 and math.isfinite(v) else v

    def sensors(self) -> dict[str, float]:
        return {k: self.read(k) for k in self._sensors}

    def read_clean(self, sensor: str) -> float:
        """Sensor value in SI units with its lag and sample rate but no noise, for display."""
        st = self._sensors.get(sensor)
        if st is None:
            raise KeyError(f"no sensor {sensor!r}; sensors: {', '.join(self._sensors)}")
        return float(st.held)

    def clean_sensors(self) -> dict[str, float]:
        return {k: self.read_clean(k) for k in self._sensors}

    def snapshot(self) -> dict:
        """Every node and link value, for plots and logs."""
        net = self.net
        return {
            "t": self.t,
            "nodes": {name: {"p": self.nout[i, L.O_P], "t": self.nout[i, L.O_T], "x": self.nout[i, L.O_X],
                             "rho": self.nout[i, L.O_RHO], "m": self.nout[i, L.O_M]}
                      for i, name in enumerate(net.node_names)},
            "links": {name: {"mdot": self.lout[k, L.LO_MDOT], "open": self.lout[k, L.LO_OPEN]}
                      for k, name in enumerate(net.link_names)},
            "sensors": self.sensors(),
            "valves": {v: self.valve_position(v) for v in net.valves},
        }

    # ------------------------------------------------------------------ sensors
    def _sensor_source(self, s) -> tuple[str, int]:
        if s.type not in SENSOR_TYPES:
            raise ValueError(f"sensor {s.id}: unknown type {s.type!r}; types: {', '.join(SENSOR_TYPES)}")
        if s.line or not s.at:
            return self._line_source(s)
        if s.type == "mass_flow":
            terms = self.net.port_flows.get(s.at)
            if terms:  # on a line, at one of its ports
                return "flow", (np.array([k for k, _ in terms], dtype=np.int64), np.array([g for _, g in terms]))
            if "." in s.at and s.at not in self.net.link_names:
                raise ValueError(f"sensor {s.id}: no flow can be read at {s.at} (a tee's ports are all one point, "
                                 "and a flow needs a valve, orifice, fitting or pump on the line)")
            return "link", self.link(s.at)
        if s.type == "valve_position":
            # on a pump it reads how far it has spun up (0 stopped, 1 running)
            return "valve", self.net.pumps[s.at] if s.at in self.net.pumps else self._valve(s.at)
        if s.type == "mass":
            return "mass", 0
        if s.type == "level":
            return "level", self._level_source(s)
        return "node", self.node(s.at)

    def _line_source(self, s) -> tuple[str, object]:
        """A sensor placed on a line: the line's node, or the flow along it (see core/lines.py).
        One on no line, or where nothing can be read, reads nothing (NaN) and says why."""
        line = self.system.line_of(s)
        why = None
        if s.type in PART_SENSORS:
            why = f"a {s.type.replace('_', ' ')} sensor belongs on a part; give it one"
        elif line is None:
            why = "it is on no line; put it on one"
        elif s.type == "mass_flow":
            terms = self.net.line_flows.get(line)
            if terms is not None:
                sign = 1.0 if line == tuple(s.line) else -1.0
                return "flow", (np.array([k for k, _ in terms], dtype=np.int64),
                                np.array([sign * g for _, g in terms], dtype=float))
            why = (f"the line {line[0]} -- {line[1]} has length 0, so it is no line of its own; give it a "
                   "length, or move the meter to a line into or out of a valve, orifice or fitting")
        elif line[0] in self.net.port_nodes:
            # a line has a point at each end: the sensor reads the one it sits nearer, or with no
            # place of its own, the end at a tank or volume (else the first)
            if s.along is not None:
                end = s.line[1] if s.along > 0.5 else s.line[0]
            else:
                held = [r for r in s.line if self.net.node_owner[self.net.port_nodes.get(r, 0)]
                        and self.net.NI[self.net.port_nodes.get(r, 0), L.N_KIND] != L.NODE_BOUNDARY]
                end = held[0] if len(held) == 1 else s.line[0]
            return "node", self.net.port_nodes.get(end, self.net.port_nodes[line[0]])
        else:
            why = f"nothing on the line {line[0]} -- {line[1]} holds fluid"
        msg = f"sensor {s.id} reads nothing: {why}"
        if msg not in self.net.warnings:
            self.net.warnings.append(msg)
        return "none", 0

    def _level_source(self, s) -> int:
        comp = s.at.split(".")[0]
        nodes = self.net.comp_nodes.get(comp, [])
        ctype = next((c.type for c in self.system.components if c.id == comp), None)
        if ctype != "tank" or not nodes:
            raise ValueError(f"sensor {s.id}: a level sensor goes on a tank, not {s.at!r}")
        return nodes[0]

    def _sensor_links(self, st) -> np.ndarray:
        """Links next to a pressure sensor's node, whose flow makes the reading noisier."""
        kind, idx = st.source
        if kind != "node" or st.spec.type != "pressure":
            return np.zeros(0, dtype=np.int64)
        net = self.net
        return net.nl_idx[net.nl_ptr[idx]:net.nl_ptr[idx + 1]]

    def _level(self, comp: str) -> float:
        """Liquid volume fraction 0-1 of a tank."""
        nodes = self.net.comp_nodes[comp]
        o = self.nout
        if len(nodes) > 1:  # tank with a pressurant: ullage, then liquid
            vol = self.net.NF[nodes[0], L.NF_VOL]
            liq = nodes[1]
            return min(max(o[liq, L.O_M] / max(o[liq, L.O_RHO], 1e-9) / vol, 0.0), 1.0)
        i = nodes[0]
        return self.liquid_fraction(i, float(o[i, L.O_T]), float(o[i, L.O_X]), float(o[i, L.O_RHO]))

    def liquid_fraction(self, i: int, t: float, x: float, rho: float) -> float:
        """Liquid volume fraction 0-1 of single-fluid node ``i`` at temperature, quality code and density."""
        f = int(self.net.NI[i, L.N_FLUID])
        if self.net.fluids.models[f] != "table":  # an ideal gas, or a liquid that never boils here
            return 1.0 if math.isfinite(x) and x <= 0.0 else 0.0
        fl = self.fl
        # the saturation table, not CoolProp: this runs on the runner thread every chunk
        sat = props.saturation(f, t, fl[0], fl[1], fl[7], fl[8])
        if not sat[8] or not math.isfinite(x) or x >= 1.0:  # supercritical or all vapor: no liquid level
            return 0.0
        if x <= 0.0:
            return 1.0
        return min(max((1.0 - x) * rho / sat[1], 0.0), 1.0)

    def _raw(self, st) -> float:
        kind, idx = st.source
        t = st.spec.type
        if kind == "none":
            return math.nan
        if kind == "link":
            return float(self.lout[idx, L.LO_MDOT])
        if kind == "flow":
            links, signs = idx
            return float(signs @ self.lout[links, L.LO_MDOT])
        if kind == "valve":
            return float(self.LV[idx, L.V_POS])
        if kind == "mass":
            return self.mass(st.spec.at)
        if kind == "level":
            return self._level(st.spec.at.split(".")[0])
        col = {"pressure": L.O_P, "temperature": L.O_T, "quality": L.O_X, "density": L.O_RHO,
               "wall_temperature": L.O_TW}[t]
        return float(self.nout[idx, col])


class _SensorState:
    def __init__(self, spec, source):
        self.spec = spec
        self.source = source
        self.value = 0.0
        self.held = 0.0
        self.next_sample = 0.0
        self.lag = 0.0
        self.modelled = False
        self.links = None
        self.rate = 0.0  # d(reading)/dt, for transient noise
        self.flow = 0.0  # 0-1, flow past the sensor
        self.reading = 0.0  # held value plus noise: what read() returns

    def update(self, raw: float, elapsed: float, t: float, flow: float = 0.0) -> bool:
        """Advance the lag; True when a new sample was taken."""
        before = self.value
        if self.lag > 0:
            self.value += (1.0 - math.exp(-elapsed / self.lag)) * (raw - self.value)
        else:
            self.value = raw
        if elapsed > 0 and math.isfinite(self.value) and math.isfinite(before):
            self.rate = (self.value - before) / elapsed
        self.flow = flow
        if self.spec.rate <= 0:
            self.held = self.value
            return True
        if t + 1e-12 >= self.next_sample:
            self.held = self.value
            self.next_sample = t + 1.0 / self.spec.rate
            return True
        return False
