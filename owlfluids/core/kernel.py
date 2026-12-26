"""The compiled time-stepping kernel.

State vector ``x``: for every non-boundary node its mass ``m`` and total internal
energy ``U`` (plus wall temperature when the node has a wall). Lines are not
modelled: every link (orifice, valve, fitting, regulator) is quasi-steady, its
flow an algebraic function of the node states on either side.

Each step is backward Euler, solved by chord Newton iterations

    (I - dt J) dx = -(x_k - x_n - dt f(x_k))

on a Jacobian ``J`` that is reused while iterations converge quickly. ``J`` is
built by finite differences, perturbing groups of structurally independent
states together (graph colouring) and re-evaluating only the nodes and links
they touch; a refresh remakes only the columns around the nodes and links that
have moved since they were made. The system is solved with a sparse LU on an
elimination order planned when the network is built (``sparse_lu``), or with a
banded LU with pivoting after a reverse Cuthill-McKee ordering when a sparse pivot
cannot be trusted. Newton starts from the last step carried on when it can. Every
Newton update conserves mass and energy exactly, because each link moves what it
takes from one node into another.

Purges: a node that a purge gas can reach as well as its own fluid also carries the
gas's mass (the state after its others); its energy state is that of both. The two
share the volume at one pressure and temperature, each in its own part of it.
Outflow is homogeneous: each species leaves in proportion to its mass, carrying its
own enthalpy. The purge gas is an ideal gas on its fluid's energy reference (see
``registry.P_OFF``).
"""

from __future__ import annotations

import math

import numba as nb

from ..fluids.props import hem_flux, saturation, state, tsat
from ..fluids.props import psat as _psat
from ..fluids.registry import (
    I_CV,
    I_GAMMA,
    I_MU,
    I_R,
    L_CV,
    L_K,
    L_MU,
    L_PREF,
    L_PSAT,
    L_RHO0,
    L_T0,
    L_U0,
    MODEL_IDEAL,
    MODEL_LIQUID,
    MODEL_TABLE,
    P_CPA,
    P_OFF,
)
from ..fluids.tables import N_SAT, S_PSAT
from . import sparse_lu
from .layout import (
    CTRL_AIR,
    CTRL_BURST,
    CTRL_CHECK,
    CTRL_LINE,
    CTRL_PUMP,
    CTRL_REGULATOR,
    CTRL_RELIEF,
    CTRL_VALVE,
    DRAW_LIQUID,
    DRAW_MIX,
    DRAW_VAPOR,
    L_A,
    L_B,
    L_CTRL,
    L_DRAWA,
    L_DRAWB,
    L_SX,
    LF_CDA,
    LF_LEAK,
    LF_LOCK,
    LF_P1,
    LF_P2,
    LF_PREF,
    LF_RESET,
    LF_SPE,
    LINE_ROUGHNESS,
    LO_MDOT,
    LO_OPEN,
    N_FLUID,
    N_GAS,
    N_GX,
    N_KIND,
    N_PARTNER,
    N_SX,
    N_WALL,
    NF_AREA,
    NF_BP,
    NF_BRHO,
    NF_BT,
    NF_BU,
    NF_HA,
    NF_HAAMB,
    NF_IFB,
    NF_IFC,
    NF_IFS,
    NF_MREF,
    NF_RHOREF,
    NF_TAMB,
    NF_VOL,
    NF_WALLMC,
    NODE_BOUNDARY,
    NODE_TANK_LIQUID,
    NODE_VOLUME,
    O_GAS,
    O_H,
    O_M,
    O_P,
    O_RHO,
    O_T,
    O_TW,
    O_X,
    V_AIR,
    V_BIAS,
    V_CMD,
    V_EXCH,
    V_NO,
    V_PACT,
    V_POS,
    V_Q,
    V_RATE_CLOSE,
    V_RATE_OPEN,
    V_TGT,
    V_VALVE,
    V_VOL,
    WALL_AL6061,
    WALL_SS304,
)

# Compiled without Numba's reference counting: nothing here allocates, and the
# counting otherwise costs more than the physics in the small per-node and
# per-link helpers.
# error_model="numpy": a division by zero in a wild Newton iterate gives inf/nan,
# which the finiteness checks reject, instead of raising out of the time loop
jit = nb.njit(cache=True, nogil=True, _nrt=False, error_model="numpy")
inl = jit

G0 = 9.80665
ATM = 101325.0  # where a pneumatic actuator exhausts
DP_AIR = 10.0  # Pa; a pneumatic actuator this close to its supply's pressure is charged
EXCH = 0.1  # exchange stream at zero flow, as a share of the flow at the linear band's edge
DP_LIN = 2000.0  # Pa; below this pressure difference flow is linear in dP (keeps the Jacobian finite)
R_LIN = 1e-3  # gas pressure ratio band near 1 treated the same way
LOCK_KNEE = 0.02  # regulator opening at its setpoint when it has a lockup rise above it

MIX_ITER = 40  # most iterations of each solve in a mixed node's state

# scratch columns. For a mixed node the first ones describe its own fluid (W_H: the
# enthalpy it leaves with), then: purge gas enthalpy, the share of the volume not taken
# by liquid, the own fluid's mass fraction, the mixture density, the log partial
# pressure of the gas (liquid present) or its fluid's energy (no liquid), whether liquid
# is present (0) or not (1), its vapor pressure, the purge gas share of the volume
# (shown), and the last three at the last accepted step, where each solve starts
(W_P, W_T, W_X, W_RHO, W_U, W_H, W_G, W_MU, W_V, W_TW, W_S, W_HG, W_SG, W_Y, W_RHOM, W_LT,
 W_REG, W_PS, W_GF, W_U0, W_LT0, W_T0, W_REG0, W_OV) = range(24)
N_W = 24
# W_OV: for a tank's ullage, the share of what leaves through its port that is the
# liquid's, as the liquid comes up to the top (a tank filled until it overflows its vent)
OV_FULL = 0.002  # ullage share of the tank at which only liquid leaves the top
OV_START = 0.01  # ... and where liquid starts to leave with the gas

# per-link flows: for each of 4 nodes, own-fluid mass, energy and purge-gas mass; then,
# for a line, the rate of change of its flow state
N_FV = 13


@jit
def _orifice_flow(cda, p_up, p_dn, rho, gam, liquid, psat, g_hem=0.0):
    """Mass flow (>= 0) through an effective area ``cda`` from p_up to p_dn.

    ``g_hem``: for a flashing liquid, the HEM mass flux of saturated liquid at its
    temperature expanding to p_dn (choked), from the saturation table.
    """
    if cda <= 0.0 or p_up <= p_dn:
        return 0.0
    dp = p_up - p_dn
    if liquid:
        spi = cda * math.sqrt(2.0 * rho * max(dp, DP_LIN))
        if dp < DP_LIN:
            spi *= dp / DP_LIN
        if psat > 0.0 and p_dn < psat:
            # flashing flow: Dyer's blend of single-phase incompressible flow and the
            # homogeneous equilibrium (HEM) flow. A subcooled liquid first runs down to
            # its vapor pressure as a liquid, then flashes as saturated liquid would
            k = math.sqrt(dp / max(psat - p_dn, 1.0))
            hem = cda * math.sqrt(2.0 * rho * max(p_up - psat, 0.0) + g_hem * g_hem)
            if hem > spi:
                hem = spi
            return (k / (1.0 + k)) * spi + (1.0 / (1.0 + k)) * hem
        return spi
    g = gam
    if g < 1.01:
        g = 1.01
    r = p_dn / p_up
    rc = (2.0 / (g + 1.0)) ** (g / (g - 1.0))
    if r <= rc:
        return cda * math.sqrt(g * rho * p_up * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0)))
    rr = r
    if 1.0 - r < R_LIN:
        rr = 1.0 - R_LIN
    val = cda * math.sqrt(max(2.0 * rho * p_up * g / (g - 1.0) * (rr ** (2.0 / g) - rr ** ((g + 1.0) / g)), 0.0))
    if rr != r:
        val *= (1.0 - r) / R_LIN
    return val


@inl
def _gas_space(vol, m_f, m_g, rgt, ps, rho_ref, p_ref, k_l, w0):
    """A liquid beside a purge gas (``rgt``: its R T), at one temperature.

    The liquid, compressed by the total pressure ps + p_g, fills what the gas space
    leaves. Solved for w = ln(p_g) by safeguarded Newton (the volume residual falls
    monotonically with it), from ``w0``. Returns (w, gas space, pressure, liquid mass,
    liquid density).
    """
    if m_f <= 0.0:
        return w0, vol, ps + m_g * rgt / vol, 0.0, rho_ref
    if m_g <= 0.0:
        # no gas: the liquid fills the node above its vapor pressure, or boils
        p = p_ref + k_l * (m_f / (vol * rho_ref) - 1.0)
        if p >= ps:
            return w0, 0.0, p, m_f, m_f / vol
        rho_l = rho_ref * (1.0 + (ps - p_ref) / k_l)
        return w0, vol - m_f / rho_l, ps, m_f, rho_l
    lo = -10.0
    hi = 30.0
    w = min(max(w0, lo + 1e-3), hi - 1e-3)
    for _ in range(MIX_ITER):
        p_g = math.exp(w)
        y = m_g * rgt / p_g
        rho_liq = rho_ref * (1.0 + (ps + p_g - p_ref) / k_l)
        r = y + m_f / rho_liq - vol
        if abs(r) <= 1e-15 * vol:
            break
        if r > 0.0:
            lo = w
        else:
            hi = w
        d = -y - m_f * rho_ref * p_g / (rho_liq * rho_liq * k_l)
        nw = w - r / d
        if not (lo <= nw <= hi):
            nw = 0.5 * (lo + hi)
        if abs(nw - w) < 1e-13:
            w = nw
            break
        w = nw
    p_g = math.exp(w)
    rho_liq = rho_ref * (1.0 + (ps + p_g - p_ref) / k_l)
    return w, m_g * rgt / p_g, ps + p_g, m_f, rho_liq


@inl
def _mixed_one(i, x, NI, NF, fl, W):
    """Node i holding its own fluid and a purge gas, at one temperature.

    A liquid-model fluid (water, ethanol) is compressed by the total pressure and
    fills its share of the node; the purge gas fills the rest. Any other fluid takes
    its state from its own tables over the whole node, as in a line of that fluid
    alone, and the purge gas adds its partial pressure over the node. Each solve
    starts from the node's state at the last accepted step.
    """
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    f = NI[i, N_FLUID]
    g = NI[i, N_GAS]
    sx = NI[i, N_SX]
    vol = NF[i, NF_VOL]
    pt = NI[i, N_PARTNER]
    if pt >= 0:  # a tank ullage: the space the liquid leaves
        vol = max(vol - max(x[NI[pt, N_SX]], 0.0) / NF[pt, NF_RHOREF], 1e-4 * NF[i, NF_VOL])
    # a trace driven slightly negative by Newton counts as none
    m_f = max(x[sx], 0.0)
    m_g = max(x[NI[i, N_GX]], 0.0)
    e = x[sx + 1]
    cv = par[g, I_CV]
    rg = par[g, I_R]
    off = par[g, P_OFF]
    mdl = model[f]
    w = W[i, W_LT0]
    ps = 0.0
    liquid = False
    if mdl == MODEL_LIQUID:
        # the liquid's energy is linear in t: t is explicit
        c = m_f * par[f, L_CV] + m_g * cv
        t = (e - m_f * (par[f, L_U0] - par[f, L_CV] * par[f, L_T0]) - m_g * off) / max(c, 1e-30)
        t = min(max(t, 1.0), 5000.0)
        ps = par[f, L_PSAT]
        w, y, p, m_liq, rho_liq = _gas_space(vol, m_f, m_g, rg * t, ps, par[f, L_RHO0], par[f, L_PREF],
                                             par[f, L_K], w)
        u = par[f, L_U0] + par[f, L_CV] * (t - par[f, L_T0])
        xq = -1.0
        mu = par[f, L_MU]
        gam = 1.3
        liquid = True
    else:
        y = vol
        rho_liq = m_f / vol
        if mdl == MODEL_IDEAL or m_f <= 0.0:
            c = m_g * cv
            if mdl == MODEL_IDEAL:
                c += m_f * par[f, I_CV]
            t = min(max((e - m_g * off) / max(c, 1e-30), 1.0), 5000.0)
            u = par[f, I_CV] * t if mdl == MODEL_IDEAL else W[i, W_U0]
            p_f = m_f * par[f, I_R] * t / vol if mdl == MODEL_IDEAL else 0.0
            mu = par[f, I_MU] if mdl == MODEL_IDEAL else par[g, I_MU]
            gam = par[f, I_GAMMA] if mdl == MODEL_IDEAL else par[g, I_GAMMA]
            xq = 2.0
        else:
            # secant steps on u, from dT/du ~ 1/cv of the fluid as a gas; with no gas
            # (a line the purge has not reached) u is explicit, as in a single-fluid node
            u = W[i, W_U0] if m_g > 0.0 else e / m_f
            p_f, t, xq, gam, mu = state(f, rho_liq, u, model, par, tab, grid, ltab, lgrid, rhol)
            res = m_f * u + m_g * (cv * t + off) - e
            d = m_f + m_g * cv / par[f, I_CV]
            for _ in range(MIX_ITER if m_g > 0.0 else 0):
                nu = u - res / d
                nu = min(max(nu, u - 2e5), u + 2e5)
                if abs(nu - u) < 1e-10 * max(abs(u), 1e5):
                    break
                p_f, t, xq, gam, mu = state(f, rho_liq, nu, model, par, tab, grid, ltab, lgrid, rhol)
                r_n = m_f * nu + m_g * (cv * t + off) - e
                if r_n != res:
                    d = (r_n - res) / (nu - u)
                if d < m_f:
                    d = m_f  # t never falls as u rises
                u = nu
                res = r_n
            # liquid-like by the same rule as a line of this fluid alone
            if t < satg[f, 2] and xq < 0.95:
                liquid = True
                ps = _psat(f, t, model, par, sat, satg)
        p = p_f + m_g * rg * t / vol
    m = m_f + m_g
    p_g = m_g * rg * t / max(y, 1e-300)
    W[i, W_P] = p
    W[i, W_T] = t
    W[i, W_V] = vol
    W[i, W_TW] = x[sx + 2] if NI[i, N_WALL] else NF[i, NF_TAMB]
    W[i, W_X] = xq
    W[i, W_RHO] = rho_liq
    W[i, W_U] = u
    W[i, W_G] = gam
    W[i, W_MU] = mu
    u_g = cv * t + off
    # what the own fluid leaves with: its energy plus its share of the flow work
    W[i, W_H] = (e - m_g * u_g + p * vol - p_g * y) / max(m_f, 1e-30)
    r = m / NF[i, NF_MREF]
    W[i, W_S] = r * r / (1.0 + r * r)
    W[i, W_HG] = u_g + rg * t
    W[i, W_SG] = y / vol
    W[i, W_Y] = m_f / m if m > 0.0 else 1.0
    W[i, W_RHOM] = m / vol
    W[i, W_LT] = w
    W[i, W_REG] = 0.0 if liquid else 1.0  # 0: what flows out is liquid-like
    W[i, W_PS] = ps
    W[i, W_GF] = p_g / p * y / vol if p > 0.0 else 0.0
    W[i, W_OV] = _overflow(i, x, NI, NF)


@inl
def _overflow(i, x, NI, NF):
    """The liquid's share of what leaves a tank ullage (node i) as the liquid reaches the top."""
    pt = NI[i, N_PARTNER]
    if pt < 0 or NI[pt, N_KIND] != NODE_TANK_LIQUID:
        return 0.0
    phi = 1.0 - max(x[NI[pt, N_SX]], 0.0) / NF[pt, NF_RHOREF] / NF[i, NF_VOL]
    return 1.0 - _smooth01((phi - OV_FULL) / (OV_START - OV_FULL))


@inl
def _node_one(i, x, NI, NF, fl, W):
    """Fill row i of the scratch array W with the state of node i."""
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    kind = NI[i, N_KIND]
    f = NI[i, N_FLUID]
    if kind == NODE_BOUNDARY:
        rho = NF[i, NF_BRHO]
        u = NF[i, NF_BU]
        if W[i, W_RHO] == rho and W[i, W_U] == u and W[i, W_P] == NF[i, NF_BP]:
            return  # unchanged since the last call
        p, t, xq, g, mu = state(f, rho, u, model, par, tab, grid, ltab, lgrid, rhol)
        W[i, W_P] = NF[i, NF_BP]
        W[i, W_T] = NF[i, NF_BT]
        W[i, W_V] = 0.0
        W[i, W_TW] = NF[i, NF_BT]
        W[i, W_S] = 1.0
        W[i, W_X] = xq
        W[i, W_RHO] = rho
        W[i, W_U] = u
        W[i, W_G] = g
        W[i, W_MU] = mu
        W[i, W_H] = u + NF[i, NF_BP] / rho
        W[i, W_SG] = 0.0
        W[i, W_Y] = 1.0
        W[i, W_RHOM] = rho
        return
    if NI[i, N_GX] >= 0:
        _mixed_one(i, x, NI, NF, fl, W)
        return
    sx = NI[i, N_SX]
    m = max(x[sx], 1e-12)
    u = x[sx + 1] / m
    if kind == NODE_TANK_LIQUID:
        rho = NF[i, NF_RHOREF]
        vol = m / rho
        # fraction of an outflow that is still liquid; the rest is ullage gas
        W[i, W_S] = min(max(m / NF[i, NF_MREF], 0.0), 1.0)
    else:
        vol = NF[i, NF_VOL]
        pt = NI[i, N_PARTNER]
        if pt >= 0:
            vol = vol - max(x[NI[pt, N_SX]], 0.0) / NF[pt, NF_RHOREF]
            vol = max(vol, 1e-4 * NF[i, NF_VOL])
        rho = m / vol
        # outflow throttle near vacuum (see NF_MREF); the squared ratio keeps it off
        # (under 0.01 %) at ordinary pressures and only bites close to vacuum
        r = max(m, 0.0) / NF[i, NF_MREF]
        W[i, W_S] = r * r / (1.0 + r * r)
    p, t, xq, g, mu = state(f, rho, u, model, par, tab, grid, ltab, lgrid, rhol)
    W[i, W_P] = p
    W[i, W_T] = t
    W[i, W_V] = vol
    W[i, W_TW] = x[sx + 2] if NI[i, N_WALL] else NF[i, NF_TAMB]
    W[i, W_X] = xq
    W[i, W_RHO] = rho
    W[i, W_U] = u
    W[i, W_G] = g
    W[i, W_MU] = mu
    W[i, W_H] = u + p / rho
    W[i, W_SG] = 0.0
    W[i, W_Y] = 1.0
    W[i, W_RHOM] = rho
    W[i, W_OV] = _overflow(i, x, NI, NF)


@inl
def _tank_liquid_p(i, NI, NF, W):
    """Tank liquid takes its pressure from the ullage above it, plus liquid head."""
    pt = NI[i, N_PARTNER]
    head = 0.0
    if NF[i, NF_AREA] > 0.0:
        head = W[i, W_RHO] * G0 * W[i, W_V] / NF[i, NF_AREA]
    W[i, W_P] = W[pt, W_P] + head
    W[i, W_H] = W[i, W_U] + W[i, W_P] / W[i, W_RHO]


@jit
def _node_props(x, NI, NF, fl, W):
    n = NI.shape[0]
    for i in range(n):
        _node_one(i, x, NI, NF, fl, W)
    for i in range(n):
        if NI[i, N_KIND] == NODE_TANK_LIQUID:
            _tank_liquid_p(i, NI, NF, W)


@inl
def _draw(i, d, NI, W, fl):
    """Properties of what flows out of node i through a port that draws ``d``.

    Returns (rho, h, mu, gamma, liquid_like, psat).
    """
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    f = NI[i, N_FLUID]
    mdl = model[f]
    t = W[i, W_T]
    xq = W[i, W_X]
    if mdl == MODEL_LIQUID:
        return W[i, W_RHO], W[i, W_H], W[i, W_MU], 1.0, True, par[f, L_PSAT]
    if mdl == MODEL_IDEAL:
        return W[i, W_RHO], W[i, W_H], W[i, W_MU], W[i, W_G], False, 0.0
    tc = satg[f, 2]
    if NI[i, N_KIND] == NODE_TANK_LIQUID:
        psat = 0.0
        if t < tc:
            psat = _psat(f, t, model, par, sat, satg)
        return W[i, W_RHO], W[i, W_H], W[i, W_MU], W[i, W_G], True, psat
    if 0.0 < xq < 1.0 and d != DRAW_MIX:
        ps, rl, rv, hl, hv, mul, muv, gv, sub = saturation(f, t, model, par, sat, satg)
        if d == DRAW_LIQUID:
            return rl, hl, mul, gv, True, ps
        return rv, hv, muv, gv, False, 0.0
    liquid = t < tc and xq < 0.95
    psat = 0.0
    if liquid:
        psat = _psat(f, t, model, par, sat, satg)
    return W[i, W_RHO], W[i, W_H], W[i, W_MU], W[i, W_G], liquid, psat


@inl
def _soft_unit(o):
    """Clamp to [0, 1] with rounded corners (C1), so pressure-actuated valves don't chatter in Newton."""
    w = 0.02
    if o <= -w:
        return 0.0
    if o < w:
        return (o + w) * (o + w) / (4.0 * w)
    if o <= 1.0 - w:
        return o
    if o < 1.0 + w:
        return 1.0 - (1.0 + w - o) * (1.0 + w - o) / (4.0 * w)
    return 1.0


@inl
def _reg_target(k, LF, pa):
    """The outlet pressure a regulator holds at small flow, before any droop reset."""
    sp = LF[k, LF_P1]
    if LF[k, LF_SPE] != 0.0:
        # unbalanced poppet: the outlet rises as the supply falls
        sp += LF[k, LF_SPE] * (LF[k, LF_PREF] - pa)
    return sp


@inl
def _opening(k, LI, LF, LV, pa, pb):
    c = LI[k, L_CTRL]
    if c == CTRL_VALVE or c == CTRL_PUMP or c == CTRL_BURST:
        return LV[k, V_POS]
    if c == CTRL_CHECK or c == CTRL_RELIEF:
        return _soft_unit((pa - pb - LF[k, LF_P1]) / LF[k, LF_P2])
    if c == CTRL_REGULATOR:
        if pa <= pb:
            return 0.0
        sp = _reg_target(k, LF, pa) + LV[k, V_BIAS]
        o = _soft_unit((sp - pb) / LF[k, LF_P2])
        lock = LF[k, LF_LOCK]
        if lock > 0.0:
            # the seat seals only at the lockup pressure: from there down to the setpoint
            # the poppet cracks over the first LOCK_KNEE of its travel, so a trickle of
            # flow holds the outlet above setpoint
            o += (1.0 - o) * LOCK_KNEE * _soft_unit((sp + lock - pb) / lock)
        leak = LF[k, LF_LEAK]
        if leak > 0.0:
            o = leak + (1.0 - leak) * o  # a worn seat leaks when closed: the outlet creeps up
        return o
    return 1.0


@inl
def _deliver(dn, sp, q, h, t, NI, NF, W, fl, fn, fv, slot):
    """Add ``q`` of fluid ``sp`` carrying enthalpy ``h`` (at temperature ``t``) into node dn,
    whose rates go in ``slot`` of fn/fv (its tank ullage, if any, in slot + 2).

    It goes to dn's own fluid or its purge gas, whichever it is. Tank liquid passes a
    gas on to its ullage. A fluid the node does not hold is counted as the node's own
    fluid, at the same temperature (the network builder warns where this can happen).
    """
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    kind = NI[dn, N_KIND]
    if kind == NODE_BOUNDARY:
        return
    tgt = dn
    if kind == NODE_TANK_LIQUID:
        pd = NI[dn, N_PARTNER]
        fn[slot + 2] = pd
        if sp == NI[dn, N_FLUID] and model[sp] == MODEL_TABLE and NI[pd, N_FLUID] == sp:
            # what comes in flashes to the tank's pressure: its vapor rises through the
            # liquid into the ullage, and only its liquid share stays below
            p_t = W[pd, W_P]
            if p_t < sat[sp, S_PSAT, N_SAT - 1]:
                hl, hv = saturation(sp, tsat(sp, p_t, sat, satg), model, par, sat, satg)[3:5]
                xv = _soft_ramp((h - hl) / max(hv - hl, 1e3)) - _soft_ramp((h - hl) / max(hv - hl, 1e3) - 1.0)
                if xv > 0.0:
                    # a pool colder than the tank's saturation line condenses the flash
                    # vapor bubbling up through it (a bottom fill of a subcooled pool),
                    # fully once its vapor pressure is 5 % under the tank's; its warming
                    # brings it back to the line, where the vapor reaches the ullage again
                    ps_pool = saturation(sp, W[dn, W_T], model, par, sat, satg)[0]
                    cap = W[dn, W_S] * _smooth01((p_t - ps_pool) / (0.05 * p_t))
                    e_v = (1.0 - cap) * (q * h - (1.0 - xv) * q * hl)
                    q_l = q * (1.0 - (1.0 - cap) * xv)
                    fv[3 * slot + 6] += (1.0 - cap) * xv * q
                    fv[3 * slot + 7] += e_v
                    h = (q * h - e_v) / max(q_l, 1e-12)
                    q = q_l
        if sp == NI[dn, N_FLUID]:
            # the incoming liquid pushes the ullage gas up
            w = W[pd, W_P] * q / NF[dn, NF_RHOREF]
            fv[3 * slot + 7] += w
            fv[3 * slot + 1] -= w
        else:
            slot += 2
            tgt = pd
    fn[slot] = tgt
    if sp == NI[tgt, N_FLUID]:
        fv[3 * slot] += q
        fv[3 * slot + 1] += q * h
    elif sp == NI[tgt, N_GAS]:
        fv[3 * slot + 2] += q
        fv[3 * slot + 1] += q * h
    else:
        f = NI[tgt, N_FLUID]
        fv[3 * slot] += q
        fv[3 * slot + 1] += q * (par[f, P_CPA] * t + par[f, P_OFF])


@inl
def _soft_ramp(z):
    """max(z, 0) with its corner rounded over |z| < 0.02, so a split by it has no kink."""
    if z <= -0.02:
        return 0.0
    if z >= 0.02:
        return z
    return (z + 0.02) * (z + 0.02) / 0.08


@inl
def _smooth01(z):
    if z <= 0.0:
        return 0.0
    if z >= 1.0:
        return 1.0
    return z * z * (3.0 - 2.0 * z)


@inl
def _q_side(n, d, NI, W, fl):
    """What leaves node n through a port drawing ``d``, and sets the flow rate.

    Returns (density, gamma, liquid-like weight, vapor pressure, flow multiplier,
    enthalpy).
    """
    par = fl[1]
    if NI[n, N_GX] >= 0:
        g = NI[n, N_GAS]
        liquid = W[n, W_REG] == 0.0
        y = W[n, W_Y]
        # liquid-like by mass, as a single-fluid node: the gas share of what flows
        xg = 1.0 - y * (1.0 - min(max(W[n, W_X], 0.0), 1.0))
        w_l = _smooth01((0.95 - xg) / 0.1) if liquid else 0.0
        gam = par[g, I_GAMMA] if liquid else y * W[n, W_G] + (1.0 - y) * par[g, I_GAMMA]
        rho, psat = W[n, W_RHOM], W[n, W_PS]
        h = W[n, W_H]
    else:
        rho, h, _, gam, liquid, psat = _draw(n, d, NI, W, fl)
        # an emptying tank liquid region hands its outflow over to the ullage gas
        if NI[n, N_KIND] == NODE_TANK_LIQUID and W[n, W_S] < 0.5:
            rho, h_v, _, gam, liquid, psat = _draw(NI[n, N_PARTNER], DRAW_VAPOR, NI, W, fl)
        w_l = 1.0 if liquid else 0.0
    if W[n, W_OV] > 0.0 and NI[n, N_KIND] == NODE_VOLUME:
        # a full tank's ullage hands its outflow over to the liquid coming up to the top
        rho_l, h_l, _, gam_l, liq_l, psat_l = _draw(NI[n, N_PARTNER], DRAW_LIQUID, NI, W, fl)
        ov = W[n, W_OV]
        w_l = ov * (1.0 if liq_l else 0.0) + (1.0 - ov) * w_l
        rho = ov * rho_l + (1.0 - ov) * rho
        if ov >= 0.5:
            gam, psat = gam_l, psat_l
    s = W[n, W_S] if NI[n, N_KIND] == NODE_VOLUME else 1.0
    return rho, gam, w_l, psat, s, h, NI[n, N_FLUID], W[n, W_T]


@inl
def _q_orifice(cda, p_up, p_dn, side, fl):
    rho, gam, w_l, psat, s, h, f, t = side
    q = 0.0
    if w_l > 0.0:
        g_hem = 0.0
        if psat > 0.0 and p_dn < psat:
            # the quality of what flows: 0 for liquid, the mixture's for a two-phase draw
            sat_ = fl[7]
            x_up = 0.0
            if rho > 0.0:
                ps_, rl, rv = saturation(f, t, fl[0], fl[1], sat_, fl[8])[:3]
                if rl > rv > 0.0:
                    x_up = (1.0 / rho - 1.0 / rl) / (1.0 / rv - 1.0 / rl)
            g_hem = hem_flux(f, t, x_up, p_dn / psat, fl[0], sat_, fl[8])
        q += w_l * _orifice_flow(cda, p_up, p_dn, rho, gam, True, psat, g_hem)
    if w_l < 1.0:
        q += (1.0 - w_l) * _orifice_flow(cda, p_up, p_dn, rho, gam, False, 0.0)
    return q * s


@inl
def _exchange(src, d_src, dst, q, NI, NF, W, fl, fn, fv):
    """A stream ``q`` from volume src (slot 1) back into volume dst (slot 0)."""
    fn[0] = dst
    fn[1] = src
    t = W[src, W_T]
    if NI[src, N_GX] >= 0:
        y = W[src, W_Y]
        h = W[src, W_H]
        h_g = W[src, W_HG]
        fv[3] -= y * q
        fv[4] -= y * q * h + (1.0 - y) * q * h_g
        fv[5] -= (1.0 - y) * q
        _deliver(dst, NI[src, N_FLUID], y * q, h, t, NI, NF, W, fl, fn, fv, 0)
        _deliver(dst, NI[src, N_GAS], (1.0 - y) * q, h_g, t, NI, NF, W, fl, fn, fv, 0)
    else:
        h = _draw(src, d_src, NI, W, fl)[1]
        fv[3] -= q
        fv[4] -= q * h
        _deliver(dst, NI[src, N_FLUID], q, h, t, NI, NF, W, fl, fn, fv, 0)


@inl
def _line_friction(q, l_d, dia, rho, mu):
    """Pressure lost to wall friction by mass flow q along a line (signed with q).

    Darcy, f*(L/D)*rho*v^2/2, with Churchill's friction factor: laminar 64/Re at low
    flow, smooth through transition, Colebrook for the tubing's roughness above. Linear
    in q near zero flow, so it damps a column that would otherwise ring.
    """
    area = 0.25 * math.pi * dia * dia
    mu = max(mu, 1e-7)
    re = abs(q) * dia / (area * mu) + 1e-9
    # Churchill: f = 8 ((8/Re)^12 + (A + B)^-1.5)^(1/12). The whole powers are taken by
    # repeated squaring (a general power costs as much as the rest of a link's flow)
    c = 8.0 / re
    c2 = c * c
    c4 = c2 * c2
    lam = c4 * c4 * c4  # (8/Re)^12
    b = 37530.0 / re
    b = b * b
    b = b * b
    b = b * b
    bb = b * b  # (37530/Re)^16
    if bb * c4 * c4 > 1e12:
        # laminar: B alone puts the second term under 1e-18 of the first ((A + B)^-1.5 <
        # B^-1.5 < 1e-18 (8/Re)^12 when B (8/Re)^8 > 1e12), so f is 64/Re
        f = 8.0 * c
    else:
        t = 2.457 * math.log(1.0 / (math.exp(0.9 * math.log(7.0 / re)) + 0.27 * LINE_ROUGHNESS / dia))
        t = t * t
        t = t * t
        t = t * t
        aa = t * t  # A = (2.457 ln(...))^16
        sm = aa + bb
        f = 8.0 * (lam + 1.0 / (sm * math.sqrt(sm))) ** (1.0 / 12.0)
    return f * l_d * q * abs(q) / (2.0 * max(rho, 1e-6) * area * area)


@inl
def _link_flux(k, x, NI, NF, LI, LF, LV, fl, W, fn, fv):
    """Flows carried by link k.

    ``fn[0..3]`` are the nodes it changes (upstream, downstream, and the ullage
    partners of either when it is tank liquid; -1 for none) and ``fv[3s..3s + 2]``
    their own-fluid mass, energy and purge-gas mass rates. A line's flow is its own
    state in ``x``; ``fv[12]`` is its rate of change: the pressure difference along the
    line accelerates the fluid in it, dq/dt = (A/L)(p_a - p_b).
    Returns (signed mass flow, opening).
    """
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    for s in range(4):
        fn[s] = -1
    for s in range(N_FV):
        fv[s] = 0.0
    ctrl = LI[k, L_CTRL]
    if ctrl == CTRL_AIR and LV[k, V_Q] == 0.0:
        return 0.0, 1.0  # an actuator at rest draws nothing
    a = LI[k, L_A]
    b = LI[k, L_B]
    pa = W[a, W_P]
    pb = W[b, W_P]
    qs = 0.0
    if ctrl == CTRL_LINE:
        qs = x[LI[k, L_SX]]
        dpf = 0.0
        if LF[k, LF_P1] > 0.0:
            # by what fills the line, purge gas included (W_RHO of a purged node is its
            # own fluid's share alone, near nothing once the purge gas has swept it)
            dpf = _line_friction(qs, LF[k, LF_P1], LF[k, LF_P2], 0.5 * (W[a, W_RHOM] + W[b, W_RHOM]),
                                 0.5 * (W[a, W_MU] + W[b, W_MU]))
        fv[12] = LF[k, LF_CDA] * (pa - pb - dpf)
        o = 1.0
        fwd = qs >= 0.0
    else:
        o = _opening(k, LI, LF, LV, pa, pb)
        # a pump always moves fluid from its inlet (a) to its outlet, an actuator from its supply
        fwd = pa >= pb or ctrl == CTRL_PUMP or ctrl == CTRL_AIR
    up = a if fwd else b
    dn = b if fwd else a
    mixed = NI[up, N_GX] >= 0
    d_up = LI[k, L_DRAWA] if fwd else LI[k, L_DRAWB]
    if ctrl == CTRL_LINE:
        # a line needs only what it carries: the enthalpy of what leaves (no flow law)
        h_line = W[up, W_H]
        if not mixed and d_up != DRAW_MIX and NI[up, N_KIND] == NODE_VOLUME and 0.0 < W[up, W_X] < 1.0:
            h_line = _draw(up, d_up, NI, W, fl)[1]
        s_line = W[up, W_S] if NI[up, N_KIND] == NODE_VOLUME else 1.0
        side = (0.0, 0.0, 0.0, 0.0, s_line, h_line, NI[up, N_FLUID], W[up, W_T])
    else:
        side = _q_side(up, d_up, NI, W, fl)
    s_up = W[up, W_S]
    up_kind = NI[up, N_KIND]
    pt = NI[up, N_PARTNER]
    y = W[up, W_Y] if mixed else 1.0
    h = side[5]
    p_up = W[up, W_P]
    p_dn = W[dn, W_P]
    back = 0.0
    cda = LF[k, LF_CDA] * o
    if ctrl == CTRL_PUMP:
        q = cda  # rated mass flow times how far it has spun up
        cda = 0.0  # no near-zero-flow blending: its flow does not follow the pressures
    elif ctrl == CTRL_AIR:
        q = LV[k, V_Q]  # set for the step by _actuate (negative: air returning to a starved supply)
        cda = 0.0
    elif ctrl == CTRL_LINE:
        q = abs(qs) * side[4]  # what it carries out of a volume pumped near vacuum is throttled
        cda = 0.0
    else:
        q = _q_orifice(cda, p_up, p_dn, side, fl)
    z = (p_up - p_dn) / max(DP_LIN, R_LIN * p_up)
    if z < 1.0 and cda > 0.0:
        # near zero flow, blend toward the rate the other side would give: the
        # upstream properties switch sides at zero flow, and an unblended switch
        # puts a kink in the flow law that Newton circles across
        d_dn = LI[k, L_DRAWB] if fwd else LI[k, L_DRAWA]
        q_dn = _q_orifice(cda, p_up, p_dn, _q_side(dn, d_dn, NI, W, fl), fl) * side[4]
        a_up = 0.5 + 0.5 * z
        q = a_up * q + (1.0 - a_up) * q_dn
        if (mixed or NI[dn, N_GX] >= 0) and up_kind == NODE_VOLUME and NI[dn, N_KIND] == NODE_VOLUME:
            # smooth upwinding where a purge gas meets another fluid: near zero flow
            # the flow is two opposite streams, each carrying its own side's fluid,
            # so what crosses does not jump from one side's to the other's as the
            # flow reverses (Newton circles such a jump). It fades out by z = 1.
            eps = EXCH * _q_orifice(cda, p_up, p_up - max(DP_LIN, R_LIN * p_up), side, fl) * (1.0 - _smooth01(z))
            back = 0.5 * (math.sqrt(q * q + eps * eps) - q) * W[dn, W_S]
    mdot = q if fwd else -q
    if back > 0.0:
        _exchange(dn, LI[k, L_DRAWB] if fwd else LI[k, L_DRAWA], up, back, NI, NF, W, fl, fn, fv)
        q += back
    if q == 0.0:
        return mdot, o
    f_up = NI[up, N_FLUID]
    t_up = W[up, W_T]
    if up_kind == NODE_TANK_LIQUID:
        # liquid share at the liquid enthalpy, the rest as ullage gas
        h_g = _draw(pt, DRAW_VAPOR, NI, W, fl)[1]
        fn[0] = up
        fv[0] -= s_up * q
        fv[1] -= s_up * q * h
        fn[2] = pt
        fv[6] -= (1.0 - s_up) * q
        fv[7] -= (1.0 - s_up) * q * h_g
        # the ullage does the work of pushing the liquid out
        w = W[pt, W_P] * fv[0] / NF[up, NF_RHOREF]
        fv[7] += w
        fv[1] -= w
        _deliver(dn, f_up, s_up * q, h, t_up, NI, NF, W, fl, fn, fv, 1)
        if s_up < 1.0:
            _deliver(dn, NI[pt, N_FLUID], (1.0 - s_up) * q, h_g, W[pt, W_T], NI, NF, W, fl, fn, fv, 1)
        return mdot, o
    ov = W[up, W_OV] if up_kind == NODE_VOLUME else 0.0
    if ov > 0.0:
        # a full tank overflowing: the liquid's share leaves from the liquid region, and the
        # ullage, taking the space it leaves, does the work of pushing it out
        q_l = ov * q
        h_l = _draw(pt, DRAW_LIQUID, NI, W, fl)[1]
        fn[2] = pt
        fv[6] -= q_l
        fv[7] -= q_l * h_l
        w = W[up, W_P] * q_l / NF[pt, NF_RHOREF]
        fv[7] += w
        fv[1] -= w
        _deliver(dn, NI[pt, N_FLUID], q_l, h_l, W[pt, W_T], NI, NF, W, fl, fn, fv, 1)
        q -= q_l
    if mixed:
        q_g = (1.0 - y) * q
        h_g = W[up, W_HG]
        fn[0] = up
        fv[0] -= y * q
        fv[1] -= y * q * h + q_g * h_g
        fv[2] -= q_g
        _deliver(dn, f_up, y * q, h, t_up, NI, NF, W, fl, fn, fv, 1)
        _deliver(dn, NI[up, N_GAS], q_g, h_g, t_up, NI, NF, W, fl, fn, fv, 1)
    else:
        if up_kind != NODE_BOUNDARY:
            fn[0] = up
            fv[0] -= q
            fv[1] -= q * h
        _deliver(dn, f_up, q, h, t_up, NI, NF, W, fl, fn, fv, 1)
    return mdot, o


@inl
def _interface(liq, NI, NF, W, model, par, sat, satg):
    """What crosses a tank's liquid surface: (mass rate liquid to ullage, energy rate into the ullage).

    The liquid boils when its vapor pressure is above the ullage's vapor pressure
    (fast: nucleate boiling, NF_IFB) and vapor condenses onto it when below (slow: the
    heat must conduct into a stratified liquid, NF_IFC). Either way the rate is the
    heat the surface passes over the latent heat, with the surface's temperature
    difference taken from the vapor pressures: dT = dp / (dpsat/dT). Mist in the
    ullage (vapor below its dew point) rains out. Sensible heat (NF_IFS) passes
    between ullage and liquid whatever the gases.
    """
    ull = NI[liq, N_PARTNER]
    f = NI[liq, N_FLUID]
    t_l = W[liq, W_T]
    t_u = W[ull, W_T]
    q_s = NF[liq, NF_IFS] * (t_u - t_l)
    e_u = -q_s
    m = 0.0
    if model[f] != MODEL_TABLE or NI[ull, N_FLUID] != f or t_l >= satg[f, 2] - 0.5:
        return 0.0, e_u
    p_u = W[ull, W_P]
    p_v = p_u
    if NI[ull, N_GX] >= 0:
        p_v = p_u * (1.0 - W[ull, W_GF])  # the vapor's own share of the ullage pressure
    ps, rl, rv, hl, hv, mul, muv, gv, sub = saturation(f, t_l, model, par, sat, satg)
    hfg = max(hv - hl, 1e3)
    dpdt = hfg / (t_l * max(1.0 / rv - 1.0 / rl, 1e-12))  # Clapeyron
    dp = ps - p_v
    b = _smooth01(dp / 1000.0)  # condensing below its vapor pressure, boiling once 1 kPa above it
    g = NF[liq, NF_IFC] + b * (NF[liq, NF_IFB] - NF[liq, NF_IFC])
    m = g * dp / (max(dpdt, 1.0) * hfg)
    if m > 0.0:
        m *= W[liq, W_S]  # no boiling off an empty tank
        h = hv
    else:
        m *= W[ull, W_S] if NI[ull, N_GX] < 0 else 1.0
        h = W[ull, W_H]
    e_u += m * h
    # vapor below its dew point in the ullage rains out within about a second
    xq = W[ull, W_X]
    if 0.0 <= xq < 1.0 and NI[ull, N_GX] < 0:
        rain = (1.0 - xq) * W[ull, W_RHO] * W[ull, W_V]
        hlu = saturation(f, t_u, model, par, sat, satg)[3]
        m -= rain
        e_u -= rain * hlu
    # the ullage gives way to the liquid it gains, and fills the space of what it boils off
    e_u -= m * p_u / NF[liq, NF_RHOREF]
    return m, e_u


# NIST cryogenic heat capacity fits, log10 cp = sum a_i (log10 T)^i, 4 to 300 K
SS304_CP = (22.0061, -127.5528, 303.647, -381.0098, 274.0328, -112.9212, 24.7593, -2.239153, 0.0)
AL6061_CP = (46.6467, -314.292, 866.662, -1298.3, 1162.27, -637.795, 210.351, -38.3094, 2.96344)


@inl
def _nist_cp(c, t):
    lt = math.log10(min(max(t, 10.0), 300.0))
    s = 0.0
    lp = 1.0
    for a in c:
        s += a * lp
        lp *= lt
    return 10.0 ** s


@inl
def _wall_cp(curve, t):
    """A wall's heat capacity at t over its value at 293.15 K (NF_WALLMC holds that one)."""
    if curve == WALL_SS304:
        return _nist_cp(SS304_CP, t) / _nist_cp(SS304_CP, 293.15)
    if curve == WALL_AL6061:
        return _nist_cp(AL6061_CP, t) / _nist_cp(AL6061_CP, 293.15)
    return 1.0


@inl
def _node_source(i, x, NI, NF, W, ns):
    """Heat and mass sources of node i: ns[0] energy into the fluid, ns[1] d(Tw)/dt of
    its wall, ns[2] own-fluid mass.

    A tank's ullage and liquid share the tank's wall and ambient heat by wetted area;
    what crosses their liquid surface is added by ``_surface_source``.
    """
    ns[0] = 0.0
    ns[1] = 0.0
    ns[2] = 0.0
    kind = NI[i, N_KIND]
    if kind == NODE_BOUNDARY:
        return
    t = W[i, W_T]
    pt = NI[i, N_PARTNER]
    if pt < 0:  # most nodes: not part of a tank
        if NI[i, N_WALL]:
            tw = x[NI[i, N_SX] + 2]
            q_in = NF[i, NF_HA] * (tw - t)
            ns[0] = q_in
            ns[1] = (-q_in + NF[i, NF_HAAMB] * (NF[i, NF_TAMB] - tw)) / (NF[i, NF_WALLMC] * _wall_cp(NI[i, N_WALL], tw))
        elif NF[i, NF_HA] > 0.0:
            ns[0] = NF[i, NF_HA] * (NF[i, NF_TAMB] - t)
        return
    is_liq = kind == NODE_TANK_LIQUID
    liq = i if is_liq else pt
    ull = NI[liq, N_PARTNER]
    wet = min(max(W[liq, W_V] / NF[ull, NF_VOL], 0.0), 1.0)
    share = wet if is_liq else 1.0 - wet
    if NI[liq, N_WALL]:
        tw = x[NI[liq, N_SX] + 2]
        q_in = NF[liq, NF_HA] * share * (tw - t)
        ns[0] = q_in
        if is_liq:
            q_wall = q_in + NF[liq, NF_HA] * (1.0 - wet) * (tw - W[pt, W_T])
            ns[1] = (-q_wall + NF[liq, NF_HAAMB] * (NF[liq, NF_TAMB] - tw)) / (NF[liq, NF_WALLMC]
                                                                               * _wall_cp(NI[liq, N_WALL], tw))
    elif NF[liq, NF_HA] > 0.0:
        ns[0] = NF[liq, NF_HA] * share * (NF[liq, NF_TAMB] - t)


@inl
def _surface_source(i, NI, NF, W, ns, fl):
    """Adds to a tank node's sources what crosses its liquid surface (``_interface``).
    Kept apart from ``_node_source`` so only tank nodes take the fluid tables."""
    if NI[i, N_KIND] == NODE_TANK_LIQUID:
        m, e_u = _interface(i, NI, NF, W, fl[0], fl[1], fl[7], fl[8])
        ns[0] -= e_u
        ns[2] = -m
    else:
        m, e_u = _interface(NI[i, N_PARTNER], NI, NF, W, fl[0], fl[1], fl[7], fl[8])
        ns[0] += e_u
        ns[2] = m


@inl
def _scatter_link(NI, fn, fv, out, sign, lx):
    if lx >= 0:
        out[lx] += sign * fv[12]
    for s in range(4):
        i = fn[s]
        if i >= 0:
            sx = NI[i, N_SX]
            out[sx] += sign * fv[3 * s]
            out[sx + 1] += sign * fv[3 * s + 1]
            gx = NI[i, N_GX]
            if gx >= 0:
                out[gx] += sign * fv[3 * s + 2]


@inl
def _scatter_node(i, NI, ns, out, sign):
    if NI[i, N_KIND] == NODE_BOUNDARY:
        return
    sx = NI[i, N_SX]
    out[sx] += sign * ns[2]
    out[sx + 1] += sign * ns[0]
    if NI[i, N_WALL]:
        out[sx + 2] += sign * ns[1]


@jit
def rhs(x, xdot, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS):
    """Time derivative of the state vector. Also fills node and link outputs.

    The per-link and per-node contributions are kept in FN, FV and NS so the
    Jacobian can update them incrementally.
    """
    xdot[:] = 0.0
    _node_props(x, NI, NF, fl, W)
    for k in range(LI.shape[0]):
        mdot, o = _link_flux(k, x, NI, NF, LI, LF, LV, fl, W, FN[k], FV[k])
        lout[k, LO_MDOT] = mdot
        lout[k, LO_OPEN] = o
        _scatter_link(NI, FN[k], FV[k], xdot, 1.0, LI[k, L_SX])
    n = NI.shape[0]
    for i in range(n):
        _node_source(i, x, NI, NF, W, NS[i])
    for i in range(n):  # each tank's liquid surface once, for both its sides
        if NI[i, N_KIND] == NODE_TANK_LIQUID:
            m, e_u = _interface(i, NI, NF, W, fl[0], fl[1], fl[7], fl[8])
            u = NI[i, N_PARTNER]
            NS[i, 0] -= e_u
            NS[i, 2] = -m
            NS[u, 0] += e_u
            NS[u, 2] = m
    for i in range(n):
        _scatter_node(i, NI, NS[i], xdot, 1.0)
    for i in range(n):
        nout[i, O_P] = W[i, W_P]
        nout[i, O_X] = W[i, W_X]
        nout[i, O_TW] = W[i, W_TW]
        gx = NI[i, N_GX]
        if gx >= 0:
            y = W[i, W_Y]
            nout[i, O_T] = W[i, W_T]
            nout[i, O_RHO] = W[i, W_RHOM]
            nout[i, O_H] = y * W[i, W_H] + (1.0 - y) * W[i, W_HG]
            nout[i, O_M] = max(x[NI[i, N_SX]], 0.0) + max(x[gx], 0.0)
            nout[i, O_GAS] = W[i, W_GF]
        else:
            nout[i, O_T] = W[i, W_T]
            nout[i, O_RHO] = W[i, W_RHO]
            nout[i, O_H] = W[i, W_H]
            nout[i, O_M] = x[NI[i, N_SX]] if NI[i, N_KIND] != NODE_BOUNDARY else 0.0
            nout[i, O_GAS] = 0.0


@jit
def rhs_repeat(n, x, xdot, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS):
    """``n`` evaluations of ``rhs``, to time it from Python."""
    for _ in range(n):
        rhs(x, xdot, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)


# ---------------------------------------------------------------------------
# Jacobian and banded solve


# A Jacobian may be refreshed only where the network has moved since its columns were
# last made: a node is stale once its pressure has moved by this share of itself (at
# least P_TOL_FLOOR), its temperature by this share, or its quality or fluid share by
# this much; a link once its flow has changed by this share or its opening by this much.
# The columns of a stale node, of its neighbours, and of the lines between them are made
# again; the rest are kept.
STALE = 0.02
STALE_FULL = 8  # partial refreshes between full ones


@inl
def _stale_columns(NI, LI, W, lout, st, sc, full):
    """Mark the columns to make again (``cmask``) and the nodes that set them (``dnode``).
    Returns how many columns are marked."""
    col_ptr, col_rows, color_ptr, color_cols, sowner, nl_ptr, nl_idx = st
    cmask, dnode, nref, lref = sc[14], sc[15], sc[16], sc[17]
    nn = NI.shape[0]
    nl = LI.shape[0]
    n = cmask.shape[0]
    if full:
        for j in range(n):
            cmask[j] = 1
        for i in range(nn):
            dnode[i] = 1
        return n
    for i in range(nn):
        p = W[i, W_P]
        dnode[i] = 0
        if NI[i, N_KIND] == NODE_BOUNDARY:
            continue
        if (abs(p - nref[i, 0]) > STALE * max(abs(nref[i, 0]), P_TOL_FLOOR)
                or abs(W[i, W_T] - nref[i, 1]) > STALE * max(nref[i, 1], 1.0)
                or abs(W[i, W_X] - nref[i, 2]) > STALE or abs(W[i, W_Y] - nref[i, 3]) > STALE
                or not math.isfinite(p)):
            dnode[i] = 1
    for k in range(nl):
        q = lout[k, LO_MDOT]
        q0 = lref[k, 0]
        moved = abs(q - q0) > STALE * max(abs(q0), abs(q)) and abs(q - q0) > 1e-6
        if moved or abs(lout[k, LO_OPEN] - lref[k, 1]) > STALE:
            dnode[LI[k, L_A]] = 1
            dnode[LI[k, L_B]] = 1
    for i in range(nn):
        pt = NI[i, N_PARTNER]
        if dnode[i] == 1 and pt >= 0:
            dnode[pt] = 1
    # a column moves with its own node and the links at it, so with the nodes those links reach
    cnt = 0
    for j in range(n):
        o = sowner[j]
        on = 0
        if o < 0:
            k = -o - 1
            on = dnode[LI[k, L_A]] | dnode[LI[k, L_B]]
        else:
            for i in (o, NI[o, N_PARTNER]):
                if i < 0 or on:
                    continue
                if dnode[i]:
                    on = 1
                    break
                for idx in range(nl_ptr[i], nl_ptr[i + 1]):
                    k = nl_idx[idx]
                    if dnode[LI[k, L_A]] or dnode[LI[k, L_B]]:
                        on = 1
                        break
        cmask[j] = on
        cnt += on
    return cnt


@inl
def _stale_mark(NI, LI, W, lout, sc):
    """What the columns just made were made at (see ``_stale_columns``)."""
    dnode, nref, lref = sc[15], sc[16], sc[17]
    for i in range(NI.shape[0]):
        if dnode[i]:
            nref[i, 0] = W[i, W_P]
            nref[i, 1] = W[i, W_T]
            nref[i, 2] = W[i, W_X]
            nref[i, 3] = W[i, W_Y]
    for k in range(LI.shape[0]):
        if dnode[LI[k, L_A]] or dnode[LI[k, L_B]]:
            lref[k, 0] = lout[k, LO_MDOT]
            lref[k, 1] = lout[k, LO_OPEN]


@jit
def _jacobian(x, NI, NF, LI, LF, LV, fl, W, FN, FV, NS, xscale, st, sc, jvals, lout, full):
    """Finite-difference Jacobian at x, right after ``rhs(x)`` filled W, FN, FV, NS and lout.

    Columns of one colour are perturbed together. Only the nodes they own (and
    their tank partners) are re-evaluated, and only the links touching those
    nodes; the change of each contribution gives the Jacobian entries, so a
    colour costs a small fraction of a full right-hand side. Unless ``full``, only the
    columns where the network has moved since they were made are made again
    (``_stale_columns``). Returns how many columns were made.
    """
    col_ptr, col_rows, color_ptr, color_cols, sowner, nl_ptr, nl_idx = st
    xp, dfp, stn, stl, dl, ll, wsave, fnt, fvt, nst, gen, cscale, dpdx, pacc = sc[:14]
    cmask = sc[14]
    n = x.shape[0]
    nw = W.shape[1]
    made = _stale_columns(NI, LI, W, lout, st, sc, full)
    if made == 0:
        return 0
    for j in range(n):
        xp[j] = x[j]
        dfp[j] = 0.0
        if cmask[j]:
            cscale[j] = xscale[j]
            dpdx[j] = 0.0
    ncol = color_ptr.shape[0] - 1
    for c in range(ncol):
        gen[0] += 1
        g = gen[0]
        nd = 0
        nk = 0
        for q in range(color_ptr[c], color_ptr[c + 1]):
            j = color_cols[q]
            if not cmask[j]:
                continue
            xp[j] = x[j] + 1e-7 * max(abs(x[j]), xscale[j])
            o = sowner[j]
            if o < 0:
                continue  # a line's flow: only the line itself changes (below)
            for i in (o, NI[o, N_PARTNER]):
                if i >= 0 and stn[i] != g:
                    stn[i] = g
                    dl[nd] = i
                    nd += 1
        for d in range(nd):
            i = dl[d]
            for col in range(nw):
                wsave[d, col] = W[i, col]
            _node_one(i, xp, NI, NF, fl, W)
            for idx in range(nl_ptr[i], nl_ptr[i + 1]):
                k = nl_idx[idx]
                if stl[k] != g:
                    stl[k] = g
                    ll[nk] = k
                    nk += 1
        for q in range(color_ptr[c], color_ptr[c + 1]):
            if not cmask[color_cols[q]]:
                continue
            o = sowner[color_cols[q]]
            if o < 0 and stl[-o - 1] != g:
                stl[-o - 1] = g
                ll[nk] = -o - 1
                nk += 1
        for d in range(nd):
            i = dl[d]
            if NI[i, N_KIND] == NODE_TANK_LIQUID:
                _tank_liquid_p(i, NI, NF, W)
        for d in range(nk):
            k = ll[d]
            lx = LI[k, L_SX]
            _scatter_link(NI, FN[k], FV[k], dfp, -1.0, lx)
            _link_flux(k, xp, NI, NF, LI, LF, LV, fl, W, fnt, fvt)
            _scatter_link(NI, fnt, fvt, dfp, 1.0, lx)
        for d in range(nd):
            i = dl[d]
            _scatter_node(i, NI, NS[i], dfp, -1.0)
            _node_source(i, xp, NI, NF, W, nst)
            if NI[i, N_PARTNER] >= 0:
                _surface_source(i, NI, NF, W, nst, fl)
            _scatter_node(i, NI, nst, dfp, 1.0)
        for q in range(color_ptr[c], color_ptr[c + 1]):
            j = color_cols[q]
            if not cmask[j]:
                continue
            h = xp[j] - x[j]
            for idx in range(col_ptr[j], col_ptr[j + 1]):
                i = col_rows[idx]
                jvals[idx] = dfp[i] / h
            xp[j] = x[j]
            # convergence scale: the change of this state that would move its node's
            # pressure by that whole pressure (at least P_TOL_FLOOR), so Newton's
            # tolerances are shares of pressure. A gas's mass scale stays about its own
            # mass, but a liquid is so stiff that a part in 1e4 of its mass is tens of psi
            o = sowner[j]
            for d in range(nd):
                if dl[d] == o:
                    dp = abs(W[o, W_P] - wsave[d, W_P])
                    p_ref = max(abs(wsave[d, W_P]), P_TOL_FLOOR)
                    if math.isfinite(dp):
                        dpdx[j] = (W[o, W_P] - wsave[d, W_P]) / h
                    if dp > 0.0 and math.isfinite(dp):
                        s_p = p_ref * abs(h) / dp
                        if s_p < cscale[j]:
                            cscale[j] = max(s_p, 1e-12 * xscale[j])
                    break
        # undo: scratch rows and the derivative entries (all inside these columns' rows)
        for d in range(nd):
            i = dl[d]
            for col in range(nw):
                W[i, col] = wsave[d, col]
        for q in range(color_ptr[c], color_ptr[c + 1]):
            j = color_cols[q]
            if not cmask[j]:
                continue
            for idx in range(col_ptr[j], col_ptr[j + 1]):
                dfp[col_rows[idx]] = 0.0
    _stale_mark(NI, LI, W, lout, sc)
    return made


@jit
def _liquid_margin(f, rho, u, model, grid, lgrid, rhol):
    """Relative distance of (rho, u) past the saturated-liquid boundary (> 0: compressed liquid)."""
    if model[f] == MODEL_LIQUID or model[f] == MODEL_IDEAL:
        return -1.0
    u = min(max(u, grid[f, 3]), grid[f, 4])
    u_lo = lgrid[f, 0]
    u_hi = lgrid[f, 1]
    if u >= u_hi:
        return -1.0
    su = (u - u_lo) / (u_hi - u_lo) * (rhol.shape[1] - 1)
    k0 = min(max(int(math.floor(su)), 0), rhol.shape[1] - 2)
    c = su - k0
    r_l = (1 - c) * rhol[f, k0] + c * rhol[f, k0 + 1]
    return rho / r_l - 1.0


# Pa; Newton's tolerances are shares of a node's pressure, or of this when it is lower
# (NEWTON_TOL is then 100 Pa). Tighter makes the stiff interpolated liquid tables stall
P_TOL_FLOOR = 1e6

TRACE = 1e-3  # a mixed node's fluid or gas below this share of its scale is a trace: never chopped for


@jit
def _chop(xk, bvec, NI, NF, fl, xscale, W):
    """Damp the Newton update (Appleyard-style chop).

    A node may not lose more than 80% of its mass in one iteration, and an update
    that crosses the saturated-liquid boundary stops a little past it, so the next
    iteration is linearized on the right side of the kink. The most restrictive
    node sets one factor for the whole update: scaling every state together keeps
    each flux's mass and energy leaving one node equal to what enters the next,
    so a damped iterate conserves like a full one. In a mixed node the same holds for
    its fluid and its purge gas, except for a trace of either, which may dip slightly
    below zero instead (it then counts as none); its fluid's energy, for the
    saturated-liquid test, is the node's less the gas's at the iterate's temperature.
    Returns True if anything was chopped.
    """
    model, par, tab, grid, ltab, lgrid, rhol, sat, satg = fl
    amin = 1.0
    for i in range(NI.shape[0]):
        if NI[i, N_KIND] != NODE_VOLUME or NI[i, N_PARTNER] >= 0:
            continue
        sx = NI[i, N_SX]
        gx = NI[i, N_GX]
        m0 = xk[sx]
        dm = bvec[sx]
        du = bvec[sx + 1]
        a = 1.0
        vol = NF[i, NF_VOL]
        e0 = xk[sx + 1]
        mg0 = 0.0
        dmg = 0.0
        ug = 0.0
        if gx >= 0:
            mg0 = xk[gx]
            dmg = bvec[gx]
            if mg0 > TRACE * xscale[gx] and mg0 + dmg < 0.2 * mg0:
                a = 0.8 * mg0 / -dmg
            if m0 > TRACE * xscale[sx] and m0 + a * dm < 0.2 * m0:
                a = 0.8 * m0 / -dm
            # nor may the two together: a line pulling on a node holding traces of both
            # (its column parting, the node near vacuum) would empty it
            mt0 = max(m0, 0.0) + max(mg0, 0.0)
            dmt = dm + dmg
            if mt0 > 0.0 and mt0 + a * dmt < 0.2 * mt0:
                a = 0.8 * mt0 / -dmt
            g = NI[i, N_GAS]
            ug = par[g, I_CV] * W[i, W_T] + par[g, P_OFF]
            if not m0 > TRACE * xscale[sx]:
                if a < amin:
                    amin = a
                continue
        else:
            if not m0 > 0.0:
                continue  # the step will be rejected as non-physical
            if m0 + a * dm < 0.2 * m0:
                a = 0.8 * m0 / -dm
        f = NI[i, N_FLUID]
        u0 = (e0 - max(mg0, 0.0) * ug) / m0
        m1 = m0 + a * dm
        u1 = (e0 + a * du - max(mg0 + a * dmg, 0.0) * ug) / m1
        l0 = _liquid_margin(f, m0 / vol, u0, model, grid, lgrid, rhol)
        l1 = _liquid_margin(f, m1 / vol, u1, model, grid, lgrid, rhol)
        # a purge gas over the liquid pins it at the boundary (the gas pressure adds
        # to its vapor pressure), so there it stops much closer
        tol = 1e-5 if gx >= 0 and mg0 > TRACE * xscale[gx] else 1e-3
        if (l0 <= 0.0) != (l1 <= 0.0) and abs(l1) > tol:
            c = l0 / (l0 - l1)
            c = c + 0.1 * (1.0 - c)
            a *= c
        if a < amin:
            amin = a
    if amin >= 1.0:
        return False
    for i in range(bvec.shape[0]):
        bvec[i] *= amin
    return True


@jit
def _band_factor(ab, piv, kl, ku, n):
    """LU-factor a banded matrix in place with partial pivoting (like LAPACK gbtrf).

    ``ab[i, j - i + kl]`` holds entry (i, j) for j - i in [-kl, kl + ku]; the extra
    kl upper diagonals take the fill-in from row swaps. Multipliers stay in the
    lower band and the pivot rows go to ``piv``. Returns False if singular.
    """
    w = kl + ku
    for k in range(n):
        p = k
        best = abs(ab[k, kl])
        last = min(n - 1, k + kl)
        for i in range(k + 1, last + 1):
            v = abs(ab[i, k - i + kl])
            if v > best:
                best = v
                p = i
        piv[k] = p
        if best == 0.0 or not math.isfinite(best):
            return False
        jmax = min(n - 1, k + w)
        if p != k:
            for j in range(k, jmax + 1):
                t = ab[k, j - k + kl]
                ab[k, j - k + kl] = ab[p, j - p + kl]
                ab[p, j - p + kl] = t
        dkk = ab[k, kl]
        for i in range(k + 1, last + 1):
            lik = ab[i, k - i + kl] / dkk
            ab[i, k - i + kl] = lik
            if lik == 0.0:
                continue
            for j in range(k + 1, jmax + 1):
                ab[i, j - i + kl] -= lik * ab[k, j - k + kl]
    return True


@jit
def _band_solve(ab, piv, b, kl, ku, n):
    """Solve with factors from ``_band_factor``; ``b`` is overwritten with x."""
    w = kl + ku
    for k in range(n):
        p = piv[k]
        if p != k:
            t = b[k]
            b[k] = b[p]
            b[p] = t
        bk = b[k]
        if bk != 0.0:
            for i in range(k + 1, min(n - 1, k + kl) + 1):
                b[i] -= ab[i, k - i + kl] * bk
    for i in range(n - 1, -1, -1):
        s = b[i]
        for j in range(i + 1, min(n - 1, i + w) + 1):
            s -= ab[i, j - i + kl] * b[j]
        b[i] = s / ab[i, kl]


@jit
def _band(h, jvals, col_ptr, col_rows, iperm, kl, ku, ab, piv):
    n = iperm.shape[0]
    ab[:, :] = 0.0
    for i in range(n):
        ab[iperm[i], kl] = 1.0
    for j in range(n):
        pj = iperm[j]
        for idx in range(col_ptr[j], col_ptr[j + 1]):
            pi = iperm[col_rows[idx]]
            ab[pi, pj - pi + kl] -= h * jvals[idx]
    return _band_factor(ab, piv, kl, ku, n)


@jit
def _factor(h, jvals, st, la):
    """Factor ``I - h J``: sparse on the planned order, or banded with partial pivoting when
    a sparse pivot cancelled away. ``la[9][0]`` says which one holds the factors."""
    iperm, kl, ku, ab, piv, sp, lu, lscale, y, band = la
    if sparse_lu.factor(h, jvals, sp, lu, lscale):
        band[0] = 0
        return True
    band[0] = 1
    band[1] += 1
    return _band(h, jvals, st[0], st[1], iperm, kl, ku, ab, piv)


@jit
def _solve(la, b):
    """Solve with the factors from ``_factor``; ``b`` (by state) is overwritten with x."""
    iperm, kl, ku, ab, piv, sp, lu, lscale, y, band = la
    if band[0] == 0:
        sparse_lu.solve(sp, lu, b, y)
        return
    n = b.shape[0]
    for i in range(n):
        y[iperm[i]] = b[i]
    _band_solve(ab, piv, y, kl, ku, n)
    for i in range(n):
        b[i] = y[iperm[i]]


# Newton settings for each backward-Euler step. Most steps converge in one or two
# chord iterations on a reused Jacobian; filling or flashing in small volumes can
# take more, and a step that cannot converge is retried as sub-steps within a
# fixed work budget (see ``advance``).
NEWTON_MAX = 8
NEWTON_TOL = 1e-4  # scaled Newton update that counts as converged
NEWTON_REJAC = 10.0  # first-update size above which the Jacobian is rebuilt at the iterate
ACCEPT_TOL = 1e-2  # an unconverged step is still taken if its last update was this small
JAC_MAX_AGE = 10  # steps a Jacobian may be reused while Newton converges quickly
JAC_COST = 5.0  # a Jacobian plus factorization, in right-hand-side evaluations
MIN_SUBSTEP = 1.0 / 16.0  # smallest retry, as a fraction of dt
FORCE_WORK = 3.0  # iterations a forced step may spend on the rest of its step
WORK_BANK = 4.0  # unspent budget carried to later steps, in step budgets
DAMP_MIN = 0.125  # smallest damping of a Newton update that keeps overshooting
DAMP_EXTRA = 6  # extra iterations a damped solve may take


@inl
def _slow(raw, err_prev):
    """Chord iterations converge too slowly to be worth more than a new Jacobian."""
    if raw <= 0.25 * err_prev:
        return False
    if raw >= err_prev:
        return True
    # iterations still needed at this rate; a Jacobian costs about JAC_COST of them
    return math.log(NEWTON_TOL / raw) / math.log(raw / err_prev) > 2.0


@inl
def _line_scales(h, NI, LI, xscale, cscale):
    """Convergence scale of each line's flow: what moves the mass of a node at its ends by
    that node's scale over the step, so a line is held to its ends' accuracy (a scale by
    velocity would hold a gas line far tighter than the gas it fills)."""
    for k in range(LI.shape[0]):
        lx = LI[k, L_SX]
        if lx < 0:
            continue
        s = math.inf
        for i in (LI[k, L_A], LI[k, L_B]):
            if NI[i, N_KIND] != NODE_BOUNDARY:
                s = min(s, cscale[NI[i, N_SX]])
        cscale[lx] = s / h if math.isfinite(s) else xscale[lx]


@inl
def _pressure_move(bvec, NI, W, sowner, dpdx, pacc):
    """The largest change of a node's pressure that an update makes, linearized on the
    Jacobian, as a share of that pressure (at least P_TOL_FLOOR).

    This, not the size of each state's own change, says whether a first update moved far
    enough to need a new Jacobian: a saturated or stiff liquid node can take a large change
    of mass and energy together at almost the same pressure (filling, or warming while it
    flows), each of which alone would move its pressure many times over. The lines' flows
    are left out: their own law is linear, so a big change of one is no reason either.
    """
    nn = NI.shape[0]
    for i in range(nn):
        pacc[i] = 0.0
    for j in range(bvec.shape[0]):
        o = sowner[j]
        if o >= 0:
            pacc[o] += dpdx[j] * bvec[j]
    out = 0.0
    for i in range(nn):
        if NI[i, N_KIND] != NODE_BOUNDARY:
            e = abs(pacc[i]) / max(abs(W[i, W_P]), P_TOL_FLOOR)
            if e > out:
                out = e
    if not math.isfinite(out):
        return math.inf
    return out


@inl
def _guess(x, h, xk, NI, xprev, ctl):
    """Where Newton starts: the last step carried on (x + (x - xprev)) when the last step
    was whole and of the same length, else x.

    Most steps then converge on their first update, which corrects the guess, instead of
    taking the whole step on the first and checking it on a second. The test of
    convergence is the same either way, and so is what is conserved: every update moves
    what each link carries from one node into the next whatever it starts from. A guess
    that would take a node below half its mass (or its purge gas, or a wall below half
    its temperature) is not made.
    """
    n = x.shape[0]
    if ctl[14] > 0.0 and ctl[15] == h:
        ok = True
        for i in range(n):
            g = 2.0 * x[i] - xprev[i]
            xk[i] = g
            if x[i] > 0.0 and g < 0.5 * x[i]:
                ok = False
                break
        if ok:
            for i in range(NI.shape[0]):
                if NI[i, N_KIND] == NODE_TANK_LIQUID:
                    sx = NI[i, N_SX]
                    if xk[sx] < 0.5 * x[sx]:
                        ok = False
            if ok:
                return
    for i in range(n):
        xk[i] = x[i]


@inl
def _hold(x, xk):
    for i in range(x.shape[0]):
        xk[i] = x[i]


@inl
def _jac_made(ctl, full, made):
    """Book a Jacobian refresh in ``ctl``; one that made no column changes nothing."""
    if made == 0:
        return
    ctl[0] = 1.0
    ctl[5] += 1.0
    ctl[3] = 0.0
    ctl[1] = -1.0
    if full:
        ctl[12] = 0.0
    else:
        ctl[12] += 1.0
        ctl[13] = 1.0


@jit
def _newton(x, h, xk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS, xscale,
            st, sc, la, jvals, fk, bvec, ctl):
    """One backward-Euler step of size h from x into xk by damped modified Newton.

    ``ctl``: [jac_fresh, lu_h, iterations of last solve, jac_age, need_jac, Jacobians made, stalls,
    argmax state, work used, work budget, banked work, this step's allowance, partial Jacobians since
    the last whole one, whether this step made a partial one, whether the last step can be carried
    on, its length]; need_jac 1 asks for a refresh, 2 for
    a whole Jacobian. Every iterate is
    a whole (possibly uniformly damped) Newton update, so each flux's mass and energy leave one
    node and enter the next: any iterate conserves like a converged one and is safe to force
    when the budget runs out.
    Returns success.
    """
    n = x.shape[0]
    nn = NI.shape[0]
    cscale = sc[11]
    sowner = st[4]
    if ctl[4] > 0.0:
        # a partial refresh unless a full one was asked for (ctl[4] = 2), or this step
        # already made one, or it is time for a full one
        full = ctl[4] > 1.5 or ctl[13] > 0.0 or ctl[12] >= STALE_FULL
        rhs(x, fk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)
        made = _jacobian(x, NI, NF, LI, LF, LV, fl, W, FN, FV, NS, xscale, st, sc, jvals, lout, full)
        ctl[8] += 1.0 + JAC_COST * made / n
        _jac_made(ctl, full, made)
        ctl[4] = 0.0
    _line_scales(h, NI, LI, xscale, cscale)
    if ctl[1] != h:
        if not _factor(h, jvals, st, la):
            return False
        ctl[1] = h
    _guess(x, h, xk, NI, sc[18], ctl)
    err_prev = 1e30
    damp = 1.0
    limit = NEWTON_MAX
    converged = False
    it = 0
    while it < limit:
        ctl[8] += 1.0
        if ctl[8] > ctl[11]:
            if it == 0:
                _hold(x, xk)  # a guess is not an update: it need not conserve
            return False
        rhs(xk, fk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)
        for i in range(n):
            bvec[i] = -(xk[i] - x[i] - h * fk[i])
        _solve(la, bvec)
        for i in range(n):
            if not math.isfinite(bvec[i]):
                if it == 0:
                    _hold(x, xk)
                return False  # before touching xk, so it is never left half-updated
        # the size of the full update measures how Newton converges, before any chop
        raw = 0.0
        for i in range(n):
            e = abs(bvec[i]) / cscale[i]
            if e > raw:
                raw = e
        raw_nodes = 0.0
        if it == 0:
            raw_nodes = _pressure_move(bvec, NI, W, sowner, sc[12], sc[13])
        chopped = _chop(xk, bvec, NI, NF, fl, xscale, W)
        if it >= 1 and raw >= ACCEPT_TOL:
            if raw > 0.9 * err_prev:
                # the update is not shrinking: Newton is circling a switch (a check
                # valve snapping open and shut against a stiff liquid line). Shorter
                # steps settle where full ones overshoot; uniform, so it still conserves
                damp = max(0.5 * damp, DAMP_MIN)
                limit = NEWTON_MAX + DAMP_EXTRA
            elif raw < 0.5 * err_prev:
                damp = min(2.0 * damp, 1.0)
        elif it >= 1 and raw >= NEWTON_TOL and raw > 0.9 * err_prev and damp == 1.0:
            # close, but not shrinking: a stiff liquid node on a square-root flow law
            # flips between two iterates either side of where it settles (each full
            # update about minus the last). Half of one lands between them
            damp = 0.5
            limit = NEWTON_MAX + DAMP_EXTRA
        elif it >= 1:
            damp = 1.0  # close enough: full steps converge from here
        if damp < 1.0:
            for i in range(n):
                bvec[i] *= damp
        err = 0.0
        for i in range(n):
            d = bvec[i]
            xk[i] += d
            e = abs(d) / cscale[i]
            if e > err:
                err = e
                ctl[7] = i
        ctl[2] = it + 1
        if err < NEWTON_TOL and not chopped and damp == 1.0:
            converged = True
            break
        if it >= 1 and not chopped and damp == 1.0 and err < ACCEPT_TOL and err > 0.5 * err_prev:
            # stalled on a kink of the interpolated tables, already close: take it
            ctl[6] += 1.0
            converged = True
            break
        if it + 1 < limit and ((it == 0 and raw_nodes > NEWTON_REJAC) or (it >= 1 and _slow(raw, err_prev))):
            # a huge first update, or slow convergence: re-linearize at the current iterate
            full = ctl[13] > 0.0 or ctl[12] >= STALE_FULL
            rhs(xk, fk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)
            made = _jacobian(xk, NI, NF, LI, LF, LV, fl, W, FN, FV, NS, xscale, st, sc, jvals, lout, full)
            if made == 0:  # nothing moved: the stale part is somewhere the test misses
                made = _jacobian(xk, NI, NF, LI, LF, LV, fl, W, FN, FV, NS, xscale, st, sc, jvals, lout, True)
                full = True
            ctl[8] += 1.0 + JAC_COST * made / n
            _jac_made(ctl, full, made)
            _line_scales(h, NI, LI, xscale, cscale)
            if not _factor(h, jvals, st, la):
                return False
            ctl[1] = h
        err_prev = raw
        it += 1
    if not converged:
        if chopped or damp < 1.0 or err > ACCEPT_TOL:
            return False
        if NEWTON_MAX > 1:
            ctl[6] += 1.0
    # tank liquid regions may run dry; clamp tiny negatives from round-off
    for i in range(nn):
        if NI[i, N_KIND] == NODE_TANK_LIQUID:
            sx = NI[i, N_SX]
            if xk[sx] < 1e-12:
                xk[sx + 1] = xk[sx + 1] / max(abs(xk[sx]), 1e-30) * 1e-12 if xk[sx] != 0.0 else 0.0
                xk[sx] = 1e-12
        elif NI[i, N_KIND] != NODE_BOUNDARY and NI[i, N_WALL] and xk[NI[i, N_SX] + 2] <= 1.0:
            return False
    return True


@jit
def _physical(x, NI):
    for i in range(x.shape[0]):
        if not math.isfinite(x[i]):
            return False
    for i in range(NI.shape[0]):
        if NI[i, N_KIND] != NODE_VOLUME:
            continue
        m = x[NI[i, N_SX]]
        gx = NI[i, N_GX]
        if gx >= 0:
            m = max(m, 0.0) + max(x[gx], 0.0)
        if m <= 0.0:
            return False
    return True


@jit
def _keep_split(NI, W):
    """Remember mixed nodes' state at an accepted step, to start the next solves from."""
    for i in range(NI.shape[0]):
        if NI[i, N_GX] >= 0:
            W[i, W_U0] = W[i, W_U]
            W[i, W_LT0] = W[i, W_LT]
            W[i, W_T0] = W[i, W_T]
            W[i, W_REG0] = W[i, W_REG]


@inl
def _pilot_on(k, LV):
    """Whether actuator link k's pilot is filling it: its valve is held away from its normal state."""
    cmd = LV[int(LV[k, V_VALVE]), V_CMD]
    return cmd < 0.5 if LV[k, V_NO] > 0.5 else cmd > 0.5


@inl
def _actuate(k, dt, NI, NF, LI, LF, LV, W, fl):
    """One step of the spring-return pneumatic actuator on link k, explicitly.

    Its pilot solenoid fills the actuator from the supply while the valve is commanded
    away from its normal state (open for normally closed, closed for normally open) and
    exhausts it to the atmosphere otherwise. A supply below the actuator's pressure takes
    air back. The actuator's gauge pressure, between the pressure where the spring starts
    to give and full stroke, sets where its valve is driven to. Sets the draw on the
    supply for the step, which the link then carries as a fixed flow.

    All actuators exchanging air with one supply in a step move it together, so each
    takes at most its share of what leaves the supply and them level (the header
    expanding adiabatically): more would overshoot, and the overshoot rings.
    """
    a = LI[k, L_A]
    on = _pilot_on(k, LV)
    p_s = W[a, W_P]
    p = LV[k, V_PACT]
    vol = LV[k, V_VOL]
    cda = LF[k, LF_CDA]
    side = _q_side(a, DRAW_MIX, NI, W, fl)
    zrt = p_s / max(side[0], 1e-12)  # p/rho of the supply gas, which the actuator holds at its temperature
    gam = side[1]
    q = 0.0
    if on:
        if abs(p - p_s) < DP_AIR:
            pass  # charged: nothing flows, and the link is skipped
        else:
            share = vol
            if NI[a, N_KIND] != NODE_BOUNDARY:
                # every actuator on this supply exchanging air this step
                v_all = 0.0
                for j in range(LI.shape[0]):
                    if LI[j, L_CTRL] == CTRL_AIR and LI[j, L_A] == a:
                        v_all += LV[j, V_EXCH]
                v_s = NF[a, NF_VOL]
                share = vol * v_s / (v_s + gam * v_all)
            if p < p_s:
                q = min(_orifice_flow(cda, p_s, p, side[0], gam, False, 0.0), (p_s - p) * share / (zrt * dt))
            else:
                q = -min(_orifice_flow(cda, p, p_s, p / zrt, gam, False, 0.0), (p - p_s) * share / (zrt * dt))
        p += q * dt * zrt / vol
    elif p > ATM:
        q_out = _orifice_flow(cda, p, ATM, p / zrt, gam, False, 0.0)
        p = max(p - q_out * dt * zrt / vol, ATM)
    LV[k, V_PACT] = p
    LV[k, V_Q] = q
    no = LV[k, V_NO] > 0.5
    m = int(LV[k, V_VALVE])
    f = min(max((p - ATM - LF[k, LF_P1]) / (LF[k, LF_P2] - LF[k, LF_P1]), 0.0), 1.0)
    LV[m, V_TGT] = 1.0 - f if no else f


@jit
def advance(x, n_steps, dt, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS,
            xscale, st, sc, la,
            jvals, fk, bvec, xnew, ctl, stats, hist_p, hist_t, hist_m, hist_every):
    """Advance ``n_steps`` fixed steps of ``dt``.

    A step whose Newton iteration does not converge is retried as smaller
    sub-steps with a fresh Jacobian; simulated time stays on the fixed grid.
    Each step has a work budget (``ctl[9]``, in right-hand-side evaluations, plus up to
    ``WORK_BANK`` budgets that earlier easy steps left unspent, banked in ``ctl[10]``)
    so one hard step cannot stall real time: when it runs out, the last Newton iterate is taken if
    it is physical (every iterate is a whole, uniformly damped update, so it
    conserves mass and energy like a converged one), otherwise the state is held
    for the rest of the step. ``stats`` accumulates [sub-steps,
    Newton iterations, Jacobians, failed sub-steps, forced steps, steps taken
    without converging, steps whose state was held]. History rows are written every ``hist_every`` steps.
    """
    nl = LI.shape[0]
    hrow = 0
    held = False  # a step held its state: the scratch W is the rejected iterate's
    has_air = False
    has_reset = False
    has_burst = False
    for k in range(nl):
        if LI[k, L_CTRL] == CTRL_BURST:
            has_burst = True
        if LI[k, L_CTRL] == CTRL_AIR:
            has_air = True
        if LI[k, L_CTRL] == CTRL_REGULATOR and LF[k, LF_RESET] > 0.0:
            has_reset = True
    for s in range(n_steps):
        if held and (has_air or has_reset or has_burst):
            # the scratch holds the rejected iterate: actuators (and burst disks) read pressures from the kept state
            _node_props(x, NI, NF, fl, W)
            held = False
        if has_air:
            for k in range(nl):
                if LI[k, L_CTRL] == CTRL_AIR:
                    on = _pilot_on(k, LV) and abs(LV[k, V_PACT] - W[LI[k, L_A], W_P]) >= DP_AIR
                    LV[k, V_EXCH] = LV[k, V_VOL] if on else 0.0
            for k in range(nl):
                if LI[k, L_CTRL] == CTRL_AIR:
                    _actuate(k, dt, NI, NF, LI, LF, LV, W, fl)
        if has_reset:
            for k in range(nl):
                if LI[k, L_CTRL] == CTRL_REGULATOR and LF[k, LF_RESET] > 0.0:
                    # droop off: the setpoint rises until the outlet sits at it, between no
                    # reset (at lockup) and the whole droop band (wide open)
                    err = _reg_target(k, LF, W[LI[k, L_A], W_P]) - W[LI[k, L_B], W_P]
                    bias = LV[k, V_BIAS] + dt * LF[k, LF_RESET] * err
                    LV[k, V_BIAS] = min(max(bias, 0.0), LF[k, LF_P2])
        for k in range(nl):
            c = LI[k, L_CTRL]
            if c == CTRL_PUMP:
                # pressure switch on the outlet: starts at or below the low setting and
                # runs until the outlet reaches the high one
                p_out = W[LI[k, L_B], W_P]
                if LV[k, V_CMD] > 0.5 and p_out >= LF[k, LF_P2]:
                    LV[k, V_CMD] = 0.0
                elif LV[k, V_CMD] < 0.5 and p_out <= LF[k, LF_P1]:
                    LV[k, V_CMD] = 1.0
            if c == CTRL_BURST and LV[k, V_CMD] < 0.5:
                # a burst disk ruptures once the pressure across it reaches its burst pressure,
                # and stays open: nothing closes it again but a reset
                if W[LI[k, L_A], W_P] - W[LI[k, L_B], W_P] >= LF[k, LF_P1]:
                    LV[k, V_CMD] = 1.0
            if c == CTRL_VALVE or c == CTRL_PUMP or c == CTRL_BURST:
                # a pneumatic valve goes where its actuator's air drives it, not straight to its command
                d = (LV[k, V_CMD] if LV[k, V_AIR] < 0.0 else LV[k, V_TGT]) - LV[k, V_POS]
                if d > 0:
                    d = min(d, LV[k, V_RATE_OPEN] * dt)
                else:
                    d = max(d, -LV[k, V_RATE_CLOSE] * dt)
                LV[k, V_POS] += d
        ctl[3] += 1.0
        if ctl[3] >= JAC_MAX_AGE or ctl[2] > 3:
            ctl[4] = max(ctl[4], 1.0)
        ctl[0] = 0.0
        ctl[13] = 0.0
        remaining = dt
        h = dt
        ctl[8] = 0.0
        # this step may spend its own budget plus what easy steps saved: a hard
        # transient gets a few times the budget while the average stays bounded
        ctl[11] = ctl[9] + ctl[10]
        while remaining > 1e-15:
            h = min(h, remaining)
            ok = _newton(x, h, xnew, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS, xscale,
                         st, sc, la, jvals, fk, bvec, ctl)
            stats[1] += ctl[2]
            stats[2] += ctl[5]
            ctl[5] = 0.0
            if not ok:
                stats[3] += 1.0
                if h > dt * MIN_SUBSTEP and ctl[8] < ctl[11]:
                    h *= 0.5
                    if ctl[0] == 0.0:  # retry on a fresh, whole Jacobian unless this step already made one
                        ctl[4] = 2.0
                    continue
                # out of budget: take the iterate if it is physical, else hold. The
                # Jacobian is kept: a forced step must not make the next one pay for
                # a new Jacobian too, or a small budget never catches up
                stats[4] += 1.0
                ctl[14] = 0.0
                if h < remaining:
                    # the failed try was a short sub-step: force one over all the time
                    # left instead, or the rest of the step is lost and a node that keeps
                    # failing sub-steps stops evolving (trapped LOX under a purge stalls)
                    h = remaining
                    ctl[4] = 0.0  # on the Jacobian it has
                    ctl[11] = ctl[8] + FORCE_WORK
                    _newton(x, h, xnew, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS, xscale,
                            st, sc, la, jvals, fk, bvec, ctl)
                    stats[1] += ctl[2]
                if _physical(xnew, NI):
                    for i in range(x.shape[0]):
                        x[i] = xnew[i]
                    _keep_split(NI, W)
                else:
                    held = True
                    stats[6] += 1.0
                break
            if not _physical(xnew, NI):  # converged onto a non-physical state: retry smaller
                stats[3] += 1.0
                if h > dt * MIN_SUBSTEP and ctl[8] < ctl[11]:
                    h *= 0.5
                    if ctl[0] == 0.0:
                        ctl[4] = 2.0
                    continue
                stats[4] += 1.0
                ctl[14] = 0.0
                held = True
                stats[6] += 1.0
                break
            # a whole step taken at once can be carried on by the next one (_guess)
            whole = h == remaining
            xprev = sc[18]
            for i in range(x.shape[0]):
                xprev[i] = x[i]
                x[i] = xnew[i]
            ctl[14] = 1.0 if whole else 0.0
            ctl[15] = h
            _keep_split(NI, W)
            stats[5] += ctl[6]
            ctl[6] = 0.0
            remaining -= h
            stats[0] += 1.0
            if h < dt:
                h = min(2.0 * h, dt)
        ctl[10] = min(max(ctl[10] + ctl[9] - ctl[8], 0.0), WORK_BANK * ctl[9])
        if hist_every > 0 and (s + 1) % hist_every == 0 and hrow < hist_p.shape[0]:
            rhs(x, fk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)
            for i in range(NI.shape[0]):
                hist_p[hrow, i] = nout[i, O_P]
                hist_t[hrow, i] = nout[i, O_T]
            for k in range(nl):
                hist_m[hrow, k] = lout[k, LO_MDOT]
            hrow += 1
    rhs(x, fk, NI, NF, LI, LF, LV, fl, W, nout, lout, FN, FV, NS)
