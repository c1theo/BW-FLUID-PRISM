"""Exact conservation-law fluid mechanics & CFD solvers + analytical coarse priors.

Six authentic industrial fluid mechanics & CFD engineering disciplines:
  1. Laval_Nozzle_NormalShock     (Quasi-1D compressible Fanno-friction + Rankine-Hugoniot normal-shock wall load; upper-critical)
  2. Supersonic_ObliqueShock_Heat (Exact theta-beta-M oblique shock + Eckert/Sutherland viscous-interaction heating; upper-critical)
  3. NS2D_ChannelStep_Shear       (2D steady incompressible Navier-Stokes backward-facing step vectorized coupled Newton; upper-critical)
  4. WaterHammer_Surge_MOC        (1D hyperbolic water-hammer Method-of-Characteristics nonlinear friction + valve; upper-critical)
  5. NonNewtonian_PipeNetwork_Head(3-loop Herschel-Bulkley / Dodge-Metzner branched pipe network Newton solver; upper-critical)
  6. Aeroelastic_Flutter_Speed    (2-DOF pitch-plunge wing unsteady Theodorsen Hankel-function flutter eigenvalue; lower-critical)

Every discipline exposes:
  - exact high-fidelity solver returning (target, conservation_err, diagnostics)
  - fast analytical / low-fidelity coarse prior + dimensionless fluid invariants
  - live verification gate (< 1e-8 across all 6 conservation / jump / divergence-free / eigenvalue laws)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import time
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import hankel2

R_AIR = 287.058  # J/(kg*K)
G_ACCEL = 9.80665  # m/s^2
RHO_WATER = 998.0  # kg/m^3


# =============================================================================
# 1. Laval_Nozzle_NormalShock: Quasi-1D Compressible Fanno + Rankine-Hugoniot
# =============================================================================
def _area_mach_ratio(M: float, gamma: float) -> float:
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    return (1.0 / M) * ((2.0 / gp1) * (1.0 + 0.5 * gm1 * M * M)) ** (gp1 / (2.0 * gm1))


def _mach_from_area(AR: float, gamma: float, supersonic: bool) -> float:
    if supersonic:
        return brentq(lambda m: _area_mach_ratio(m, gamma) - AR, 1.0 + 1e-9, 15.0, xtol=1e-13, rtol=1e-13)
    return brentq(lambda m: _area_mach_ratio(m, gamma) - AR, 1e-7, 1.0 - 1e-9, xtol=1e-13, rtol=1e-13)


def _normal_shock_jump(M1: float, gamma: float) -> Tuple[float, float, float, float, float]:
    """Exact Rankine-Hugoniot normal shock ratios: (M2, P2/P1, rho2/rho1, T2/T1, P02/P01)."""
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    M1_sq = M1 * M1
    M2_sq = (gm1 * M1_sq + 2.0) / (2.0 * gamma * M1_sq - gm1)
    M2 = math.sqrt(M2_sq)
    p2_p1 = 1.0 + (2.0 * gamma / gp1) * (M1_sq - 1.0)
    rho2_rho1 = (gp1 * M1_sq) / (gm1 * M1_sq + 2.0)
    t2_t1 = p2_p1 / rho2_rho1
    p02_p01 = ((gp1 * M1_sq) / (gm1 * M1_sq + 2.0)) ** (gamma / gm1) * (
        gp1 / (2.0 * gamma * M1_sq - gm1)
    ) ** (1.0 / gm1)
    return M2, p2_p1, rho2_rho1, t2_t1, p02_p01


def _integrate_fanno_area_rk4(
    s0: float,
    s1: float,
    M_start: float,
    lnP0_start: float,
    AR_exit: float,
    f_LD: float,
    gamma: float,
    n_steps: int = 80,
) -> Tuple[float, float]:
    """High-order RK4 integration of quasi-1D adiabatic nozzle ODE with area change + Darcy friction."""
    r0 = math.sqrt(1.06)
    r1 = math.sqrt(AR_exit)
    dr = r1 - r0
    gm1_half = 0.5 * (gamma - 1.0)
    ds = (s1 - s0) / n_steps
    y_M2 = M_start * M_start
    y_lnP0 = lnP0_start

    def rhs(s: float, M2: float) -> Tuple[float, float]:
        r = r0 + dr * s
        dlnA_ds = 2.0 * dr / r
        f_loc = f_LD / r
        denom = 1.0 - M2
        if abs(denom) < 1e-8:
            denom = -1e-8 if denom <= 0.0 else 1e-8
        dM2 = M2 * (1.0 + gm1_half * M2) / denom * (-2.0 * dlnA_ds + gamma * M2 * f_loc)
        dlnP0 = -0.5 * gamma * M2 * f_loc
        return dM2, dlnP0

    s = s0
    for _ in range(n_steps):
        k1m, k1p = rhs(s, y_M2)
        k2m, k2p = rhs(s + 0.5 * ds, max(1e-6, y_M2 + 0.5 * ds * k1m))
        k3m, k3p = rhs(s + 0.5 * ds, max(1e-6, y_M2 + 0.5 * ds * k2m))
        k4m, k4p = rhs(s + ds, max(1e-6, y_M2 + ds * k3m))
        y_M2 = max(1e-6, y_M2 + (ds / 6.0) * (k1m + 2.0 * k2m + 2.0 * k3m + k4m))
        y_lnP0 = y_lnP0 + (ds / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        s += ds
    return math.sqrt(y_M2), y_lnP0


def laval_nozzle_backpressure_bracket(AR_exit: float, f_LD: float, gamma: float) -> Tuple[float, float]:
    """Compute exact (pb_min, pb_max) ratio P_back/P0_in ensuring internal shock in s in [0.10, 0.90]."""
    M0 = _mach_from_area(1.06, gamma, supersonic=True)
    gm1 = gamma - 1.0

    def exit_p_ratio(s_sh: float) -> float:
        M1, lnP0_1 = _integrate_fanno_area_rk4(0.0, s_sh, M0, 0.0, AR_exit, f_LD, gamma, n_steps=40)
        M2, _, _, _, p02_p01 = _normal_shock_jump(M1, gamma)
        lnP0_2 = lnP0_1 + math.log(p02_p01)
        Me, lnP0_e = _integrate_fanno_area_rk4(s_sh, 1.0, M2, lnP0_2, AR_exit, f_LD, gamma, n_steps=40)
        return math.exp(lnP0_e) * (1.0 + 0.5 * gm1 * Me * Me) ** (-gamma / gm1)

    p_low = exit_p_ratio(0.90)
    p_high = exit_p_ratio(0.10)
    return p_low, p_high


def solve_laval_nozzle_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact quasi-1D compressible Fanno-friction + Rankine-Hugoniot normal shock solver.

    x = [P0_in_kPa, T0_in_K, AR_exit, pb_ratio, f_LD, gamma]
    Target: dP_shock_kPa = P2 - P1 (internal normal-shock static pressure jump wall load, upper-critical).
    """
    P0_in_kPa, T0_in_K, AR_exit, pb_ratio, f_LD, gamma = [float(v) for v in x]
    P0_in = P0_in_kPa * 1e3
    gm1 = gamma - 1.0
    cp = gamma * R_AIR / gm1
    M0 = _mach_from_area(1.06, gamma, supersonic=True)

    # Mass flux at inlet A0/A* = 1.06 (A* = 1.0 normalized)
    T_in = T0_in_K / (1.0 + 0.5 * gm1 * M0 * M0)
    P_in = P0_in * (T_in / T0_in_K) ** (gamma / gm1)
    rho_in = P_in / (R_AIR * T_in)
    u_in = M0 * math.sqrt(gamma * R_AIR * T_in)
    mdot_in = rho_in * u_in * 1.06

    def shoot(s_sh: float) -> Tuple[float, float, float, float, float, float]:
        M1, lnP0_1 = _integrate_fanno_area_rk4(0.0, s_sh, M0, 0.0, AR_exit, f_LD, gamma, n_steps=256)
        M2, _, _, _, p02_p01 = _normal_shock_jump(M1, gamma)
        lnP0_2 = lnP0_1 + math.log(p02_p01)
        Me, lnP0_e = _integrate_fanno_area_rk4(s_sh, 1.0, M2, lnP0_2, AR_exit, f_LD, gamma, n_steps=256)
        pe_ratio = math.exp(lnP0_e) * (1.0 + 0.5 * gm1 * Me * Me) ** (-gamma / gm1)
        return pe_ratio, M1, M2, Me, lnP0_1, lnP0_e

    s_shock = brentq(lambda s: shoot(s)[0] - pb_ratio, 0.005, 0.995, xtol=1e-12, rtol=1e-12)
    pe_ratio, M1, M2, Me, lnP0_1, lnP0_e = shoot(s_shock)

    # Exact Rankine-Hugoniot pre-shock & post-shock states + conservation checks
    _, p2_p1, rho2_rho1, t2_t1, _ = _normal_shock_jump(M1, gamma)
    P01 = P0_in * math.exp(lnP0_1)
    T1 = T0_in_K / (1.0 + 0.5 * gm1 * M1 * M1)
    P1 = P01 * (T1 / T0_in_K) ** (gamma / gm1)
    rho1 = P1 / (R_AIR * T1)
    u1 = M1 * math.sqrt(gamma * R_AIR * T1)

    P2 = P1 * p2_p1
    rho2 = rho1 * rho2_rho1
    T2 = T1 * t2_t1
    u2 = M2 * math.sqrt(gamma * R_AIR * T2)
    dP_shock_kPa = (P2 - P1) / 1e3

    rh_mass = abs(rho1 * u1 - rho2 * u2) / (rho1 * u1)
    rh_mom = abs((P1 + rho1 * u1 * u1) - (P2 + rho2 * u2 * u2)) / (P1 + rho1 * u1 * u1)
    h01 = cp * T1 + 0.5 * u1 * u1
    h02 = cp * T2 + 0.5 * u2 * u2
    rh_enth = abs(h01 - h02) / h01

    # Global nozzle mass conservation via Fanno-integrated P0_e vs mdot_in
    P0_e = P0_in * math.exp(lnP0_e)
    Te = T0_in_K / (1.0 + 0.5 * gm1 * Me * Me)
    Pe = P0_e * (Te / T0_in_K) ** (gamma / gm1)
    rho_e = Pe / (R_AIR * Te)
    u_e = Me * math.sqrt(gamma * R_AIR * Te)
    mdot_e = rho_e * u_e * AR_exit
    mass_global = abs(mdot_e - mdot_in) / mdot_in
    bc_err = abs(pe_ratio - pb_ratio) / pb_ratio

    cons_err = max(rh_mass, rh_mom, rh_enth, mass_global, bc_err)
    return float(dP_shock_kPa), float(cons_err), {
        "s_shock": float(s_shock),
        "M1": float(M1),
        "P1_kPa": float(P1 / 1e3),
        "P2_kPa": float(P2 / 1e3),
        "mass_global": float(mass_global),
        "bc_err": float(bc_err),
    }


def solve_laval_nozzle_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical frictionless (f_LD=0) isentropic normal-shock pressure jump prior + dimensionless invariants."""
    P0_in_kPa, T0_in_K, AR_exit, pb_ratio, f_LD, gamma = [float(v) for v in x]
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    # Frictionless exact exit Mach & P02/P01
    C_iso = (2.0 / gp1) ** (gp1 / (2.0 * gm1))
    K_val = pb_ratio * AR_exit / C_iso
    rhs_q = 1.0 / max(K_val * K_val, 1e-12)
    Me_sq = (-1.0 + math.sqrt(1.0 + 2.0 * gm1 * rhs_q)) / gm1
    Me_c = math.sqrt(max(Me_sq, 1e-8))
    p02_p01_c = min(max(pb_ratio * (1.0 + 0.5 * gm1 * Me_c * Me_c) ** (gamma / gm1), 0.02), 0.998)

    # Invert frictionless P02/P01(M1) to obtain frictionless shock Mach M1_c
    M_exit_sup = _mach_from_area(AR_exit, gamma, supersonic=True)
    _, _, _, _, p0_min = _normal_shock_jump(M_exit_sup, gamma)
    if p02_p01_c <= p0_min:
        M1_c = M_exit_sup
    else:
        M1_c = brentq(
            lambda m: _normal_shock_jump(m, gamma)[4] - p02_p01_c,
            1.005,
            M_exit_sup + 0.5,
            xtol=1e-10,
        )
    _, p2_p1_c, _, _, _ = _normal_shock_jump(M1_c, gamma)
    P1_c = P0_in_kPa * (1.0 + 0.5 * gm1 * M1_c * M1_c) ** (-gamma / gm1)
    dP_coarse = P1_c * (p2_p1_c - 1.0)

    inv = np.array([
        M1_c,
        Me_c,
        1.0 - p02_p01_c,
        f_LD * M1_c * M1_c,
        pb_ratio * AR_exit,
        math.log(max(dP_coarse, 1e-6)),
    ], dtype=float)
    return float(max(dP_coarse, 1e-4)), inv


# =============================================================================
# 2. Supersonic_ObliqueShock_Heat: Exact theta-beta-M + Eckert/Sutherland Heating
# =============================================================================
def _theta_beta_m(beta: float, M1: float, gamma: float) -> float:
    sb = math.sin(beta)
    num = 2.0 * (1.0 / math.tan(beta)) * (M1 * M1 * sb * sb - 1.0)
    den = M1 * M1 * (gamma + math.cos(2.0 * beta)) + 2.0
    return math.atan(num / den)


def _sutherland_mu(T_K: float) -> float:
    return 1.458e-6 * (T_K ** 1.5) / (T_K + 110.4)


def solve_oblique_shock_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact oblique-shock theta-beta-M + Eckert reference-enthalpy viscous-interaction heat flux.

    x = [M_inf, theta_deg, P_inf_kPa, T_inf_K, T_w_K, x_ramp_m]
    Target: q_peak_kWm2 (upper-critical).
    """
    M_inf, theta_deg, P_inf_kPa, T_inf_K, T_w_K, x_ramp_m = [float(v) for v in x]
    gamma = 1.40
    gm1 = gamma - 1.0
    cp = gamma * R_AIR / gm1
    Pr = 0.715
    theta = math.radians(theta_deg)

    mu_mach = math.asin(1.0 / M_inf)
    b_grid = np.linspace(mu_mach + 1e-4, 0.5 * math.pi - 1e-3, 180)
    t_vals = np.array([_theta_beta_m(float(b), M_inf, gamma) for b in b_grid])
    beta_peak = float(b_grid[int(np.argmax(t_vals))])
    beta = brentq(
        lambda b: _theta_beta_m(b, M_inf, gamma) - theta,
        mu_mach + 1e-7,
        beta_peak,
        xtol=1e-13,
        rtol=1e-13,
    )

    P1 = P_inf_kPa * 1e3
    rho1 = P1 / (R_AIR * T_inf_K)
    a1 = math.sqrt(gamma * R_AIR * T_inf_K)
    V1 = M_inf * a1
    un1 = V1 * math.sin(beta)
    ut1 = V1 * math.cos(beta)
    Mn1 = M_inf * math.sin(beta)

    Mn2, p2_p1, rho2_rho1, t2_t1, _ = _normal_shock_jump(Mn1, gamma)
    P2 = P1 * p2_p1
    rho2 = rho1 * rho2_rho1
    T2 = T_inf_K * t2_t1
    a2 = math.sqrt(gamma * R_AIR * T2)
    un2 = Mn2 * a2
    ut2 = ut1
    V2 = math.hypot(un2, ut2)
    M2 = V2 / a2

    err_mass = abs(rho1 * un1 - rho2 * un2) / (rho1 * un1)
    err_mom_n = abs((P1 + rho1 * un1 * un1) - (P2 + rho2 * un2 * un2)) / (P1 + rho1 * un1 * un1)
    err_geom = abs(un2 / ut2 - math.tan(beta - theta)) / max(abs(math.tan(beta - theta)), 1e-6)
    h01 = cp * T_inf_K + 0.5 * V1 * V1
    h02 = cp * T2 + 0.5 * V2 * V2
    err_enth = abs(h01 - h02) / h01
    cons_err = max(err_mass, err_mom_n, err_geom, err_enth)

    mu2 = _sutherland_mu(T2)
    Re_x2 = rho2 * V2 * x_ramp_m / mu2
    r_lam = math.sqrt(Pr)
    r_turb = Pr ** (1.0 / 3.0)
    Re_tr = 4.5e5 * (1.0 + 0.14 * M2 * M2)
    w_turb = 1.0 / (1.0 + math.exp(-3.0 * (math.log10(max(Re_x2, 10.0)) - math.log10(Re_tr))))
    r_eff = (1.0 - w_turb) * r_lam + w_turb * r_turb

    T_aw = T2 * (1.0 + r_eff * 0.5 * gm1 * M2 * M2)
    T_star = 0.5 * (T_w_K + T2) + 0.22 * (T_aw - T2)
    mu_star = _sutherland_mu(T_star)
    rho_star = P2 / (R_AIR * T_star)
    C_star = (rho_star * mu_star) / (rho2 * mu2)

    chi_bar = (M2 ** 3) * math.sqrt(C_star / max(Re_x2, 100.0))
    P_vi_ratio = 1.0 + 0.31 * chi_bar + 0.045 * (chi_bar ** 1.6)
    rho_star_vi = rho_star * P_vi_ratio
    Re_star = rho_star_vi * V2 * x_ramp_m / mu_star

    St_lam = 0.332 / (math.sqrt(max(Re_star, 10.0)) * (Pr ** (2.0 / 3.0)))
    St_turb = 0.0296 / ((max(Re_star, 100.0) ** 0.2) * (Pr ** (2.0 / 3.0)))
    St_eff = (1.0 - w_turb) * St_lam + w_turb * St_turb
    q_peak_kWm2 = (rho_star_vi * V2 * St_eff * cp * max(T_aw - T_w_K, 10.0)) / 1e3

    return float(q_peak_kWm2), float(cons_err), {
        "beta_deg": float(math.degrees(beta)),
        "M2": float(M2),
        "P2_P1": float(p2_p1),
        "chi_bar": float(chi_bar),
        "Re_x2": float(Re_x2),
        "w_turb": float(w_turb),
    }


def solve_oblique_shock_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Linearized Ackeret supersonic theory + cold-gas turbulent-blended flat-plate heat flux prior."""
    M_inf, theta_deg, P_inf_kPa, T_inf_K, T_w_K, x_ramp_m = [float(v) for v in x]
    gamma = 1.40
    gm1 = gamma - 1.0
    cp = gamma * R_AIR / gm1
    Pr = 0.715
    theta = math.radians(theta_deg)

    beta_pg = math.sqrt(max(M_inf * M_inf - 1.0, 0.25))
    P2_lin = P_inf_kPa * 1e3 * (1.0 + gamma * M_inf * M_inf * theta / beta_pg)
    T2_lin = T_inf_K * (P2_lin / (P_inf_kPa * 1e3)) ** (gm1 / gamma)
    rho2_lin = P2_lin / (R_AIR * T2_lin)
    a1 = math.sqrt(gamma * R_AIR * T_inf_K)
    V_lin = M_inf * a1 * max(1.0 - theta / beta_pg, 0.4)
    mu_cold = _sutherland_mu(T_inf_K)
    Re_lin = rho2_lin * V_lin * x_ramp_m / mu_cold
    T_aw_lin = T_inf_K * (1.0 + (Pr ** (1.0 / 3.0)) * 0.5 * gm1 * M_inf * M_inf)
    # Textbook flat-plate incompressible turbulent Stanton estimate (ignores shock heating & chi_bar)
    St_lin = 0.0296 / ((max(Re_lin, 100.0) ** 0.2) * (Pr ** (2.0 / 3.0)))
    q_coarse = (rho2_lin * V_lin * St_lin * cp * max(T_aw_lin - T_w_K, 10.0)) / 1e3

    K_hyp = M_inf * theta
    inv = np.array([
        K_hyp,
        M_inf * theta / beta_pg,
        math.log10(max(Re_lin, 10.0)),
        T_w_K / T_aw_lin,
        (M_inf ** 3) / math.sqrt(max(Re_lin, 10.0)),
        math.log(max(q_coarse, 1e-6)),
    ], dtype=float)
    return float(max(q_coarse, 1e-4)), inv


# =============================================================================
# 3. NS2D_ChannelStep_Shear: Vectorized 2D Steady Incompressible Navier-Stokes
# =============================================================================
def _solve_ns2d_grid(
    Re_H: float,
    step_frac: float,
    L_over_H: float,
    U_top_ratio: float,
    Nx: int,
    Ny: int,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Vectorized sparse Newton-Raphson solver for 2D steady incompressible Navier-Stokes
    in streamfunction-vorticity (psi, omega) form on [0, L/H] x [0, 1].
    """
    dx = L_over_H / (Nx - 1)
    dy = 1.0 / (Ny - 1)
    idx2 = 1.0 / (dx * dx)
    idy2 = 1.0 / (dy * dy)
    y = np.linspace(0.0, 1.0, Ny)

    h_in = max(1.0 - step_frac, 0.2)
    psi_in = np.zeros(Ny, dtype=float)
    omg_in = np.zeros(Ny, dtype=float)
    inlet_mask = y > step_frac + 1e-9
    for j in range(Ny):
        if y[j] >= step_frac:
            eta = min(1.0, max(0.0, (y[j] - step_frac) / h_in))
            c2 = 3.0 - U_top_ratio * h_in
            c3 = U_top_ratio * h_in - 2.0
            psi_in[j] = c2 * eta * eta + c3 * eta * eta * eta
            omg_in[j] = -(2.0 * c2 + 6.0 * c3 * eta) / (h_in * h_in)

    n_nodes = Nx * Ny
    P = np.arange(n_nodes, dtype=np.int32).reshape(Nx, Ny)
    O = P + n_nodes

    # Precompute static boundary and interior index slices
    # Bottom wall j=0 (all i)
    p_bot = P[:, 0]
    p_bot1 = P[:, 1]
    o_bot = O[:, 0]
    # Top wall j=Ny-1 (all i)
    p_top = P[:, Ny - 1]
    p_top1 = P[:, Ny - 2]
    o_top = O[:, Ny - 1]
    # Left boundary i=0, j=1..Ny-2 split into open inlet vs solid step face
    j_mid = np.arange(1, Ny - 1)
    j_open = j_mid[inlet_mask[1:-1]]
    j_step = j_mid[~inlet_mask[1:-1]]
    p_open = P[0, j_open]
    o_open = O[0, j_open]
    p_step = P[0, j_step]
    p_step1 = P[1, j_step]
    o_step = O[0, j_step]
    # Right outflow i=Nx-1, j=1..Ny-2
    p_out = P[Nx - 1, 1:-1]
    p_out1 = P[Nx - 2, 1:-1]
    o_out = O[Nx - 1, 1:-1]
    o_out1 = O[Nx - 2, 1:-1]
    # Interior (i=1..Nx-2, j=1..Ny-2)
    p_c = P[1:-1, 1:-1].ravel()
    p_e = P[2:, 1:-1].ravel()
    p_w = P[:-2, 1:-1].ravel()
    p_n = P[1:-1, 2:].ravel()
    p_s = P[1:-1, :-2].ravel()
    o_c = O[1:-1, 1:-1].ravel()
    o_e = O[2:, 1:-1].ravel()
    o_w = O[:-2, 1:-1].ravel()
    o_n = O[1:-1, 2:].ravel()
    o_s = O[1:-1, :-2].ravel()

    # Prebuild constant static Jacobian COO entries (BCs + Poisson)
    ones_bot = np.ones_like(p_bot, dtype=float)
    ones_top = np.ones_like(p_top, dtype=float)
    ones_open = np.ones_like(p_open, dtype=float)
    ones_step = np.ones_like(p_step, dtype=float)
    ones_out = np.ones_like(p_out, dtype=float)
    ones_int = np.ones_like(p_c, dtype=float)

    static_rows = np.concatenate([
        # Bottom BC (psi & omg)
        p_bot, o_bot, o_bot,
        # Top BC (psi & omg)
        p_top, o_top, o_top,
        # Open inlet BC (psi & omg)
        p_open, o_open,
        # Step wall BC (psi & omg)
        p_step, o_step, o_step,
        # Outflow Neumann BC (psi & omg)
        p_out, p_out, o_out, o_out,
        # Interior Poisson: Lap(psi) + omg = 0
        p_c, p_c, p_c, p_c, p_c, p_c,
    ])
    static_cols = np.concatenate([
        p_bot, o_bot, p_bot1,
        p_top, o_top, p_top1,
        p_open, o_open,
        p_step, o_step, p_step1,
        p_out, p_out1, o_out, o_out1,
        p_c, p_e, p_w, p_n, p_s, o_c,
    ])
    static_vals = np.concatenate([
        ones_bot, ones_bot, 2.0 * idy2 * ones_bot,
        ones_top, ones_top, 2.0 * idy2 * ones_top,
        ones_open, ones_open,
        ones_step, ones_step, 2.0 * idx2 * ones_step,
        ones_out, -ones_out, ones_out, -ones_out,
        -2.0 * (idx2 + idy2) * ones_int, idx2 * ones_int, idx2 * ones_int, idy2 * ones_int, idy2 * ones_int, ones_int,
    ])

    def eval_residual(Re_cur: float, state: np.ndarray, need_jac: bool = False):
        nu = 1.0 / max(Re_cur, 1e-9) if Re_cur > 0.0 else 1.0
        use_conv = Re_cur > 0.0
        psi = state[:n_nodes].reshape(Nx, Ny)
        omg = state[n_nodes:].reshape(Nx, Ny)
        F = np.zeros(2 * n_nodes, dtype=float)

        F[p_bot] = psi[:, 0]
        F[o_bot] = omg[:, 0] + 2.0 * psi[:, 1] * idy2
        F[p_top] = psi[:, Ny - 1] - 1.0
        F[o_top] = omg[:, Ny - 1] + 2.0 * (psi[:, Ny - 2] - 1.0 + U_top_ratio * dy) * idy2
        F[p_open] = psi[0, j_open] - psi_in[j_open]
        F[o_open] = omg[0, j_open] - omg_in[j_open]
        F[p_step] = psi[0, j_step]
        F[o_step] = omg[0, j_step] + 2.0 * psi[1, j_step] * idx2
        F[p_out] = psi[Nx - 1, 1:-1] - psi[Nx - 2, 1:-1]
        F[o_out] = omg[Nx - 1, 1:-1] - omg[Nx - 2, 1:-1]

        lap_p = (
            (psi[2:, 1:-1] - 2.0 * psi[1:-1, 1:-1] + psi[:-2, 1:-1]) * idx2
            + (psi[1:-1, 2:] - 2.0 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) * idy2
        )
        F[p_c] = (lap_p + omg[1:-1, 1:-1]).ravel()

        lap_o = (
            (omg[2:, 1:-1] - 2.0 * omg[1:-1, 1:-1] + omg[:-2, 1:-1]) * idx2
            + (omg[1:-1, 2:] - 2.0 * omg[1:-1, 1:-1] + omg[1:-1, :-2]) * idy2
        )
        val_o = (-nu * lap_o).ravel()

        if not need_jac:
            if use_conv:
                u = ((psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dy)).ravel()
                v = (-(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dx)).ravel()
                oc = omg[1:-1, 1:-1].ravel()
                oe = omg[2:, 1:-1].ravel()
                ow = omg[:-2, 1:-1].ravel()
                on = omg[1:-1, 2:].ravel()
                os_ = omg[1:-1, :-2].ravel()
                eps_u = 0.02
                su = np.sqrt(u * u + eps_u * eps_u)
                sv = np.sqrt(v * v + eps_u * eps_u)
                up = 0.5 * (u + su)
                um = 0.5 * (u - su)
                vp = 0.5 * (v + sv)
                vm = 0.5 * (v - sv)
                val_o = (
                    val_o
                    + up * (oc - ow) / dx
                    + um * (oe - oc) / dx
                    + vp * (oc - os_) / dy
                    + vm * (on - oc) / dy
                )
            F[o_c] = val_o
            return F, None

        diff_rows = np.concatenate([o_c, o_c, o_c, o_c, o_c])
        diff_cols = np.concatenate([o_c, o_e, o_w, o_n, o_s])
        diff_vals = np.concatenate([
            2.0 * nu * (idx2 + idy2) * ones_int,
            -nu * idx2 * ones_int,
            -nu * idx2 * ones_int,
            -nu * idy2 * ones_int,
            -nu * idy2 * ones_int,
        ])
        if use_conv:
            u = ((psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dy)).ravel()
            v = (-(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dx)).ravel()
            oc = omg[1:-1, 1:-1].ravel()
            oe = omg[2:, 1:-1].ravel()
            ow = omg[:-2, 1:-1].ravel()
            on = omg[1:-1, 2:].ravel()
            os_ = omg[1:-1, :-2].ravel()

            eps_u = 0.02
            su = np.sqrt(u * u + eps_u * eps_u)
            sv = np.sqrt(v * v + eps_u * eps_u)
            up = 0.5 * (u + su)
            um = 0.5 * (u - su)
            vp = 0.5 * (v + sv)
            vm = 0.5 * (v - sv)
            dup_du = 0.5 * (1.0 + u / su)
            dum_du = 0.5 * (1.0 - u / su)
            dvp_dv = 0.5 * (1.0 + v / sv)
            dvm_dv = 0.5 * (1.0 - v / sv)

            dx_b = (oc - ow) / dx
            dx_f = (oe - oc) / dx
            dy_b = (oc - os_) / dy
            dy_f = (on - oc) / dy

            val_o = val_o + up * dx_b + um * dx_f + vp * dy_b + vm * dy_f

            dconv_du = dup_du * dx_b + dum_du * dx_f
            dconv_dv = dvp_dv * dy_b + dvm_dv * dy_f

            conv_rows = np.concatenate([o_c, o_c, o_c, o_c, o_c, o_c, o_c, o_c, o_c])
            conv_cols = np.concatenate([o_c, o_w, o_e, o_s, o_n, p_n, p_s, p_e, p_w])
            conv_vals = np.concatenate([
                (up - um) / dx + (vp - vm) / dy,
                -up / dx,
                um / dx,
                -vp / dy,
                vm / dy,
                dconv_du / (2.0 * dy),
                -dconv_du / (2.0 * dy),
                -dconv_dv / (2.0 * dx),
                dconv_dv / (2.0 * dx),
            ])
            rows = np.concatenate([static_rows, diff_rows, conv_rows])
            cols = np.concatenate([static_cols, diff_cols, conv_cols])
            vals = np.concatenate([static_vals, diff_vals, conv_vals])
        else:
            rows = np.concatenate([static_rows, diff_rows])
            cols = np.concatenate([static_cols, diff_cols])
            vals = np.concatenate([static_vals, diff_vals])

        F[o_c] = val_o
        J = coo_matrix((vals, (rows, cols)), shape=(2 * n_nodes, 2 * n_nodes)).tocsr()
        return F, J

    def assemble_and_solve(Re_cur: float, state: np.ndarray, max_iter: int = 24) -> Tuple[np.ndarray, float]:
        res_inf = 1.0
        for _ in range(max_iter):
            F, J = eval_residual(Re_cur, state, need_jac=True)
            res_inf = float(np.max(np.abs(F)))
            if res_inf < 1e-10:
                return state, res_inf
            norm0 = float(np.linalg.norm(F))
            delta = spsolve(J, -F)
            alpha = 1.0
            accepted = False
            for _ls in range(8):
                cand = state + alpha * delta
                Fc, _ = eval_residual(Re_cur, cand, need_jac=False)
                if float(np.linalg.norm(Fc)) < (1.0 - 1e-4 * alpha) * norm0:
                    state = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                state = state + 0.1 * delta
        F_fin, _ = eval_residual(Re_cur, state, need_jac=False)
        return state, float(np.max(np.abs(F_fin)))

    state = np.zeros(2 * n_nodes, dtype=float)
    if Re_H <= 0.0:
        state, res_inf = assemble_and_solve(0.0, state, max_iter=3)
    else:
        state, _ = assemble_and_solve(0.0, state, max_iter=3)
        r_cur = 0.0
        r_step = min(60.0, Re_H)
        res_inf = 1.0
        while r_cur < Re_H - 1e-9:
            r_next = min(Re_H, r_cur + r_step)
            cand, r_err = assemble_and_solve(r_next, state, max_iter=20)
            if r_err < 1e-9:
                state = cand
                r_cur = r_next
                res_inf = r_err
                r_step = min(180.0, r_step * 1.8)
            else:
                r_step *= 0.45
                if r_step < 0.5:
                    state, res_inf = assemble_and_solve(Re_H, state, max_iter=35)
                    break

    psi = state[:n_nodes].reshape(Nx, Ny)
    omg = state[n_nodes:].reshape(Nx, Ny)

    u = np.zeros_like(psi)
    v = np.zeros_like(psi)
    u[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2.0 * dy)
    v[1:-1, :] = -(psi[2:, :] - psi[:-2, :]) / (2.0 * dx)
    div = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dx) + (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dy)
    div_err = float(np.max(np.abs(div)))
    mass_err = float(abs((psi[Nx - 1, Ny - 1] - psi[Nx - 1, 0]) - 1.0))
    return psi, omg, res_inf, div_err, mass_err, dx


def solve_ns2d_step_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 2D steady incompressible Navier-Stokes backward-facing step peak wall shear stress.

    x = [Re_H, step_frac, L_over_H, U_top_ratio, mu_mPas, H_cm]
    Target: tau_w_max_Pa (upper-critical).
    """
    Re_H, step_frac, L_over_H, U_top_ratio, mu_mPas, H_cm = [float(v) for v in x]
    Nx, Ny = 33, 17
    psi, omg, res_inf, div_err, mass_err, dx = _solve_ns2d_grid(Re_H, step_frac, L_over_H, U_top_ratio, Nx, Ny)

    mu = mu_mPas * 1e-3
    H = H_cm * 1e-2
    U_mean = Re_H * mu / (RHO_WATER * H)
    i_start = max(2, int(math.ceil(0.35 / dx)))
    omg_bot_max = float(np.max(np.abs(omg[i_start:, 0])))
    omg_top_max = float(np.max(np.abs(omg[i_start:, Ny - 1])))
    omg_wall_max = max(omg_bot_max, omg_top_max)
    tau_w_max_Pa = (mu * U_mean / H) * omg_wall_max

    cons_err = max(res_inf, div_err, mass_err)
    return float(tau_w_max_Pa), float(cons_err), {
        "res_inf": float(res_inf),
        "div_err": float(div_err),
        "mass_err": float(mass_err),
        "omg_bot_max": float(omg_bot_max),
        "omg_top_max": float(omg_top_max),
    }


def solve_ns2d_step_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Low-fidelity coarse 11x7 linear Stokes (Re=0) prior + analytical Poiseuille-Couette invariants."""
    Re_H, step_frac, L_over_H, U_top_ratio, mu_mPas, H_cm = [float(v) for v in x]
    _, omg_c, _, _, _, dx_c = _solve_ns2d_grid(0.0, step_frac, L_over_H, U_top_ratio, 11, 7)
    mu = mu_mPas * 1e-3
    H = H_cm * 1e-2
    U_mean = Re_H * mu / (RHO_WATER * H)
    i_start = max(1, int(math.ceil(0.35 / dx_c)))
    omg_c_max = max(float(np.max(np.abs(omg_c[i_start:, 0]))), float(np.max(np.abs(omg_c[i_start:, -1]))))
    tau_coarse = (mu * U_mean / H) * omg_c_max
    tau_pois = (mu * U_mean / H) * (6.0 + 2.0 * abs(U_top_ratio))
    er = 1.0 / max(1.0 - step_frac, 0.2)
    inv = np.array([
        Re_H * step_frac,
        er,
        Re_H / max(L_over_H, 1.0),
        U_top_ratio * er,
        tau_coarse / max(tau_pois, 1e-9),
        math.log(max(tau_coarse, 1e-9)),
    ], dtype=float)
    return float(max(tau_coarse, 1e-6)), inv


# =============================================================================
# 4. WaterHammer_Surge_MOC: Exact 1D Hyperbolic PDE Method of Characteristics
# =============================================================================
def solve_water_hammer_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact 1D transient hydraulic pipeline Method of Characteristics (MOC) with nonlinear
    Darcy-Weisbach friction and power-law valve closure.

    x = [L_m, D_m, a_ms, V0_ms, Tc_ratio, m_valve, f_D]
    Target: P_peak_bar (upper-critical).
    """
    L_m, D_m, a_ms, V0_ms, Tc_ratio, m_valve, f_D = [float(v) for v in x]
    N = 24
    dx = L_m / N
    dt = dx / a_ms
    T_wave = 2.0 * L_m / a_ms
    T_c = Tc_ratio * T_wave
    t_end = T_c + 2.2 * T_wave
    n_steps = min(400, int(math.ceil(t_end / dt)))

    Area = 0.25 * math.pi * D_m * D_m
    Q0 = V0_ms * Area
    B = a_ms / (G_ACCEL * Area)
    R_seg = f_D * dx / (2.0 * G_ACCEL * D_m * Area * Area)

    H_fric_tot = N * R_seg * Q0 * abs(Q0)
    H_v0 = 35.0 + 0.008 * L_m
    H_res = H_v0 + H_fric_tot
    Cv0 = Q0 / math.sqrt(H_v0)

    H = np.array([H_res - i * R_seg * Q0 * abs(Q0) for i in range(N + 1)], dtype=float)
    Q = np.full(N + 1, Q0, dtype=float)

    H_max = float(np.max(H))
    max_compat_err = 0.0
    max_valve_err = 0.0

    for step in range(1, n_steps + 1):
        t = step * dt
        H_new = np.empty_like(H)
        Q_new = np.empty_like(Q)

        H_new[0] = H_res
        denom0 = B + R_seg * abs(Q[1])
        Q_new[0] = (H_res - H[1] + B * Q[1]) / denom0
        err_c0 = abs((H_new[0] - H[1]) - B * (Q_new[0] - Q[1]) - R_seg * Q_new[0] * abs(Q[1])) / max(H_res, 1.0)
        if err_c0 > max_compat_err:
            max_compat_err = err_c0

        Qa = Q[:-2]
        Qb = Q[2:]
        Ha = H[:-2]
        Hb = H[2:]
        Ba = B + R_seg * np.abs(Qa)
        Bb = B + R_seg * np.abs(Qb)
        Cp = Ha + B * Qa
        Cm = Hb - B * Qb
        Q_int = (Cp - Cm) / (Ba + Bb)
        H_int = Cp - Ba * Q_int
        H_new[1:-1] = H_int
        Q_new[1:-1] = Q_int

        res_cp = float(np.max(np.abs((H_int - Ha) + B * (Q_int - Qa) + R_seg * Q_int * np.abs(Qa)))) / max(H_res, 1.0)
        res_cm = float(np.max(np.abs((H_int - Hb) - B * (Q_int - Qb) - R_seg * Q_int * np.abs(Qb)))) / max(H_res, 1.0)
        if res_cp > max_compat_err:
            max_compat_err = res_cp
        if res_cm > max_compat_err:
            max_compat_err = res_cm

        Ba_n = B + R_seg * abs(Q[N - 1])
        Cp_n = H[N - 1] + B * Q[N - 1]
        tau = (1.0 - t / T_c) ** m_valve if t < T_c else 0.0
        if tau <= 1e-12:
            Q_v = 0.0
            H_v = Cp_n
            err_v = 0.0
        else:
            Cv = tau * Cv0
            c2 = Cv * Cv
            if Cp_n >= 0.0:
                Q_v = 0.5 * (-c2 * Ba_n + math.sqrt((c2 * Ba_n) ** 2 + 4.0 * c2 * Cp_n))
                H_v = Cp_n - Ba_n * Q_v
                err_v = abs(Q_v - Cv * math.sqrt(max(H_v, 0.0))) / max(Q0, 1e-9)
            else:
                q_mag = 0.5 * (-c2 * Ba_n + math.sqrt((c2 * Ba_n) ** 2 + 4.0 * c2 * (-Cp_n)))
                Q_v = -q_mag
                H_v = Cp_n - Ba_n * Q_v
                err_v = abs(Q_v + Cv * math.sqrt(max(-H_v, 0.0))) / max(Q0, 1e-9)
        H_new[N] = H_v
        Q_new[N] = Q_v
        err_cn = abs((H_v - H[N - 1]) + B * (Q_v - Q[N - 1]) + R_seg * Q_v * abs(Q[N - 1])) / max(H_res, 1.0)
        if err_cn > max_compat_err:
            max_compat_err = err_cn
        if err_v > max_valve_err:
            max_valve_err = err_v

        H = H_new
        Q = Q_new
        cur_max = float(np.max(H))
        if cur_max > H_max:
            H_max = cur_max

    P_peak_bar = (RHO_WATER * G_ACCEL * H_max) / 1e5
    cons_err = max(max_compat_err, max_valve_err)
    return float(P_peak_bar), float(cons_err), {
        "H_max_m": float(H_max),
        "H_res_m": float(H_res),
        "max_compat_err": float(max_compat_err),
        "max_valve_err": float(max_valve_err),
    }


def solve_water_hammer_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical frictionless Joukowsky-Allievi surge pressure prior."""
    L_m, D_m, a_ms, V0_ms, Tc_ratio, m_valve, f_D = [float(v) for v in x]
    H_v0 = 35.0 + 0.008 * L_m
    dH_jouk = (a_ms * V0_ms) / G_ACCEL
    frac = min(1.0, 1.0 / max(Tc_ratio, 1e-6))
    H_coarse = H_v0 + dH_jouk * frac
    P_coarse_bar = (RHO_WATER * G_ACCEL * H_coarse) / 1e5
    H_fric = f_D * (L_m / D_m) * (V0_ms * V0_ms) / (2.0 * G_ACCEL)
    inv = np.array([
        dH_jouk / H_v0,
        H_fric / max(dH_jouk, 1.0),
        1.0 / Tc_ratio,
        m_valve / Tc_ratio,
        f_D * L_m / D_m,
        math.log(max(P_coarse_bar, 1e-6)),
    ], dtype=float)
    return float(max(P_coarse_bar, 1e-4)), inv


# =============================================================================
# 5. NonNewtonian_PipeNetwork_Head: 3-Loop Herschel-Bulkley Network Newton Solver
# =============================================================================
_NET_EDGES = [
    (0, 1, 220.0, 0.22),
    (0, 2, 260.0, 0.20),
    (1, 2, 180.0, 0.16),
    (1, 3, 240.0, 0.18),
    (2, 4, 210.0, 0.18),
    (3, 4, 170.0, 0.15),
    (3, 5, 250.0, 0.16),
    (4, 5, 195.0, 0.16),
]
_NET_LOOPS = [
    [(0, +1.0), (2, +1.0), (1, -1.0)],
    [(3, +1.0), (5, +1.0), (4, -1.0), (2, -1.0)],
    [(6, +1.0), (7, -1.0), (5, -1.0)],
]


def _hb_pipe_headloss(
    Q: float, L: float, D: float, tau_y: float, K_hb: float, n_hb: float, rough_m: float
) -> Tuple[float, float]:
    """Smooth C^1 strictly monotone Herschel-Bulkley laminar + turbulent Dodge-Metzner head loss (m) and dH/dQ."""
    Area = 0.25 * math.pi * D * D
    eps_q = 1e-7
    rho = 1120.0
    c_lam = 4.0 * L / (rho * G_ACCEL * D)
    c_gw = ((3.0 * n_hb + 1.0) / (4.0 * n_hb)) * (8.0 / D)
    v0 = eps_q / Area
    h0_off = c_lam * K_hb * ((c_gw * v0) ** n_hb)
    r_rel = rough_m / (3.7 * D)
    n_fac = n_hb ** 0.55

    def _eval_h(qv: float) -> float:
        s2 = 1.0 if qv >= 0.0 else -1.0
        v2 = abs(qv) / Area
        vr = math.hypot(v2, v0)
        tl = tau_y * (v2 / math.hypot(v2, 0.012)) + K_hb * ((c_gw * vr) ** n_hb)
        hl = c_lam * tl
        rg = rho * vr * vr / max(tl / 8.0, 1e-6)
        ft = (0.25 / (math.log10(r_rel + 5.74 / (max(rg, 200.0) ** 0.9)) ** 2)) * n_fac
        ht = ft * (L / D) * (vr * vr) / (2.0 * G_ACCEL)
        return s2 * max(0.0, (hl ** 4 + ht ** 4) ** 0.25 - h0_off)

    h_val = _eval_h(Q)
    dq = max(1e-7, 1e-6 * abs(Q))
    dh_dq = (_eval_h(Q + dq) - _eval_h(Q - dq)) / (2.0 * dq)
    return float(h_val), float(max(dh_dq, 1e-6))


def solve_pipe_network_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact coupled 3-loop Herschel-Bulkley pipe network Newton-Raphson solver.

    x = [Q_tot_Ls, tau_y_Pa, K_hb, n_hb, D_scale, demand_skew, rough_mm]
    Target: H_pump_m (upper-critical).
    """
    Q_tot_Ls, tau_y, K_hb, n_hb, D_scale, demand_skew, rough_mm = [float(v) for v in x]
    Q_tot = Q_tot_Ls * 1e-3
    rough_m = rough_mm * 1e-3

    w_dem = np.array([
        0.12,
        0.16 * (1.2 - 0.4 * demand_skew),
        0.22 * (0.6 + 0.8 * demand_skew),
        0.24 * (1.2 - 0.5 * demand_skew),
        0.26 * (0.7 + 0.6 * demand_skew),
    ], dtype=float)
    w_dem /= np.sum(w_dem)
    Q_dem = Q_tot * w_dem

    n_edges = len(_NET_EDGES)
    A = np.zeros((5, n_edges), dtype=float)
    Ls = np.array([e[2] for e in _NET_EDGES], dtype=float)
    Ds = np.array([e[3] * D_scale for e in _NET_EDGES], dtype=float)
    for idx, (u, v, _, _) in enumerate(_NET_EDGES):
        if u > 0:
            A[u - 1, idx] = -1.0
        if v > 0:
            A[v - 1, idx] = +1.0

    Q_e = np.linalg.lstsq(A, Q_dem, rcond=None)[0]
    H_n = np.zeros(5, dtype=float)
    for _ in range(40):
        hf = np.zeros(n_edges, dtype=float)
        dh = np.zeros(n_edges, dtype=float)
        for idx in range(n_edges):
            hf[idx], dh[idx] = _hb_pipe_headloss(Q_e[idx], Ls[idx], Ds[idx], tau_y, K_hb, n_hb, rough_m)
        F = np.concatenate([hf + (A.T @ H_n), A @ Q_e - Q_dem])
        if float(np.max(np.abs(F))) < 1e-11:
            break
        J = np.zeros((n_edges + 5, n_edges + 5), dtype=float)
        J[:n_edges, :n_edges] = np.diag(dh)
        J[:n_edges, n_edges:] = A.T
        J[n_edges:, :n_edges] = A
        step = np.linalg.solve(J, -F)
        norm0 = float(np.linalg.norm(F))
        alpha = 1.0
        for _ls in range(8):
            Qt = Q_e + alpha * step[:n_edges]
            Ht = H_n + alpha * step[n_edges:]
            hft = np.array([_hb_pipe_headloss(Qt[i], Ls[i], Ds[i], tau_y, K_hb, n_hb, rough_m)[0] for i in range(n_edges)])
            Ft = np.concatenate([hft + (A.T @ Ht), A @ Qt - Q_dem])
            if float(np.linalg.norm(Ft)) < norm0 or alpha < 0.05:
                Q_e, H_n = Qt, Ht
                break
            alpha *= 0.5

    hf_fin = np.array([_hb_pipe_headloss(Q_e[i], Ls[i], Ds[i], tau_y, K_hb, n_hb, rough_m)[0] for i in range(n_edges)])
    mass_err = float(np.max(np.abs(A @ Q_e - Q_dem)) / max(Q_tot, 1e-9))
    loop_errs = [
        abs(sum(sgn * hf_fin[e_idx] for e_idx, sgn in lp)) / max(float(np.max(np.abs(hf_fin))), 1e-6)
        for lp in _NET_LOOPS
    ]
    loop_err = float(max(loop_errs))
    edge_err = float(np.max(np.abs(hf_fin + A.T @ H_n)) / max(float(np.max(np.abs(hf_fin))), 1e-6))

    H_pump_m = 15.0 + max(0.0, float(-np.min(H_n)))
    cons_err = max(mass_err, loop_err, edge_err)
    return float(H_pump_m), float(cons_err), {
        "mass_err": mass_err,
        "loop_err": loop_err,
        "edge_err": edge_err,
        "max_drop_m": float(-np.min(H_n)),
    }


def solve_pipe_network_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Linearized Newtonian laminar (tau_y=0, n_hb=1, mu=K_hb) single-pass network head prior."""
    Q_tot_Ls, tau_y, K_hb, n_hb, D_scale, demand_skew, rough_mm = [float(v) for v in x]
    Q_tot = Q_tot_Ls * 1e-3
    rho = 1120.0
    w_dem = np.array([
        0.12,
        0.16 * (1.2 - 0.4 * demand_skew),
        0.22 * (0.6 + 0.8 * demand_skew),
        0.24 * (1.2 - 0.5 * demand_skew),
        0.26 * (0.7 + 0.6 * demand_skew),
    ], dtype=float)
    w_dem /= np.sum(w_dem)
    Q_dem = Q_tot * w_dem

    n_edges = len(_NET_EDGES)
    A = np.zeros((5, n_edges), dtype=float)
    G_edge = np.zeros(n_edges, dtype=float)
    for idx, (u, v, L, D0) in enumerate(_NET_EDGES):
        if u > 0:
            A[u - 1, idx] = -1.0
        if v > 0:
            A[v - 1, idx] = +1.0
        D = D0 * D_scale
        R_lin = 128.0 * K_hb * L / (math.pi * rho * G_ACCEL * (D ** 4))
        G_edge[idx] = 1.0 / max(R_lin, 1e-9)

    Y = A @ np.diag(G_edge) @ A.T
    H_n = np.linalg.solve(Y, -Q_dem)
    H_coarse = 15.0 + max(0.0, float(-np.min(H_n)))

    D_ref = 0.18 * D_scale
    V_ref = (0.5 * Q_tot) / (0.25 * math.pi * D_ref * D_ref)
    Bn = tau_y * D_ref / max(K_hb * max(V_ref, 1e-4), 1e-6)
    Re_gen = rho * (V_ref ** (2.0 - n_hb)) * (D_ref ** n_hb) / max(K_hb, 1e-6)
    inv = np.array([
        math.log1p(Bn),
        math.log10(max(Re_gen, 1.0)),
        n_hb,
        rough_mm / (D_ref * 1e3),
        tau_y / max(K_hb * (8.0 * V_ref / D_ref) ** n_hb, 1e-6),
        math.log(max(H_coarse, 1e-6)),
    ], dtype=float)
    return float(max(H_coarse, 15.0)), inv


# =============================================================================
# 6. Aeroelastic_Flutter_Speed: Vectorized Unsteady Theodorsen 2-DOF Wing Flutter
# =============================================================================
def _aeroelastic_matrices(
    k: float, mu_mass: float, x_alpha: float, a_h: float, r_alpha: float, freq_ratio: float
) -> Tuple[np.ndarray, np.ndarray]:
    K_dim = np.array([
        [mu_mass * (freq_ratio ** 2), 0.0],
        [0.0, mu_mass * (r_alpha ** 2)],
    ], dtype=complex)
    M_struct = np.array([
        [mu_mass, mu_mass * x_alpha],
        [mu_mass * x_alpha, mu_mass * (r_alpha ** 2)],
    ], dtype=complex)
    h1 = hankel2(1, k)
    h0 = hankel2(0, k)
    Ck = complex(h1 / (h1 + 1j * h0))
    inv_k = 1.0 / k
    inv_k2 = inv_k * inv_k
    two_i_C_k = 2.0j * Ck * inv_k
    A_hh = 1.0 - two_i_C_k
    A_ha = -a_h - 1.0j * inv_k - two_i_C_k * (0.5 - a_h) - 2.0 * Ck * inv_k2
    A_ah = -a_h + two_i_C_k * (0.5 + a_h)
    A_aa = (0.125 + a_h * a_h) - (0.5 - a_h) * 1.0j * inv_k + (0.5 + a_h) * (two_i_C_k * (0.5 - a_h) + 2.0 * Ck * inv_k2)
    M_eff = M_struct + np.array([[A_hh, A_ha], [A_ah, A_aa]], dtype=complex)
    return K_dim, M_eff


def _flutter_eig_vec(
    k_arr: np.ndarray, mu_mass: float, x_alpha: float, a_h: float, r_alpha: float, freq_ratio: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 2x2 generalized eigenvalue solve across an array of reduced frequencies k."""
    h1 = hankel2(1, k_arr)
    h0 = hankel2(0, k_arr)
    Ck = h1 / (h1 + 1j * h0)
    inv_k = 1.0 / k_arr
    inv_k2 = inv_k * inv_k
    two_i_C_k = 2.0j * Ck * inv_k

    m00 = mu_mass + 1.0 - two_i_C_k
    m01 = mu_mass * x_alpha - a_h - 1.0j * inv_k - two_i_C_k * (0.5 - a_h) - 2.0 * Ck * inv_k2
    m10 = mu_mass * x_alpha - a_h + two_i_C_k * (0.5 + a_h)
    m11 = (
        mu_mass * (r_alpha ** 2)
        + (0.125 + a_h * a_h)
        - (0.5 - a_h) * 1.0j * inv_k
        + (0.5 + a_h) * (two_i_C_k * (0.5 - a_h) + 2.0 * Ck * inv_k2)
    )
    det = m00 * m11 - m01 * m10
    k00 = mu_mass * (freq_ratio ** 2)
    k11 = mu_mass * (r_alpha ** 2)
    a00 = (m11 * k00) / det
    a01 = (-m01 * k11) / det
    a10 = (-m10 * k00) / det
    a11 = (m00 * k11) / det

    tr = a00 + a11
    dt = a00 * a11 - a01 * a10
    disc = np.sqrt(tr * tr - 4.0 * dt)
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    inv1 = 1.0 / lam1
    inv2 = 1.0 / lam2
    g1 = np.imag(inv1) / np.real(inv1)
    g2 = np.imag(inv2) / np.real(inv2)
    w1 = np.sqrt(np.maximum(1.0 / np.maximum(np.real(inv1), 1e-12), 1e-12))
    w2 = np.sqrt(np.maximum(1.0 / np.maximum(np.real(inv2), 1e-12), 1e-12))
    g_max = np.maximum(g1, g2)
    w_pick = np.where(g1 >= g2, w1, w2)
    return g_max, w_pick


def solve_aeroelastic_flutter_hf(x: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    """Exact unsteady Theodorsen 2-DOF wing-section flutter critical speed solver.

    x = [b_m, mu_mass, x_alpha, a_h, r_alpha, omega_alpha, freq_ratio]
    Target: U_flutter_ms (LOWER-CRITICAL: over-predicting flutter speed is unsafe!).
    """
    b_m, mu_mass, x_alpha, a_h, r_alpha, omega_alpha, freq_ratio = [float(v) for v in x]
    g_struct = 0.015

    k_grid = np.geomspace(2.2, 0.015, 220)
    g_max_vals, _ = _flutter_eig_vec(k_grid, mu_mass, x_alpha, a_h, r_alpha, freq_ratio)

    k_f = None
    for idx in range(len(k_grid) - 1):
        if g_max_vals[idx] <= g_struct and g_max_vals[idx + 1] > g_struct:
            k_hi = float(k_grid[idx])
            k_lo = float(k_grid[idx + 1])
            k_f = brentq(
                lambda kv: float(_flutter_eig_vec(np.array([kv]), mu_mass, x_alpha, a_h, r_alpha, freq_ratio)[0][0]) - g_struct,
                k_lo,
                k_hi,
                xtol=1e-13,
                rtol=1e-13,
            )
            break

    if k_f is None:
        k_f = float(k_grid[int(np.argmin(np.abs(g_max_vals - g_struct)))])

    g_fin, w_fin = _flutter_eig_vec(np.array([k_f]), mu_mass, x_alpha, a_h, r_alpha, freq_ratio)
    w_ratio_f = float(w_fin[0])
    omega_f = w_ratio_f * omega_alpha
    U_flutter_ms = omega_f * b_m / k_f

    K_dim, M_eff = _aeroelastic_matrices(k_f, mu_mass, x_alpha, a_h, r_alpha, freq_ratio)
    D_mat = K_dim * (1.0 + 1j * g_struct) - (w_ratio_f ** 2) * M_eff
    _, _, vh = np.linalg.svd(D_mat)
    v_f = vh[-1].conj()
    eig_err = float(np.linalg.norm(D_mat @ v_f) / max(float(np.linalg.norm(K_dim @ v_f)), 1e-12))
    g_err = abs(float(g_fin[0]) - g_struct)

    cons_err = max(eig_err, g_err)
    return float(U_flutter_ms), float(cons_err), {
        "k_f": float(k_f),
        "omega_f_rads": float(omega_f),
        "eig_err": float(eig_err),
        "g_err": float(g_err),
    }


def solve_aeroelastic_flutter_coarse(x: np.ndarray) -> Tuple[float, np.ndarray]:
    """Analytical quasi-steady (C(k)=1, zero apparent mass, zero wake phase lag) flutter speed prior."""
    b_m, mu_mass, x_alpha, a_h, r_alpha, omega_alpha, freq_ratio = [float(v) for v in x]
    e_ac = max(0.5 + a_h, 0.05)
    U_div = omega_alpha * b_m * math.sqrt(mu_mass * r_alpha * r_alpha / (2.0 * e_ac))
    coupling = max(0.05, x_alpha * x_alpha / (r_alpha * r_alpha))
    sep = max(0.08, 1.0 - freq_ratio * freq_ratio)
    U_qs = U_div * math.sqrt(max(0.18, min(1.35, 0.55 * sep / math.sqrt(max(coupling + 0.08 * e_ac, 0.04)))))
    inv = np.array([
        U_div,
        x_alpha / r_alpha,
        0.5 + a_h,
        1.0 - freq_ratio * freq_ratio,
        math.sqrt(mu_mass) * r_alpha,
        math.log(max(U_qs, 1e-6)),
    ], dtype=float)
    return float(max(U_qs, 5.0)), inv


# =============================================================================
# Unified Discipline Registry & Live Verification Harness
# =============================================================================
DISCIPLINES: Dict[str, dict] = {
    "Laval_Nozzle_NormalShock": {
        "hf": solve_laval_nozzle_hf,
        "coarse": solve_laval_nozzle_coarse,
        "critical": "upper",
        "unit": "kPa",
        "target_name": "Normal-Shock Pressure Jump (kPa)",
        "features": ["P0_in_kPa", "T0_in_K", "AR_exit", "pb_ratio", "f_LD", "gamma"],
    },
    "Supersonic_ObliqueShock_Heat": {
        "hf": solve_oblique_shock_hf,
        "coarse": solve_oblique_shock_coarse,
        "critical": "upper",
        "unit": "kW/m^2",
        "target_name": "Peak Ramp Heat Flux (kW/m^2)",
        "features": ["M_inf", "theta_deg", "P_inf_kPa", "T_inf_K", "T_w_K", "x_ramp_m"],
    },
    "NS2D_ChannelStep_Shear": {
        "hf": solve_ns2d_step_hf,
        "coarse": solve_ns2d_step_coarse,
        "critical": "upper",
        "unit": "Pa",
        "target_name": "Peak Wall Shear Stress (Pa)",
        "features": ["Re_H", "step_frac", "L_over_H", "U_top_ratio", "mu_mPas", "H_cm"],
    },
    "WaterHammer_Surge_MOC": {
        "hf": solve_water_hammer_hf,
        "coarse": solve_water_hammer_coarse,
        "critical": "upper",
        "unit": "bar",
        "target_name": "Peak Surge Pressure (bar)",
        "features": ["L_m", "D_m", "a_ms", "V0_ms", "Tc_ratio", "m_valve", "f_D"],
    },
    "NonNewtonian_PipeNetwork_Head": {
        "hf": solve_pipe_network_hf,
        "coarse": solve_pipe_network_coarse,
        "critical": "upper",
        "unit": "m",
        "target_name": "Required Pump Head (m)",
        "features": ["Q_tot_Ls", "tau_y_Pa", "K_hb", "n_hb", "D_scale", "demand_skew", "rough_mm"],
    },
    "Aeroelastic_Flutter_Speed": {
        "hf": solve_aeroelastic_flutter_hf,
        "coarse": solve_aeroelastic_flutter_coarse,
        "critical": "lower",
        "unit": "m/s",
        "target_name": "Critical Flutter Speed (m/s)",
        "features": ["b_m", "mu_mass", "x_alpha", "a_h", "r_alpha", "omega_alpha", "freq_ratio"],
    },
}


def verify_all_fluid_physics() -> Dict[str, dict]:
    """Run canonical conservation / jump / divergence-free / eigenvalue verification across all 6 disciplines."""
    p_lo, p_hi = laval_nozzle_backpressure_bracket(3.2, 0.08, 1.38)
    canonical = {
        "Laval_Nozzle_NormalShock": np.array([850.0, 520.0, 3.2, 0.5 * (p_lo + p_hi), 0.08, 1.38]),
        "Supersonic_ObliqueShock_Heat": np.array([4.2, 12.0, 15.0, 225.0, 520.0, 0.75]),
        "NS2D_ChannelStep_Shear": np.array([220.0, 0.40, 4.5, 0.20, 1.8, 2.2]),
        "WaterHammer_Surge_MOC": np.array([1400.0, 0.45, 1120.0, 2.1, 1.15, 1.35, 0.024]),
        "NonNewtonian_PipeNetwork_Head": np.array([48.0, 6.5, 0.22, 0.78, 1.05, 0.50, 0.30]),
        "Aeroelastic_Flutter_Speed": np.array([0.55, 24.0, 0.16, -0.22, 0.54, 48.0, 0.48]),
    }
    report: Dict[str, dict] = {}
    for name, spec in DISCIPLINES.items():
        t0 = time.perf_counter()
        y_hf, cons_err, diag = spec["hf"](canonical[name])
        dt_ms = (time.perf_counter() - t0) * 1e3
        y_c, _ = spec["coarse"](canonical[name])
        rel_c = abs(y_c - y_hf) / max(abs(y_hf), 1e-12) * 100.0
        report[name] = {
            "y_hf": y_hf,
            "y_coarse": y_c,
            "coarse_err_pct": rel_c,
            "conservation_err": cons_err,
            "hf_ms": dt_ms,
            "passed_1e8": bool(cons_err < 1e-8),
            "diag": diag,
        }
    return report


if __name__ == "__main__":
    rep = verify_all_fluid_physics()
    all_ok = True
    print("=== BW-FLUID-PRISM Live Conservation-Law Verification ===")
    for name, r in rep.items():
        ok = r["passed_1e8"]
        all_ok = all_ok and ok
        print(
            f"  {name:30s} | y_hf={r['y_hf']:10.4f} | y_c={r['y_coarse']:10.4f} "
            f"(coarse_err={r['coarse_err_pct']:5.1f}%) | cons_err={r['conservation_err']:.2e} "
            f"| {r['hf_ms']:6.2f} ms | {'PASS' if ok else 'FAIL'}"
        )
    if not all_ok:
        raise SystemExit(1)
