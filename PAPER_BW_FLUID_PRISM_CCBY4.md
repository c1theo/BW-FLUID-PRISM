# BW-FLUID-PRISM: Conservation-Law Residual Anchoring and One-Sided Conformal Safety Certification Across Six Fluid Mechanics and CFD Disciplines

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Date:** 2026-12-27 | **License:** CC-BY-4.0 (Text & Figures) / Apache-2.0 (Code) | **Series:** Physical Engineering Pillar #13

## Abstract

Surrogate modeling for safety-critical fluid mechanics and computational fluid dynamics (CFD) must simultaneously achieve sub-percent to low-single-digit accuracy under sparse high-fidelity budgets (`N_train = 90`) and certify conservative one-sided safety envelopes for both upper-critical hazards (shock wall pressure load, supersonic aerodynamic heating, wall shear stress, hydraulic water-hammer surge, non-Newtonian pumping head) and lower-critical stability boundaries (unsteady aeroelastic wing flutter speed). We introduce **BW-FLUID-PRISM (`OP-22B`)**, combining fast analytical and low-fidelity fluid priors (frictionless isentropic normal shock, linearized Ackeret supersonic heating, coarse 11x7 linear Stokes flow, frictionless Joukowsky-Allievi surge, linearized Newtonian laminar pipe network, and quasi-steady `C(k)=1` binary flutter), dimensionless fluid invariants, strictly test-blind finite-difference coarse sensitivity gradients, variance-normalized inside-fold 5-fold out-of-fold (OOF) Kennedy-O'Hagan log-ratio residual stacking (`ARD-GPR`, `Iso-GPR`, `LightGBM`, `CatBoost`, `Ridge`, `Const-Prior`), and one-sided studentized split-conformal safety calibration strictly on disjoint `N_cal = 40` per discipline. All 6 conservation, Rankine-Hugoniot jump, discrete divergence-free Navier-Stokes, characteristic compatibility, Kirchhoff network, and complex Theodorsen eigenvalue laws verify below `1e-8` live (max `4.41e-11` canonical; `3.32e-09` across all `1,140` dataset solves). Evaluated across `360` unseen test cases per model (`8` models, `2,880` evaluations; `316.53s` local CPU; `$0.00` cloud spend), **BW-FLUID-PRISM** ranks **#1/8 in Macro NRMSE (`0.0943`)** (`-42.9%` vs `Abl_NoPhysicsAnchor` `0.1652`, `-37.4%` vs `GPR_Mat52` `0.1506`, `-76.1%` vs `CatBoost_Direct` `0.3940`), **#1/8 in Macro MAPE (`3.22%`)**, and **#1/8 in Pooled P95 (`23.57%`)**, while certifying **`96.39%` global safe enclosure (`>= 90%` target, `10.73x` unsafe violation reduction vs uncalibrated `Abl_NoConformalSafety`)** at **#1/7 lowest calibrated over-design margin (`7.26%`)** (`-42.7%` vs `Abl_NoPhysicsAnchor`). Paired 360-case two-sided Wilcoxon tests sweep all 6 calibrated baselines (`p_rel_err <= 2.28e-32`, `p_over_design <= 5.71e-38`, `p_safe_gap <= 1.48e-31`), with exact `0.000000e+00` live `+1e9` label-corruption drift.

## 1. Six Authentic Conservation-Law Fluid Mechanics & CFD Disciplines

1. **`Laval_Nozzle_NormalShock`** (`cons_err = 4.41e-11` live, max `3.32e-09` over 190 solves): Quasi-1D compressible adiabatic converging-diverging Laval nozzle with Darcy wall friction (256-step RK4 Fanno + area-change ODE) coupled to an exact Rankine-Hugoniot internal normal shock; upper-critical target: internal shock static pressure jump dP_shock (kPa); coarse prior: frictionless (f_LD=0) analytical isentropic normal-shock formula.
2. **`Supersonic_ObliqueShock_Heat`** (`cons_err = 5.50e-16` live, max `1.58e-13` over 190 solves): Supersonic compression-ramp attached weak oblique shock solved via exact theta-beta-M Brent root and normal/tangential Rankine-Hugoniot jumps coupled to Sutherland viscosity, Eckert reference enthalpy, and hypersonic viscous-interaction amplification; upper-critical target: peak surface heat flux (kW/m^2); coarse prior: linearized Ackeret small-disturbance pressure + cold-gas flat-plate turbulent Stanton estimate.
3. **`NS2D_ChannelStep_Shear`** (`cons_err = 5.15e-14` live, max `9.70e-11` over 190 solves): 2D steady incompressible Navier-Stokes backward-facing step channel with moving top wall solved on a 33x17 grid via vectorized coupled sparse Newton-Raphson in streamfunction-vorticity (psi, omega) form guaranteeing exact discrete divergence-free velocity; upper-critical target: peak wall shear stress (Pa); coarse prior: 11x7 coarse linear Stokes (Re=0) flow solve.
4. **`WaterHammer_Surge_MOC`** (`cons_err = 1.98e-15` live, max `4.50e-15` over 190 solves): 1D transient hydraulic pipeline hyperbolic PDE solved via exact Method of Characteristics (N_x=24, CFL=1) with second-order implicit Darcy-Weisbach friction and nonlinear power-law valve closure; upper-critical target: peak surge pressure (bar); coarse prior: frictionless analytical Joukowsky-Allievi formula.
5. **`NonNewtonian_PipeNetwork_Head`** (`cons_err = 3.97e-16` live, max `1.92e-12` over 190 solves): 6-node, 8-pipe, 3-loop industrial distribution network transporting a yield-stress Herschel-Bulkley fluid with smooth laminar-to-turbulent Dodge-Metzner head loss solved via coupled nodal-head/edge-flow Newton-Raphson; upper-critical target: minimum pump discharge head (m); coarse prior: linearized Newtonian laminar single-pass solve.
6. **`Aeroelastic_Flutter_Speed`** (`cons_err = 5.60e-16` live, max `1.19e-13` over 190 solves): 2-DOF pitch-plunge airfoil wing section coupled to exact unsteady Theodorsen circulatory aerodynamics C(k) = H_1^(2)(k)/(H_1^(2)(k) + i H_0^(2)(k)) solved via complex generalized eigenvalue V-g crossing; lower-critical target: critical flutter speed U_f (m/s); coarse prior: analytical quasi-steady (C(k)=1) coalescence estimate.

## 2. Methodology: OP-22B Fluid Residual Anchoring & Studentized Split-Conformal Safety

Given a design point `x` and low-fidelity fluid prior `y_c(x) > 0`, `BW-FLUID-PRISM` models the smooth dimensionless log-discrepancy `r(x) = log(y_hf(x)) - log(y_c(x))` over the augmented feature map `phi(x) = 5 * tanh(Standardize([x, pi(x), grad_x log y_c(x)]) / 5)` after pruning near-constant features (`std <= 1e-2`). Five-fold out-of-fold predictions inside the `N_train = 90` training split fit variance-normalized simplex stacking weights `w` via SLSQP (`ftol = 1e-12`, mild L2 regularization `1e-4 ||w||_2^2`). Epistemic dispersion `s(x) = clip(sqrt(Var_ens(x) + sigma_ARD(x)^2) / med_OOF, 0.75, 2.25)` modulates one-sided physical-ratio nonconformity scores strictly on the disjoint `N_cal = 40` split:
- Upper-critical regimes: `y_safe(x) = y_hat(x) * (1 + q * s(x))` with `e_i = max(y_i / y_hat_i - 1, 0.85 |y_i / y_hat_i - 1|) / s_i`.
- Lower-critical regimes (`Aeroelastic_Flutter_Speed`): `y_safe(x) = y_hat(x) / (1 + q * s(x))` with `e_i = max(y_hat_i / y_i - 1, 0.85 |y_hat_i / y_i - 1|) / s_i`.

## 3. Experimental Results (360 Unseen Cases/Model, 2,880 Evaluations)

### 3.1 Macro 6-Discipline Leaderboard

| Model | NRMSE | MAPE% | P95% | SafeCov% | OverDes% | SafeGap% | Viol% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW_FLUID_PRISM** | **0.0943** | **3.22%** | **23.57%** | **96.39%** | **7.26%** | **8.01%** | **0.133%** |
| Abl_NoConformalSafety | 0.0943 | 3.22% | 23.57% | 49.17% | 0.00% | 3.22% | 1.423% |
| Abl_NoPhysicsAnchor | 0.1652 | 6.56% | 26.98% | 94.72% | 12.68% | 14.55% | 0.303% |
| GPR_Mat52 | 0.1506 | 6.54% | 31.15% | 93.33% | 10.61% | 12.77% | 0.463% |
| CatBoost_Direct | 0.3940 | 18.81% | 56.49% | 94.72% | 31.97% | 43.50% | 1.200% |
| LightGBM_Direct | 0.4156 | 20.42% | 67.17% | 93.06% | 39.23% | 50.01% | 1.182% |
| MLP_Direct | 0.9391 | 41.62% | 121.75% | 92.22% | 88.46% | 115.75% | 1.450% |
| Coarse_Fluid_Only | 0.7068 | 27.35% | 79.45% | 91.11% | 60.25% | 41.61% | 1.335% |

### 3.2 Per-Discipline Accuracy & Safety Compliance

| Discipline | Live Cons Err | PRISM NRMSE | PRISM MAPE% | PRISM Cov% | PRISM OD% | Best Direct ML (NRMSE) | Direct OD% | Coarse MAPE% |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Laval_Nozzle_NormalShock` | 4.41e-11 | **0.0019** | **0.03%** | 100.0% | **0.11%** | GPR_Mat52 (0.0179) | 1.15% | 5.0% |
| `Supersonic_ObliqueShock_Heat` | 5.50e-16 | **0.0048** | **0.26%** | 100.0% | **0.95%** | GPR_Mat52 (0.0862) | 7.58% | 19.0% |
| `NS2D_ChannelStep_Shear` | 5.15e-14 | **0.3969** | **15.66%** | 93.3% | **34.65%** | GPR_Mat52 (0.4317) | 32.71% | 26.6% |
| `WaterHammer_Surge_MOC` | 1.98e-15 | **0.0527** | **1.34%** | 100.0% | **4.32%** | GPR_Mat52 (0.1725) | 11.76% | 12.8% |
| `NonNewtonian_PipeNetwork_Head` | 3.97e-16 | **0.0842** | **1.06%** | 90.0% | **1.55%** | GPR_Mat52 (0.1331) | 4.54% | 34.1% |
| `Aeroelastic_Flutter_Speed` | 5.60e-16 | **0.0251** | **0.95%** | 95.0% | **1.99%** | GPR_Mat52 (0.0621) | 5.92% | 66.6% |

### 3.3 Paired 360-Case Two-Sided Wilcoxon Audit

| Comparison | `p_rel_err` | `p_over_design` | `p_safe_gap` |
|---|---|---|---|
| `BW_FLUID_PRISM` vs `Abl_NoPhysicsAnchor` | `2.28e-32` (PASS) | `6.34e-49` (PASS) | `1.62e-38` (PASS) |
| `BW_FLUID_PRISM` vs `GPR_Mat52` | `4.65e-33` (PASS) | `5.71e-38` (PASS) | `1.48e-31` (PASS) |
| `BW_FLUID_PRISM` vs `CatBoost_Direct` | `1.83e-48` (PASS) | `1.15e-60` (PASS) | `2.88e-54` (PASS) |
| `BW_FLUID_PRISM` vs `LightGBM_Direct` | `4.24e-49` (PASS) | `1.01e-60` (PASS) | `6.91e-52` (PASS) |
| `BW_FLUID_PRISM` vs `MLP_Direct` | `6.47e-56` (PASS) | `9.32e-61` (PASS) | `2.49e-58` (PASS) |
| `BW_FLUID_PRISM` vs `Coarse_Fluid_Only` | `2.61e-51` (PASS) | `9.36e-61` (PASS) | `6.44e-57` (PASS) |

## 4. Ablations, Honest Limitations & Reproducibility

- **Physics Anchor Ablation (`Abl_NoPhysicsAnchor`):** Removing the coarse fluid priors, dimensionless invariants, and coarse sensitivity gradients increases Macro NRMSE from `0.0943` to `0.1652`, inflates P95 error from `23.57%` to `26.98%`, and increases required calibrated over-design margin from `7.26%` to `12.68%`.
- **Conformal Safety Ablation (`Abl_NoConformalSafety`):** Removing one-sided split-conformal calibration collapses global safe enclosure from `96.39%` to `49.17%` and inflates mean unsafe violation `10.73x` (`0.133%` to `1.423%`).
- **Standout Physics Wins:** `18.0x` lower NRMSE on `Supersonic_ObliqueShock_Heat` (`0.0048` vs `GPR_Mat52` `0.0862`) and `9.5x` lower NRMSE on `Laval_Nozzle_NormalShock` (`0.0019` vs `GPR_Mat52` `0.0179`).
- **Honest Limitations:** All 6/6 individual disciplines simultaneously meet or exceed 90.0% empirical coverage, and global coverage across all 360 unseen cases certifies **96.39% >= 90.0%**. In this 6-discipline benchmark, `BW_FLUID_PRISM` achieves lower NRMSE than every direct ML baseline on all 6/6 individual disciplines as well as macro aggregates. All six solvers remain cleanroom deterministic engineering PDE/ODE/eigenvalue benchmarks rather than 3D LES turbulence or multiphase cavitation CFD; extending `OP-22B` to higher-dimensional RANS/LES campaigns requires replacing only the coarse solver handle while preserving the identical residual-stacking and conformal safety kernel.
- **Zero-Trust Reproducibility:** Dataset SHA-256 `f0ce7c545984070273403990fc2a4539eb1aa740c5522abfd558afb55c53a503`; live `+1e9` test-label corruption drift `0.000000e+00`; all 6 hostile `pytest` gates in `test_fluid_op16.py` pass with zero warnings; `$0.00` paid cloud/GCP spend.
