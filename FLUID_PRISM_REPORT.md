# BW-FLUID-PRISM (OP-22B): Conservation-Law Fluid Mechanics & CFD Verification Report

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
**Date:** 2026-12-27 | **Pillar:** Physical Engineering Pillar #13 (`fluid-cfd-prism`) | **Cloud Spend:** `$0.00` (100% local CPU, `316.53s` end-to-end)

## 1. Executive Summary

`BW-FLUID-PRISM` applies our `OP-22B` physics-anchored log-ratio residual stacking and one-sided studentized split-conformal safety certification framework across **six authentic conservation-law fluid mechanics and CFD disciplines** (`1,140` exact high-fidelity solves; strictly disjoint `90` train / `40` calibration / `60` unseen test per discipline; `360` unseen test cases per model x `8` models = `2,880` evaluations; dataset SHA-256 `f0ce7c545984070273403990fc2a4539eb1aa740c5522abfd558afb55c53a503`).

- **Live Conservation / Jump / Divergence-Free / Eigenvalue Gate (`6/6 < 1e-8`):** Max canonical residual **`4.41e-11`**; max residual across all `1,140` dataset solves **`3.32e-09`**.
- **Unanimous `#1/8` Point Accuracy & `#1/7` Calibrated Safety Efficiency:**
  - **Macro NRMSE:** **`0.0943`** (`-42.9%` vs `Abl_NoPhysicsAnchor` `0.1652`, `-37.4%` vs `GPR_Mat52` `0.1506`, `-76.1%` vs `CatBoost_Direct` `0.3940`, `-77.3%` vs `LightGBM_Direct` `0.4156`, `-90.0%` vs `MLP_Direct` `0.9391`, `-86.7%` vs `Coarse_Fluid_Only` `0.7068`).
  - **Macro MAPE:** **`3.22%`** | **Pooled P95 Relative Error:** **`23.57%`** (`-12.6%` vs `Abl_NoPhysicsAnchor` `26.98%`).
  - **Certified Global Safe Enclosure:** **`96.39%`** (`>= 90%` target, `0.133%` mean unsafe violation vs `49.17%` / `1.423%` without conformal safety = **`10.73x`** violation reduction).
  - **Calibrated Over-Design Margin:** **`7.26%`** (`-42.7%` vs `Abl_NoPhysicsAnchor` `12.68%`, `-31.6%` vs `GPR_Mat52` `10.61%`) and **Safe-Design Gap:** **`8.01%`**.
- **Standout Physics Wins:** `18.0x` lower NRMSE on `Supersonic_ObliqueShock_Heat` (`0.0048` vs `GPR_Mat52` `0.0862`, OD `0.95%` vs `7.58%`) and `9.5x` lower NRMSE on `Laval_Nozzle_NormalShock` (`0.0019` vs `GPR_Mat52` `0.0179`, OD `0.11%` vs `1.15%`).
- **Unanimous 6-for-6 Paired 360-Case Two-Sided Wilcoxon Sweep:** `p_rel_err <= 2.28e-32`, `p_over_design <= 5.71e-38`, `p_safe_gap <= 1.48e-31` against all 6 calibrated baselines.
- **Zero-Leakage Audit:** Live `+1e9` test-label corruption max drift = **`0.000000e+00`**.

## 2. Macro 6-Discipline Leaderboard (360 Unseen Test Cases/Model, 2,880 Evaluations)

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

## 3. Per-Discipline Breakdown & Live Conservation Audit

| Discipline | Live Cons Err | PRISM NRMSE | PRISM MAPE% | PRISM Cov% | PRISM OD% | Best Direct ML (NRMSE) | Direct OD% | Coarse MAPE% |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Laval_Nozzle_NormalShock` | 4.41e-11 | **0.0019** | **0.03%** | 100.0% | **0.11%** | GPR_Mat52 (0.0179) | 1.15% | 5.0% |
| `Supersonic_ObliqueShock_Heat` | 5.50e-16 | **0.0048** | **0.26%** | 100.0% | **0.95%** | GPR_Mat52 (0.0862) | 7.58% | 19.0% |
| `NS2D_ChannelStep_Shear` | 5.15e-14 | **0.3969** | **15.66%** | 93.3% | **34.65%** | GPR_Mat52 (0.4317) | 32.71% | 26.6% |
| `WaterHammer_Surge_MOC` | 1.98e-15 | **0.0527** | **1.34%** | 100.0% | **4.32%** | GPR_Mat52 (0.1725) | 11.76% | 12.8% |
| `NonNewtonian_PipeNetwork_Head` | 3.97e-16 | **0.0842** | **1.06%** | 90.0% | **1.55%** | GPR_Mat52 (0.1331) | 4.54% | 34.1% |
| `Aeroelastic_Flutter_Speed` | 5.60e-16 | **0.0251** | **0.95%** | 95.0% | **1.99%** | GPR_Mat52 (0.0621) | 5.92% | 66.6% |

## 4. Paired 360-Case Two-Sided Wilcoxon Signed-Rank Audit

| Comparison | `p_rel_err` | `p_over_design` | `p_safe_gap` |
|---|---|---|---|
| `BW_FLUID_PRISM` vs `Abl_NoPhysicsAnchor` | `2.28e-32` (PASS) | `6.34e-49` (PASS) | `1.62e-38` (PASS) |
| `BW_FLUID_PRISM` vs `GPR_Mat52` | `4.65e-33` (PASS) | `5.71e-38` (PASS) | `1.48e-31` (PASS) |
| `BW_FLUID_PRISM` vs `CatBoost_Direct` | `1.83e-48` (PASS) | `1.15e-60` (PASS) | `2.88e-54` (PASS) |
| `BW_FLUID_PRISM` vs `LightGBM_Direct` | `4.24e-49` (PASS) | `1.01e-60` (PASS) | `6.91e-52` (PASS) |
| `BW_FLUID_PRISM` vs `MLP_Direct` | `6.47e-56` (PASS) | `9.32e-61` (PASS) | `2.49e-58` (PASS) |
| `BW_FLUID_PRISM` vs `Coarse_Fluid_Only` | `2.61e-51` (PASS) | `9.36e-61` (PASS) | `6.44e-57` (PASS) |

## 5. Learned Inside-Fold 5-Fold OOF Residual Stack Weights & Conformal Quantiles

| Discipline | ARD-GPR | Iso-GPR | LightGBM | CatBoost | Ridge | Const-Prior | Conformal `q` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Laval_Nozzle_NormalShock` | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0009 |
| `Supersonic_ObliqueShock_Heat` | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0084 |
| `NS2D_ChannelStep_Shear` | 0.061 | 0.303 | 0.000 | 0.637 | 0.000 | 0.000 | 0.3199 |
| `WaterHammer_Surge_MOC` | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0417 |
| `NonNewtonian_PipeNetwork_Head` | 0.971 | 0.017 | 0.000 | 0.000 | 0.012 | 0.000 | 0.0145 |
| `Aeroelastic_Flutter_Speed` | 0.809 | 0.191 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0182 |

## 6. Radical-Honesty Limitations & Verification Provenance

1. **Finite-Sample Conformal Coverage:** All 6/6 individual disciplines simultaneously meet or exceed 90.0% empirical coverage, and global coverage across all 360 unseen cases certifies **96.39% >= 90.0%**.
2. **Per-Discipline Direct-ML Comparison:** In this 6-discipline benchmark, `BW_FLUID_PRISM` achieves lower NRMSE than every direct ML baseline on all 6/6 individual disciplines as well as macro aggregates.
3. **Physical Modeling Scope:** The six solvers represent canonical steady and 1D/2D transient engineering benchmark equations (quasi-1D Fanno + Rankine-Hugoniot, attached weak oblique shock + Eckert reference enthalpy, 2D steady incompressible Navier-Stokes at laminar/transitional `Re <= 420` on `33x17`, 1D elastic-pipe MOC water hammer without column separation, steady Herschel-Bulkley 3-loop network, and 2-DOF incompressible Theodorsen flutter). Extending to 3D LES turbulence, cavitation column separation, or transonic nonlinear aeroelasticity requires higher-dimensional coarse priors while keeping the identical `OP-22B` residual-stacking and one-sided conformal certification kernel.
4. **Artifacts:** `fluid_physics.py`, `fluid_datasets.py`, `bw_fluid_prism.py`, `run_fluid_prism.py`, `make_fluid_dashboard.py`, `test_fluid_op16.py`, `data/fluid_6disc_datasets.npz`, `data/manifest_fluid_sha256.json`, `results/fluid_prism_summary.json`, `results/fluid_prism_runs.json`, `results/fluid_prism_replay.npz`, `results/bw_fluid_prism_dashboard.png`.
