# BW-FLUID-PRISM (OP-22B)

**Conservation-Law Residual Anchoring and One-Sided Conformal Safety Certification Across Six Fluid Mechanics and CFD Disciplines**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Preprint: [BW_FLUID_PRISM_PREPRINT.pdf](BW_FLUID_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-FLUID-PRISM Dashboard](results/bw_fluid_prism_dashboard.png)

## Headline Verified Results (360 Unseen Test Cases/Model, 2,880 Evaluations, $0.00 Cloud Spend)

- **Live Conservation / Jump / Divergence-Free / Eigenvalue Verification (`6/6 <= 4.4e-11`, all `1,140` dataset solves `<= 3.317e-09`):** `Laval_Nozzle_NormalShock` `4.4e-11`; `Supersonic_ObliqueShock_Heat` `5.5e-16`; `NS2D_ChannelStep_Shear` 2D incompressible Navier-Stokes `5.2e-14`; `WaterHammer_Surge_MOC` `2.0e-15`; `NonNewtonian_PipeNetwork_Head` `4.0e-16`; `Aeroelastic_Flutter_Speed` unsteady Theodorsen `5.6e-16`.
- **Unanimous `#1/8` Accuracy (`6/6` Individual Discipline Sweep!) & `#1/7` Calibrated Safety Efficiency:** Macro NRMSE **`0.0943`** (`-42.9%` vs `Abl_NoPhysicsAnchor 0.1652`, `-37.4%` vs `GPR_Mat52 0.1506`, `-76.1%` vs `CatBoost_Direct 0.3940`), Macro MAPE **`3.22%`** (`2.03x` lower than `GPR_Mat52`), Pooled P95 **`23.57%`**, Certified **`96.39%` Global Safe Enclosure** (`>= 90.0%` on ALL `6/6` disciplines; `0.133%` mean unsafe violation = `10.7x` reduction vs uncalibrated `Abl_NoConformalSafety`), and **`7.26%` Over-Design Margin** (`-42.7%` vs `Abl_NoPhysicsAnchor`, `-31.6%` vs `GPR_Mat52`).
- **Standout Physics Wins & Audit:** `18.0x` lower NRMSE on `Supersonic_ObliqueShock_Heat`, `9.4x` on `Laval_Nozzle_NormalShock`, `3.3x` on `WaterHammer_Surge_MOC`, and `2.5x` on lower-critical `Aeroelastic_Flutter_Speed`; unanimous paired 360-case Wilcoxon sweep (`p_err <= 2.28e-32`, `p_OD <= 5.71e-38`, `p_gap <= 1.48e-31`); live `+1e9` corruption drift `0.000000e+00`; `0.000e+00` disk replay drift; `6/6` hostile pytest gates passed (`0` warnings).

## Quick Verification

```bash
pip install -r requirements.txt
python fluid_physics.py                  # Verify all 6/6 conservation laws <= 4.4e-11
python -m pytest -v test_fluid_op16.py   # Run all 6 hostile OP-16 verification gates
```
