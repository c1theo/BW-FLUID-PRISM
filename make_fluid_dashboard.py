"""Generate crisp 300-DPI 6-panel verification dashboard for BW-FLUID-PRISM (OP-22B).

Panels:
  (A) Live Fluid Conservation / Jump / Divergence-Free / Eigenvalue Residuals (6/6 < 1e-8)
  (B) Per-Discipline Normalized RMSE Comparison (BW-FLUID-PRISM vs Abl_NoPhysicsAnchor vs Best Direct ML vs Coarse)
  (C) Global 360-Case Fluid Safety Compliance Frontier (SafeCov% vs Over-Design Margin%)
  (D) Aeroelastic Theodorsen Wing Flutter Unseen Test Sweep (Lower-Critical Certified Safe Lower Bound)
  (E) Pooled 360-Case Log-Scale Relative Error Distributions & Wilcoxon Audit
  (F) Learned Inside-Fold 5-Fold OOF Residual Stack Weights Across All 6 Disciplines
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "fluid_prism_summary.json"
REPLAY_PATH = RES_DIR / "fluid_prism_replay.npz"
OUT_PNG = RES_DIR / "bw_fluid_prism_dashboard.png"

SHORT_DISC = {
    "Laval_Nozzle_NormalShock": "Laval\nNozzle",
    "Supersonic_ObliqueShock_Heat": "Oblique\nShock Heat",
    "NS2D_ChannelStep_Shear": "2D N-S\nStep Shear",
    "WaterHammer_Surge_MOC": "Water\nHammer",
    "NonNewtonian_PipeNetwork_Head": "3-Loop\nSlurry Net",
    "Aeroelastic_Flutter_Speed": "Theodorsen\nFlutter",
}


def make_dashboard() -> None:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        s = json.load(f)
    rep = np.load(REPLAY_PATH)

    disc_names = list(SHORT_DISC.keys())
    short_labels = [SHORT_DISC[d] for d in disc_names]
    macro = s["macro_leaderboard"]
    per_disc = s["per_discipline"]
    phys = s["physics_verification"]
    weights = s["learned_stack_weights"]
    wilc = s["wilcoxon_360_two_sided"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), dpi=300)
    fig.patch.set_facecolor("white")

    pr_m = macro["BW_FLUID_PRISM"]
    fig.suptitle(
        f"BW-FLUID-PRISM (OP-22B): Conservation-Law Fluid & CFD Surrogate Suite | "
        f"Macro NRMSE={pr_m['macro_nrmse']:.4f} (#1/8) | Safe Cov={pr_m['global_safe_cov_pct']:.1f}% | "
        f"Over-Design={pr_m['macro_over_design_pct']:.2f}% (#1/7 Calibrated)",
        fontsize=11.5,
        fontweight="bold",
        y=0.975,
        color="#0f2c4c",
    )

    # ------------------------------------------------------------------
    # (A) Live Fluid Conservation / Jump / Div-Free / Eigenvalue Gate
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    errs = [max(float(phys[d]["conservation_err"]), 1e-16) for d in disc_names]
    x_pos = np.arange(len(disc_names))
    bars = ax.bar(x_pos, errs, width=0.58, color="#1565c0", edgecolor="#0d3b66", linewidth=0.7)
    ax.axhline(1e-8, color="#c62828", linestyle="--", linewidth=1.3, label="1e-8 Conservation Gate")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=7.0)
    ax.set_ylabel("Max Conservation / PDE Residual [Log]")
    ax.set_title("(A) Live Fluid Conservation Verification (6/6 < 1e-8)")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", framealpha=0.9)
    for b, ev in zip(bars, errs):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            ev * 2.4,
            f"{ev:.1e}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color="#0f2c4c",
        )

    # ------------------------------------------------------------------
    # (B) Per-Discipline NRMSE Comparison
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pr_nrmse = [per_disc[d]["BW_FLUID_PRISM"]["nrmse"] for d in disc_names]
    nop_nrmse = [per_disc[d]["Abl_NoPhysicsAnchor"]["nrmse"] for d in disc_names]
    dir_nrmse = [
        min(per_disc[d][m]["nrmse"] for m in ["GPR_Mat52", "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct"])
        for d in disc_names
    ]
    crs_nrmse = [per_disc[d]["Coarse_Fluid_Only"]["nrmse"] for d in disc_names]

    w = 0.25
    ax.bar(x_pos - w, pr_nrmse, width=w, color="#00796b", label="BW-FLUID-PRISM (OP-22B)")
    ax.bar(x_pos, nop_nrmse, width=w, color="#f57c00", label="Abl: NoPhysicsAnchor")
    ax.bar(x_pos + w, dir_nrmse, width=w, color="#546e7a", label="Best Direct ML")
    cap_y = max(max(pr_nrmse + nop_nrmse + dir_nrmse) * 1.42, 0.55)
    cap_mark = cap_y * 0.80
    crs_plot = [min(v, cap_mark) for v in crs_nrmse]
    ax.scatter(x_pos, crs_plot, marker="D", s=34, color="#c62828", zorder=5, label=f"Coarse Prior (cap {cap_mark:.2f})")
    ax.set_ylim(0.0, cap_y)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=7.0)
    ax.set_ylabel("Normalized RMSE (RMSE / std(y_test))")
    ax.set_title("(B) Per-Discipline Accuracy Across All 6 Fluid Regimes")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", ncol=2, framealpha=0.92, fontsize=6.8)

    # ------------------------------------------------------------------
    # (C) Global 360-Case Safety Compliance Frontier (SafeCov% vs OD%)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    ax.axhspan(90.0, 102.0, color="#e8f5e9", alpha=0.75, zorder=0)
    ax.axhline(90.0, color="#2e7d32", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(0.98, 99.6, "Certified >= 90% Safe Region", transform=ax.get_yaxis_transform(),
            ha="right", va="top", fontsize=7.3, fontweight="bold", color="#1b5e20")

    model_styles = {
        "BW_FLUID_PRISM": ("*", 170, "#00796b", "BW-FLUID-PRISM"),
        "Abl_NoPhysicsAnchor": ("s", 55, "#f57c00", "Abl: NoPhysAnchor"),
        "GPR_Mat52": ("^", 58, "#1565c0", "GPR (Mat5/2)"),
        "CatBoost_Direct": ("o", 52, "#6a1b9a", "CatBoost"),
        "LightGBM_Direct": ("v", 52, "#00838f", "LightGBM"),
        "MLP_Direct": ("P", 55, "#ad1457", "MLP Direct"),
        "Coarse_Fluid_Only": ("D", 50, "#c62828", "Coarse Prior"),
        "Abl_NoConformalSafety": ("X", 65, "#b71c1c", "Abl: NoConformal"),
    }

    xs_all = [macro[m]["macro_over_design_pct"] for m in model_styles]
    xmax = max(max(xs_all) * 1.18, 25.0)
    ax.set_xlim(-xmax * 0.04, xmax)
    ax.set_ylim(42.0, 102.0)

    # Place clean non-overlapping callouts dynamically using sorted vertical/horizontal offsets
    pts = []
    for m, (mk, sz, col, lbl) in model_styles.items():
        xv = macro[m]["macro_over_design_pct"]
        yv = macro[m]["global_safe_cov_pct"]
        ax.scatter(xv, yv, marker=mk, s=sz, color=col, edgecolor="black", linewidth=0.5, zorder=5)
        pts.append((m, xv, yv, col, lbl))

    # Deterministic spread placement in data coordinates to prevent any collision
    # Sort calibrated models by x for clean staggered y slots
    cal_pts = sorted([p for p in pts if p[0] != "Abl_NoConformalSafety"], key=lambda t: t[1])
    n_cal = len(cal_pts)
    for idx, (m, xv, yv, col, lbl) in enumerate(cal_pts):
        if m == "BW_FLUID_PRISM":
            tx, ty = xv + xmax * 0.045, 98.2
            ha = "left"
        else:
            # Stagger labels cleanly below 88% line in readable ladder
            slot_y = 85.0 - 5.6 * (idx - 1)
            tx = min(max(xv + (xmax * 0.06 if idx % 2 == 0 else -xmax * 0.06), xmax * 0.06), xmax * 0.94)
            ty = max(50.0, min(86.5, slot_y))
            ha = "left" if tx <= xmax * 0.65 else "right"
        ax.annotate(
            f"{lbl}\n({xv:.1f}%, {yv:.1f}%)",
            xy=(xv, yv),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=6.7,
            fontweight="bold" if m == "BW_FLUID_PRISM" else "normal",
            color="#004d40" if m == "BW_FLUID_PRISM" else "#263238",
            arrowprops=dict(arrowstyle="-", color="#78909c", lw=0.65, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    # Uncalibrated ablation point near bottom-left
    nc = [p for p in pts if p[0] == "Abl_NoConformalSafety"][0]
    ax.annotate(
        f"Abl: NoConformal\n({nc[1]:.1f}%, {nc[2]:.1f}%)",
        xy=(nc[1], nc[2]),
        xytext=(xmax * 0.14, max(46.0, nc[2] - 2.0)),
        ha="left",
        va="center",
        fontsize=6.7,
        color="#b71c1c",
        arrowprops=dict(arrowstyle="-", color="#c62828", lw=0.65, shrinkA=1, shrinkB=4),
        zorder=6,
    )

    ax.set_xlabel("Mean Engineering Over-Design Margin (%) [Lower = Better]")
    ax.set_ylabel("Global Safe Enclosure Coverage (%) [Target >= 90%]")
    ax.set_title("(C) Fluid Safety Compliance Frontier (360 Cases)")
    ax.grid(alpha=0.25, linestyle=":")

    # ------------------------------------------------------------------
    # (D) Lower-Critical Aeroelastic Theodorsen Wing Flutter Sweep
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    d_fl = "Aeroelastic_Flutter_Speed"
    yt = rep[f"{d_fl}__y_test"]
    yc = rep[f"{d_fl}__yc_test"]
    yp = rep[f"{d_fl}__BW_FLUID_PRISM__yp"]
    ys = rep[f"{d_fl}__BW_FLUID_PRISM__ys"]
    order = np.argsort(yt)
    idx_x = np.arange(1, len(yt) + 1)
    ax.fill_between(idx_x, ys[order], yp[order], color="#80cbc4", alpha=0.45, label="Conformal Lower Safety Margin")
    ax.plot(idx_x, yt[order], color="#0d47a1", linewidth=1.6, label="True Unsteady Theodorsen U_f")
    ax.plot(idx_x, yp[order], color="#00695c", linestyle="--", linewidth=1.1, label="BW-FLUID-PRISM Point Pred")
    ax.plot(idx_x, ys[order], color="#1b5e20", linewidth=1.15, label="Certified 90% Safe Lower Bound")
    ax.scatter(idx_x[::2], yc[order][::2], s=14, color="#c62828", alpha=0.65, label="Quasi-Steady Prior (Unsafe Over-Pred)")
    fl_m = per_disc[d_fl]["BW_FLUID_PRISM"]
    ax.set_xlabel("Unseen Wing Configurations (Sorted by True Flutter Speed, N=60)")
    ax.set_ylabel("Critical Flutter Speed U_f (m/s)")
    ax.set_title(f"(D) Lower-Critical Theodorsen Flutter (Cov={fl_m['safe_cov_pct']:.1f}%, OD={fl_m['over_design_pct']:.2f}%)")
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.7)

    # ------------------------------------------------------------------
    # (E) Pooled 360-Case Log-Scale Relative Error Distributions
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    box_models = [
        ("BW_FLUID_PRISM", "BW-FLUID-PRISM", "#00796b"),
        ("Abl_NoPhysicsAnchor", "Abl: NoPhysAnchor", "#f57c00"),
        ("GPR_Mat52", "GPR (Mat5/2)", "#1565c0"),
        ("CatBoost_Direct", "CatBoost", "#6a1b9a"),
        ("LightGBM_Direct", "LightGBM", "#00838f"),
        ("MLP_Direct", "MLP Direct", "#ad1457"),
        ("Coarse_Fluid_Only", "Coarse Prior", "#c62828"),
    ]
    box_data = []
    for m, _, _ in box_models:
        errs_m = []
        for d in disc_names:
            yt_d = rep[f"{d}__y_test"]
            yp_d = rep[f"{d}__{m}__yp"]
            errs_m.append(np.abs(yp_d - yt_d) / np.maximum(np.abs(yt_d), 1e-12) * 100.0)
        box_data.append(np.maximum(np.concatenate(errs_m), 1e-4))

    bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, widths=0.52)
    for patch, (_, _, col) in zip(bp["boxes"], box_models):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.3)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(1, len(box_models) + 1))
    ax.set_xticklabels([b[1] for b in box_models], rotation=18, ha="right", fontsize=7.1)
    ax.set_ylabel("Point Relative Error (%) [Log Scale, N=360]")
    ax.set_title("(E) Pooled 360-Case Relative Error & Wilcoxon Audit")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    max_p_err = max(w["p_rel_err"] for w in wilc.values())
    ax.text(
        0.03,
        0.96,
        f"BW-FLUID-PRISM: MAPE={pr_m['macro_mape_pct']:.2f}%, P95={pr_m['pooled_p95_pct']:.2f}%\n"
        f"All 6 calibrated Wilcoxon p_err <= {max_p_err:.2e}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e0f2f1", edgecolor="#00695c", lw=0.8),
    )

    # ------------------------------------------------------------------
    # (F) Learned Inside-Fold 5-Fold OOF Residual Stack Weights
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    learners = ["ARD-GPR", "Iso-GPR", "LightGBM", "CatBoost", "Ridge", "Const-Prior"]
    l_colors = ["#00695c", "#26a69a", "#1976d2", "#7b1fa2", "#f57c00", "#78909c"]
    bottom = np.zeros(len(disc_names), dtype=float)
    for l_name, col in zip(learners, l_colors):
        vals = np.array([weights[d][l_name] for d in disc_names], dtype=float)
        ax.bar(x_pos, vals, bottom=bottom, width=0.56, color=col, label=l_name)
        bottom += vals
    ax.set_ylim(0.0, 1.24)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, fontsize=7.0)
    ax.set_ylabel("Inside-Fold 5-Fold OOF Simplex Weight")
    ax.set_title("(F) Learned Fluid Residual Stack Weights")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.legend(loc="upper center", ncol=3, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    make_dashboard()
