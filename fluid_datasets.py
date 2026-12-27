"""Deterministic disjoint Train/Cal/Test dataset generator for BW-FLUID-PRISM.

Generates strictly disjoint:
  - N_train = 90
  - N_cal   = 40
  - N_test  = 60
per discipline across all 6 conservation-law fluid mechanics & CFD disciplines:
  - 1,140 exact high-fidelity solves total
  - 360 unseen test cases/model x 8 models = 2,880 evaluations
  - 240 disjoint conformal calibration cases
  - 0 duplicate inputs across splits (SHA-256 verified)
  - 100% live conservation-law check (< 1e-8) on every single generated case
  - SHA-256 pinned manifest in data/manifest_fluid_sha256.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import qmc

from fluid_physics import (
    DISCIPLINES,
    _theta_beta_m,
    laval_nozzle_backpressure_bracket,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_TRAIN = 90
N_CAL = 40
N_TEST = 60
N_TOTAL = N_TRAIN + N_CAL + N_TEST


def _theta_max_deg(M_inf: float, gamma: float = 1.40) -> float:
    mu_m = math.asin(1.0 / M_inf)
    b_grid = np.linspace(mu_m + 1e-4, 0.5 * math.pi - 1e-3, 180)
    t_max = max(_theta_beta_m(float(b), M_inf, gamma) for b in b_grid)
    return math.degrees(t_max)


def _sample_discipline_inputs(name: str, n_samples: int, seed: int) -> np.ndarray:
    """Latin-Hypercube sample strictly physical design points for discipline `name`."""
    n_dim = len(DISCIPLINES[name]["features"])
    sampler = qmc.LatinHypercube(d=n_dim, seed=seed)
    u = sampler.random(n=n_samples)

    if name == "Laval_Nozzle_NormalShock":
        X = np.empty((n_samples, 6), dtype=float)
        P0 = 350.0 + u[:, 0] * (1450.0 - 350.0)
        T0 = 320.0 + u[:, 1] * (900.0 - 320.0)
        AR = 1.9 + u[:, 2] * (5.2 - 1.9)
        f_LD = 0.015 + u[:, 4] * (0.22 - 0.015)
        gam = 1.28 + u[:, 5] * (1.41 - 1.28)
        pb = np.empty(n_samples, dtype=float)
        for i in range(n_samples):
            p_lo, p_hi = laval_nozzle_backpressure_bracket(float(AR[i]), float(f_LD[i]), float(gam[i]))
            pb[i] = p_lo + (0.06 + 0.88 * float(u[i, 3])) * (p_hi - p_lo)
        X[:, 0] = P0
        X[:, 1] = T0
        X[:, 2] = AR
        X[:, 3] = pb
        X[:, 4] = f_LD
        X[:, 5] = gam
        return X

    if name == "Supersonic_ObliqueShock_Heat":
        X = np.empty((n_samples, 6), dtype=float)
        M_inf = 2.4 + u[:, 0] * (6.2 - 2.4)
        P_inf = 2.0 + u[:, 2] * (45.0 - 2.0)
        T_inf = 190.0 + u[:, 3] * (290.0 - 190.0)
        x_ramp = 0.15 + u[:, 5] * (1.80 - 0.15)
        theta_deg = np.empty(n_samples, dtype=float)
        T_w = np.empty(n_samples, dtype=float)
        for i in range(n_samples):
            tmax = _theta_max_deg(float(M_inf[i]), 1.40)
            hi_th = min(20.0, 0.72 * tmax)
            theta_deg[i] = 4.5 + float(u[i, 1]) * (hi_th - 4.5)
            # Ensure wall strictly cooler than recovery temperature so aerodynamic heating > 0
            T_aw_est = float(T_inf[i]) * (1.0 + 0.845 * 0.2 * float(M_inf[i]) ** 2)
            tw_hi = min(820.0, 0.74 * T_aw_est)
            tw_lo = min(280.0, 0.45 * T_aw_est)
            T_w[i] = tw_lo + float(u[i, 4]) * max(tw_hi - tw_lo, 40.0)
        X[:, 0] = M_inf
        X[:, 1] = theta_deg
        X[:, 2] = P_inf
        X[:, 3] = T_inf
        X[:, 4] = T_w
        X[:, 5] = x_ramp
        return X

    if name == "NS2D_ChannelStep_Shear":
        lo = np.array([40.0, 0.22, 3.0, -0.35, 0.6, 1.0])
        hi = np.array([420.0, 0.56, 6.0, 0.55, 4.5, 4.0])
        return lo + u * (hi - lo)

    if name == "WaterHammer_Surge_MOC":
        lo = np.array([500.0, 0.18, 880.0, 0.9, 0.35, 0.65, 0.014])
        hi = np.array([2800.0, 0.85, 1320.0, 3.2, 3.20, 2.40, 0.044])
        return lo + u * (hi - lo)

    if name == "NonNewtonian_PipeNetwork_Head":
        lo = np.array([15.0, 0.5, 0.02, 0.58, 0.75, 0.20, 0.05])
        hi = np.array([90.0, 18.0, 0.65, 1.32, 1.45, 0.80, 1.20])
        return lo + u * (hi - lo)

    if name == "Aeroelastic_Flutter_Speed":
        lo = np.array([0.25, 12.0, 0.06, -0.40, 0.44, 22.0, 0.25])
        hi = np.array([0.95, 55.0, 0.30, 0.02, 0.68, 75.0, 0.82])
        return lo + u * (hi - lo)

    raise ValueError(f"Unknown discipline: {name}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_all_datasets(master_seed: int = 20261227) -> Dict[str, dict]:
    """Generate and persist all 6 fluid mechanics datasets with SHA-256 manifest."""
    t_start = time.perf_counter()
    npz_payload: Dict[str, np.ndarray] = {}
    manifest: Dict[str, dict] = {
        "schema_version": "bw-fluid-prism-v1",
        "master_seed": master_seed,
        "splits": {"train": N_TRAIN, "cal": N_CAL, "test": N_TEST},
        "disciplines": {},
    }

    for d_idx, (name, spec) in enumerate(DISCIPLINES.items()):
        t0 = time.perf_counter()
        # Generate strictly disjoint splits with independent LHS seeds
        X_tr = _sample_discipline_inputs(name, N_TRAIN, seed=master_seed + 100 * d_idx + 1)
        X_ca = _sample_discipline_inputs(name, N_CAL, seed=master_seed + 100 * d_idx + 2)
        X_te = _sample_discipline_inputs(name, N_TEST, seed=master_seed + 100 * d_idx + 3)

        # Verify zero overlap across all 3 splits
        def _row_hashes(arr: np.ndarray) -> set:
            return {hashlib.sha256(np.round(r, 10).tobytes()).hexdigest() for r in arr}

        h_tr, h_ca, h_te = _row_hashes(X_tr), _row_hashes(X_ca), _row_hashes(X_te)
        assert len(h_tr & h_ca) == 0 and len(h_tr & h_te) == 0 and len(h_ca & h_te) == 0, f"Overlap in {name}!"

        X_all = np.vstack([X_tr, X_ca, X_te])
        y_hf = np.empty(N_TOTAL, dtype=float)
        y_coarse = np.empty(N_TOTAL, dtype=float)
        cons_errs = np.empty(N_TOTAL, dtype=float)
        inv_list: List[np.ndarray] = []

        hf_fn = spec["hf"]
        coarse_fn = spec["coarse"]
        for i in range(N_TOTAL):
            yi, cerr, _ = hf_fn(X_all[i])
            yc, inv = coarse_fn(X_all[i])
            if not (np.isfinite(yi) and yi > 0.0 and np.isfinite(yc) and yc > 0.0):
                raise RuntimeError(f"Non-finite or non-positive output in {name} idx={i}: y={yi}, yc={yc}")
            if cerr >= 1e-8:
                raise RuntimeError(f"Conservation gate failed in {name} idx={i}: cons_err={cerr:.3e}")
            y_hf[i] = yi
            y_coarse[i] = yc
            cons_errs[i] = cerr
            inv_list.append(inv)

        inv_all = np.vstack(inv_list)
        i1 = N_TRAIN
        i2 = N_TRAIN + N_CAL

        npz_payload[f"{name}__X_train"] = X_all[:i1]
        npz_payload[f"{name}__y_train"] = y_hf[:i1]
        npz_payload[f"{name}__yc_train"] = y_coarse[:i1]
        npz_payload[f"{name}__inv_train"] = inv_all[:i1]

        npz_payload[f"{name}__X_cal"] = X_all[i1:i2]
        npz_payload[f"{name}__y_cal"] = y_hf[i1:i2]
        npz_payload[f"{name}__yc_cal"] = y_coarse[i1:i2]
        npz_payload[f"{name}__inv_cal"] = inv_all[i1:i2]

        npz_payload[f"{name}__X_test"] = X_all[i2:]
        npz_payload[f"{name}__y_test"] = y_hf[i2:]
        npz_payload[f"{name}__yc_test"] = y_coarse[i2:]
        npz_payload[f"{name}__inv_test"] = inv_all[i2:]
        npz_payload[f"{name}__cons_errs"] = cons_errs

        coarse_mape = float(np.mean(np.abs(y_coarse[i2:] - y_hf[i2:]) / np.maximum(np.abs(y_hf[i2:]), 1e-12)) * 100.0)
        elapsed = time.perf_counter() - t0
        manifest["disciplines"][name] = {
            "critical": spec["critical"],
            "unit": spec["unit"],
            "n_features": int(X_all.shape[1]),
            "n_train": N_TRAIN,
            "n_cal": N_CAL,
            "n_test": N_TEST,
            "y_test_min": float(np.min(y_hf[i2:])),
            "y_test_max": float(np.max(y_hf[i2:])),
            "y_test_std": float(np.std(y_hf[i2:])),
            "coarse_test_mape_pct": coarse_mape,
            "max_conservation_err": float(np.max(cons_errs)),
            "median_conservation_err": float(np.median(cons_errs)),
            "gen_seconds": float(elapsed),
        }
        print(
            f"  [{d_idx + 1}/6] {name:30s} | N=190 | y_test=[{np.min(y_hf[i2:]):.3g}, {np.max(y_hf[i2:]):.3g}] "
            f"| coarse_MAPE={coarse_mape:5.1f}% | max_cons={np.max(cons_errs):.2e} | {elapsed:5.2f}s"
        )

    npz_path = DATA_DIR / "fluid_6disc_datasets.npz"
    np.savez_compressed(npz_path, **npz_payload)
    manifest["dataset_file"] = "data/fluid_6disc_datasets.npz"
    manifest["dataset_sha256"] = _sha256_file(npz_path)
    manifest["dataset_bytes"] = int(npz_path.stat().st_size)
    manifest["total_hf_solves"] = int(N_TOTAL * len(DISCIPLINES))
    manifest["total_gen_seconds"] = float(time.perf_counter() - t_start)

    manifest_path = DATA_DIR / "manifest_fluid_sha256.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Saved {npz_path.name} ({manifest['dataset_bytes']} bytes, sha256={manifest['dataset_sha256'][:16]}...) "
        f"in {manifest['total_gen_seconds']:.2f}s"
    )
    return manifest


if __name__ == "__main__":
    generate_all_datasets()
