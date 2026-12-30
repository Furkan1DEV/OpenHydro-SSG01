"""Sobol duyarlılik analizi (Faz 6): SALib + 6-DOF motor modeli.

Soru: hedef metrik (mesafe, yunuslama) belirsiz tasiyan girdi araliklarinda
en cok hangi parametreye bagli? S1 (birinci sirasi) -> ana etki,
ST (toplam) -> etkilesimler dahil. Saltelli/Jansen ornekleme (SALib sobol).

Girdiler hem geometri (L, D, oranlar, sekiller) hem model parametresi
(cd_x) hem kosu (thrust) kapsar; sinirlar surrogate DoE araliklariyla uyumlu
(cd_x icin ayrica calisma araligi). CFD verisi gelince ayni fonksiyon
calisir; yalnizca evaluate_matrix icindeki modele bakilir.
"""
from __future__ import annotations

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from ..design import DesignSpec
from ..surrogate.dataset import spec_for
from ..surrogate.dataset import run_case

# (ad, alt, ust) — surrogate DoE ile ayni araliklar + cd_x/thrust
VAR_SPECS: tuple[tuple[str, float, float], ...] = (
    ("L", 0.60, 1.20),
    ("D_max", 0.08, 0.16),
    ("nose_ratio", 0.20, 0.45),
    ("tail_ratio", 0.15, 0.35),
    ("nose_shape", 1.0, 4.0),
    ("tail_shape", 1.0, 3.0),
    ("cd_x", 0.10, 1.00),
    ("thrust_n", 0.50, 2.50),
)
SENS_TARGETS = ("distance_m", "theta_max_deg")


def build_problem() -> dict:
    """SALib problem tanimi (8 girdi)."""
    return {
        "num_vars": len(VAR_SPECS),
        "names": [n for n, _, _ in VAR_SPECS],
        "bounds": [[lo, hi] for _, lo, hi in VAR_SPECS],
    }


def evaluate_matrix(X: np.ndarray, *, duration: float = 20.0) -> np.ndarray:
    """(N,8) girdi matrisinden (N,2) hedef matrisi (distance, theta_max)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != len(VAR_SPECS):
        raise ValueError(f"beklenen {len(VAR_SPECS)} sutun, gelen {X.shape[1]}")
    out = np.empty((X.shape[0], len(SENS_TARGETS)), dtype=float)
    for i, row in enumerate(X):
        spec = spec_for(row[:6])
        spec["cd_x"] = float(row[6])
        m = run_case(spec, float(row[7]), duration=duration)
        out[i] = [m["distance_m"], m["theta_max_deg"]]
    return out


def sobol_analysis(n_base: int = 128, seed: int = 20261007, *,
                   duration: float = 20.0, progress: bool = False) -> dict:
    """Sobol S1/ST indeksleri; n_base -> N*(D+2) kosu (calc_second_order=False)."""
    if n_base < 4:
        raise ValueError("n_base >= 4 olmali")
    problem = build_problem()
    X = sobol_sample.sample(problem, n_base, seed=seed,
                            calc_second_order=False)
    if progress:
        print(f"Sobol orneklem: {X.shape[0]} kosu", flush=True)
    Y = evaluate_matrix(X, duration=duration)
    targets: dict[str, dict] = {}
    for ti, tname in enumerate(SENS_TARGETS):
        Si = sobol_analyze.analyze(problem, Y[:, ti],
                                   calc_second_order=False, seed=seed)
        targets[tname] = {
            "S1": {v: float(s) for v, s in zip(problem["names"], Si["S1"])},
            "ST": {v: float(s) for v, s in zip(problem["names"], Si["ST"])},
            "S1_conf": {v: float(c) for v, c in
                        zip(problem["names"], Si["S1_conf"])},
        }
    return {
        "targets": targets,
        "problem": problem,
        "n_base": int(n_base),
        "n_samples": int(X.shape[0]),
        "seed": int(seed),
    }
