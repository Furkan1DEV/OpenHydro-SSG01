"""Ornek deney verisi uretimi (sentetik, tekrarlanabilir).

Sabitler openhydro/ui/src/App.tsx icindeki DEFAULT_SPEC / DEFAULT_SIM ile
birebir aynidir; ornek CSV bu sabitlerden tohumlu rastgele gurultuyle
uretilir ki "Karşılaştırma" ekrani altyapi kurulmus gibi calisabilsin.
Gerçek deney verisi data/experiments/ klasorune docs/experiment_format.md
biciminde saklanir.
"""
from __future__ import annotations

import numpy as np

from ..design import DesignSpec
from .engine import run_simulation

DEMO_SPEC: dict = {
    "L": 0.9,
    "D_max": 0.12,
    "nose_ratio": 0.3,
    "tail_ratio": 0.25,
    "nose_shape": 2,
    "tail_shape": 1,
    "base_radius": 0.015,
    "shell_density_kg_m3": 1240,
    "wall_thickness_m": 0.003,
    "shell_mass_kg": None,
    "cd_x": 0.3,
    "cd_n": 0.45,
    "rho": 1025,
    "components": [
        {"name": "Batarya paketi", "mass_kg": 4.0, "x_m": 0.62, "y_m": 0.0, "z_m": 0.005},
        {"name": "Kontrol karti", "mass_kg": 0.25, "x_m": 0.4, "y_m": 0.0, "z_m": -0.004},
        # Notr denge + CB hizasi: 2.64 kg balast, x=0.15 m, z=0.05 m.
        # Eski 1.6 kg / x=0.12 / z=0.03 kombinasyonu B-W=+10.2 N ve
        # 1.5 N itkide takla uretiyordu; bu kombinasyon theta_max ~3.2
        # derece ve 0.2 N'de yuzeye cikmadan ilerler.
        {"name": "Denge agirligi", "mass_kg": 2.64, "x_m": 0.15, "y_m": 0.0, "z_m": 0.05},
    ],
    "fins": [],
}

DEMO_CFG: dict = {
    "duration": 20.0,
    "dt": 0.005,
    "p0": [0.0, 0.0, 0.3],
    "euler0": [0.0, 0.0, 0.0],
    "nu0": [0.0] * 6,
    "current": [0.0, 0.0, 0.0],
    "thrust_n": 0.2,
    "drag_on": True,
    "max_points": 600,
}

DEMO_SAMPLE_RATE_S = 0.05
DEMO_NOISE = {"x_m": 0.08, "z_m": 0.08, "theta_rad": 0.03, "u_mps": 0.03}
DEMO_SEED = 20261006

DEMO_HEADER = "t_s,x_m,z_m,theta_rad,u_mps"

# Faz 5 icin egitim/held-out bolme: train ve heldout ayni "gercek" aractan
# farkli tohumlarla uretilir (tekrar kosusu); arama egitim uzerinde yapilir,
# once/sonra hatasi held-out uzerinden olculur.
TRAIN_OVERRIDES: dict = {"cd_x": 0.55, "cd_n": 1.3}
TRAIN_SEED = 20261007
HELDOUT_SEED = 20261008
VARIANTS = ("e1", "train", "heldout")


def demo_experiment_csv(variant: str = "e1") -> str:
    """Gurultulu ornek deney CSV metni (variant: e1 | train | heldout).

    e1: varsayilan tasarim (DEMO_SPEC) + DEMO_SEED; train/heldout: ayni
    gercek parametreler (TRAIN_OVERRIDES) farkli tohumlarla — "held-out"
    kabul olcutu icin bagimsiz ikinci olcum.
    """
    if variant not in VARIANTS:
        raise ValueError(
            f"bilinmeyen deney varyanti: '{variant}' "
            f"(izinli: {', '.join(VARIANTS)})"
        )
    truth = dict(DEMO_SPEC)
    seed = DEMO_SEED
    if variant == "train":
        truth.update(TRAIN_OVERRIDES)
        seed = TRAIN_SEED
    elif variant == "heldout":
        truth.update(TRAIN_OVERRIDES)
        seed = HELDOUT_SEED

    spec = DesignSpec.from_dict(truth)
    res = run_simulation(spec, {**DEMO_CFG, "max_points": 5000})
    t_s = np.asarray(res["t"], dtype=float)
    eta = np.asarray(res["eta"], dtype=float)
    nu = np.asarray(res["nu"], dtype=float)

    grid = np.arange(0.0, t_s[-1] + 1e-9, DEMO_SAMPLE_RATE_S)
    x = np.interp(grid, t_s, eta[:, 0])
    z = np.interp(grid, t_s, eta[:, 2])
    th = np.interp(grid, t_s, eta[:, 4])
    u = np.interp(grid, t_s, nu[:, 0])

    rng = np.random.default_rng(seed)
    x = x + rng.normal(0.0, DEMO_NOISE["x_m"], x.shape)
    z = z + rng.normal(0.0, DEMO_NOISE["z_m"], z.shape)
    th = th + rng.normal(0.0, DEMO_NOISE["theta_rad"], th.shape)
    u = u + rng.normal(0.0, DEMO_NOISE["u_mps"], u.shape)

    lines = [
        f"# OpenHydro ornek deneyi (sentetik): varyant={variant} "
        "+ tohumlu gurultu",
        f"# bicim: docs/experiment_format.md  kanallar: {DEMO_HEADER}",
        DEMO_HEADER,
    ]
    for i in range(len(grid)):
        lines.append(
            f"{grid[i]:.6g},{x[i]:.6g},{z[i]:.6g},{th[i]:.6g},{u[i]:.6g}"
        )
    return "\n".join(lines) + "\n"
