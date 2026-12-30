"""CFD veri sozlesmesi (Faz 3 girisi): Fluent sonuclarinin surrogate'a donus formati.

Faz 3'te her Fluent kosusu bir satirdir; bu modul satirlari dogrular ve
kabul/edilen kosulari normalize eder. Hedef uretici degisikligi burada
toplanir: `build_dataset`'in 6-DOF ureticisi yerine gecer (bkz.
docs/cfd_case0.md Case-0 tanimi).

Birimler SI; kuvvetler govde cercevesinde (x ileri): duzgun akista Fx < 0
(surukleme -x), kaldirma/moment isaretleri Fluent ciktisiyla ayni.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

GEOM_COLS = ("L", "D_max", "nose_ratio", "tail_ratio", "nose_shape",
             "tail_shape")
FLOW_COLS = ("U_mps", "rho", "nu_m2_s")
FORCE_COLS = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")
META_COLS = ("case_id", "converged", "mesh_cells", "solver")
REQUIRED_COLUMNS = GEOM_COLS + FLOW_COLS + FORCE_COLS + META_COLS


def validate_cfd_table(df: "pd.DataFrame", *,
                       allow_unconverged: bool = False) -> "pd.DataFrame":
    """CFD sonuc tablosunu dogrular; temiz kopya dondurur.

    Kontroller: gerekli sutunlar, sonlu sayilar, U/rho/nu > 0, geometri
    araliklari (GEOM_RANGES ile ayni), yakinsama bayragi. Yakinsamayan
    kosular varsayilanda elenir (allow_unconverged=True ile isaretli gecer).
    """
    import pandas as pd

    from .dataset import GEOM_RANGES

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"eksik CFD sutunu: {missing}")
    out = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    num = [c for c in REQUIRED_COLUMNS
           if c not in ("case_id", "converged", "solver")]
    for c in num:
        out[c] = pd.to_numeric(out[c], errors="raise")
    if not all(bool(v) for v in out["case_id"].astype(str).str.len()):
        raise ValueError("case_id bos olamaz")
    if not bool((out["converged"].isin([True, False])).all()):
        raise ValueError("converged bool olmali")
    if not allow_unconverged and not bool(out["converged"].all()):
        out = out[out["converged"]].reset_index(drop=True)
        if len(out) == 0:
            raise ValueError("yakinsayan CFD kosusu yok")
    if bool((out[["U_mps", "rho", "nu_m2_s"]] <= 0).any().any()):
        raise ValueError("U_mps/rho/nu_m2_s pozitif olmali")
    for name, (lo, hi) in GEOM_RANGES.items():
        bad = (out[name] < lo) | (out[name] > hi)
        if bool(bad.any()):
            raise ValueError(f"{name} DoE araligi disinda "
                             f"([{lo}, {hi}])")
    if bool(out[["Fx_N", "Fy_N", "Fz_N"]].isna().any().any()):
        raise ValueError("kuvvetlerde NaN var")
    if bool((out["mesh_cells"] <= 0).any()):
        raise ValueError("mesh_cells pozitif olmali")
    return out.reset_index(drop=True)
