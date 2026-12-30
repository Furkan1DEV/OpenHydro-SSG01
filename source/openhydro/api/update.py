"""Parametre kestirimi: deney CSV'sine gore model parametrelerini ayarlar.

Faz 2 "Guncelleme" ekrani + Faz 5.2 dijital ikiz cekirdegi: kullanici bir ya
da birden fazla parametreyi (cd_x, cd_n, shell_density_kg_m3,
wall_thickness_m) secer; arama, model hatasini (compare'in NRMSE tabanli
model_error_pct) kucultur.

Yontemler:
- least_squares (varsayilan): scipy.optimize.least_squares (TRF, sinirli),
  hedef kanal normalize hata vektoru (compare_residual); her degerlendirme
  tam bir simulasyon kosusudur, butce MAX_EVALS.
- coordinate: 3 tur koordinat arama (tur1 tam aralik, sonraki turler
  araligin %45'i ile 5 noktali izgara), butce MAX_EVALS.

heldout_csv verilirse: arama `csv` (egitim) uzerinde yapilir; once/sonra
model hatasi, kanal metrikleri ve seriler held-out CSV uzerinden
raporlanir (Plan Faz 5 kabul olcutu: "held-out deneyde once %X -> sonra
%Y"); egitim hatalari error_*_train_pct alaninda ayrica doner.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .compare import compare, compare_residual, parse_experiment
from .engine import spec_from_dict
from .schemas import DesignIn

ESTIMATABLE: dict[str, tuple[float, float]] = {
    "cd_x": (0.05, 1.5),
    "cd_n": (0.3, 2.5),
    "shell_density_kg_m3": (600.0, 2400.0),
    "wall_thickness_m": (0.001, 0.012),
}

MAX_EVALS = 80
METHODS = ("least_squares", "coordinate")


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _search_coordinate(spec_dict, cfg, csv_text, params, trace) -> tuple[dict, int]:
    """Koordinat arama (tur1 tam aralik, sonrakiler %45 daralan izgara)."""

    def full(vals: dict) -> dict:
        d = dict(spec_dict)
        d.update(vals)
        result = compare(spec_from_dict(d), cfg, csv_text, series=False)
        if result['model_error_pct'] is None:
            raise ValueError('Parametre kestirimi için değişken referans kanalı gerekir.')
        return result

    start_vals = {p: float(spec_dict[p]) for p in params}
    base = full(start_vals)
    best = dict(start_vals)
    best_err = float(base["model_error_pct"])
    trace.append({"step": 0, "err": best_err, **best})
    n_evals = 1
    step = 0

    spans = {p: ESTIMATABLE[p][1] - ESTIMATABLE[p][0] for p in params}
    for _round in range(3):
        for p in params:
            lo, hi = ESTIMATABLE[p]
            half = spans[p] / 2.0
            c = best[p]
            pts = [c - half + i * (2.0 * half) / 4.0 for i in range(5)]
            cand = sorted({_clamp(q, lo, hi) for q in pts})
            local_best, local_err = c, best_err
            for q in cand:
                if abs(q - c) < 1e-15:
                    continue
                if n_evals >= MAX_EVALS:
                    raise ValueError(
                        f"degerlendirme siniri asildi ({MAX_EVALS})")
                trial = dict(best)
                trial[p] = q
                r = full(trial)
                n_evals += 1
                step += 1
                e = float(r["model_error_pct"])
                trace.append({"step": step, "err": e, **trial})
                if e < local_err - 1e-12:
                    local_err, local_best = e, q
            best[p] = local_best
            best_err = local_err
        spans = {p: spans[p] * 0.45 for p in params}
    return best, n_evals


def _search_least_squares(spec_dict, cfg, csv_text, params, trace) -> tuple[dict, int]:
    """Sinirli dogrusal olmayan en kucuk kareler (scipy TRF)."""
    lo = np.array([ESTIMATABLE[p][0] for p in params])
    hi = np.array([ESTIMATABLE[p][1] for p in params])
    x0 = np.clip(np.array([float(spec_dict[p]) for p in params]), lo, hi)

    def resid(x: np.ndarray) -> np.ndarray:
        vals = {p: float(v) for p, v in zip(params, x)}
        r, lens = compare_residual(spec_from_dict({**spec_dict, **vals}),
                                   cfg, csv_text)
        errs = []
        i = 0
        for length in lens:
            errs.append(float(np.sqrt(np.mean(r[i:i + length] ** 2))))
            i += length
        trace.append({"step": len(trace),
                      "err": float(np.mean(errs)), **vals})
        return r

    res = least_squares(resid, x0, bounds=(lo, hi), method="trf",
                        max_nfev=MAX_EVALS)
    best = {p: float(v) for p, v in zip(params, res.x)}
    return best, len(trace)


def estimate(spec_dict: dict, cfg: dict, csv_text: str,
             params: list[str], *, method: str = "least_squares",
             holdout_csv: str | None = None) -> dict:
    """Parametreleri kucultucu yonde arar (Faz 2 guncelleme + Faz 5 held-out).

    cfg: SimulateIn alanlari ('csv', 'holdout_csv' ve 'params' disinda).
    method: 'least_squares' (varsayilan) | 'coordinate'.
    holdout_csv: verilirse arama egitim CSV'sinde, once/sonra ciktisi
    held-out uzerinden raporlanir.
    """
    if not params:
        raise ValueError("en az bir parametre secin")
    if len(set(params)) != len(params):
        raise ValueError("parametre listesinde tekrar var")
    for p in params:
        if p not in ESTIMATABLE:
            raise ValueError(
                f"kestirilemeyen parametre '{p}' "
                f"(izinli: {', '.join(ESTIMATABLE)})"
            )
    if method not in METHODS:
        raise ValueError(
            f"bilinmeyen yontem '{method}' (izinli: {', '.join(METHODS)})"
        )
    try:
        spec_dict = DesignIn(**spec_dict).model_dump()
    except Exception as exc:  # noqa: BLE001 - ValidationError mesaji yeterli
        raise ValueError(f"gecersiz tasarim girdisi: {exc}") from exc
    parse_experiment(csv_text)
    if holdout_csv is not None:
        parse_experiment(holdout_csv)

    start_vals = {p: float(spec_dict[p]) for p in params}
    trace: list[dict] = []
    if method == "least_squares":
        best, n_evals = _search_least_squares(
            spec_dict, cfg, csv_text, params, trace)
    else:
        best, n_evals = _search_coordinate(
            spec_dict, cfg, csv_text, params, trace)

    def full(vals: dict, csv: str, series: bool) -> dict:
        d = dict(spec_dict)
        d.update(vals)
        result = compare(spec_from_dict(d), cfg, csv, series=series)
        if result['model_error_pct'] is None:
            raise ValueError('Güncelleme skoru için değişken referans kanalı gerekir.')
        return result

    # Safeguard: kestirim egitim hatasini kucultmuyorsa (les yoksa) baslangic
    # degerine donulur — raporlanan model_error_pct buyumemesi garantisi.
    # Held-out hicbir sekilde secim icin kullanilmaz (yanli test verisi).
    error_before_train = error_after_train = None
    if holdout_csv is not None:
        error_before_train = float(
            full(start_vals, csv_text, series=False)["model_error_pct"])
        error_after_train = (
            error_before_train if best == start_vals
            else float(full(best, csv_text, series=False)["model_error_pct"]))
        if error_after_train > error_before_train + 1e-12:
            best = dict(start_vals)
            error_after_train = error_before_train

    series_csv = holdout_csv if holdout_csv is not None else csv_text
    res_before = full(start_vals, series_csv, series=True)
    res_after = (res_before if best == start_vals
                 else full(best, series_csv, series=True))
    if holdout_csv is None:
        if res_after["model_error_pct"] > res_before["model_error_pct"] + 1e-12:
            best = dict(start_vals)
            res_after = res_before

    return {
        "params": list(params),
        "method": method,
        "holdout": holdout_csv is not None,
        "before": start_vals,
        "after": best,
        "error_before_pct": float(res_before["model_error_pct"]),
        "error_after_pct": float(res_after["model_error_pct"]),
        "error_before_train_pct": error_before_train,
        "error_after_train_pct": error_after_train,
        "n_evals": n_evals,
        "trace": trace,
        "exp": res_before["exp"],
        "sim_before": res_before["sim"],
        "sim_after": res_after["sim"],
        "metrics_before": res_before["metrics"],
        "metrics_after": res_after["metrics"],
        "meta": res_after["meta"],
    }
