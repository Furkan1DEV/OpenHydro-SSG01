"""Surrogate degerlendirmesi (Faz 5.1): iki sema, dort model, hedef bazli metrikler.

Semalar:
- ``kfold``  : rastgele 5-bolme (karisik) — ortalama genelleme.
- ``logo``   : leave-one-geometry-out benzeri GroupKFold — test fold'unda
  TAMAMEN yeni geometriler (A UKMAN'IN "yeni geometriye genelleme" testi).

Her hedef icin ayri model egitilir (coklu cikti degil); metrikler fold
uzerinden ortalama +/- std olarak raporlanir. R2 tanimsiz fold'lar
(sabit y) atlanir.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from .models import make_models

SCHEMES = ("kfold", "logo")


def _splits(scheme: str, n_splits: int, seed: int,
            n: int, groups: np.ndarray | None):
    if scheme == "kfold":
        return KFold(n_splits=n_splits, shuffle=True,
                     random_state=seed).split(np.empty((n, 1)))
    if scheme == "logo":
        if groups is None:
            raise ValueError("logo semasi icin groups gerekli")
        return GroupKFold(n_splits=n_splits).split(np.empty((n, 1)), groups=groups)
    raise ValueError(f"bilinmeyen sema: {scheme}")


def evaluate(model_name: str, X: np.ndarray, y: np.ndarray,
             groups: np.ndarray | None = None, *,
             scheme: str = "kfold", n_splits: int = 5,
             seed: int = 0) -> dict:
    """Tek (model, hedef) icin fold metrikleri."""
    factory = make_models(seed).get(model_name)
    if factory is None:
        raise ValueError(f"bilinmeyen model: {model_name}")
    r2s: list[float] = []
    rmses: list[float] = []
    for tr, te in _splits(scheme, n_splits, seed, len(X), groups):
        if len(np.unique(y[tr])) < 2 or len(te) < 2:
            continue
        est = factory().fit(X[tr], y[tr])
        pred = est.predict(X[te])
        r2 = r2_score(y[te], pred)
        if np.isfinite(r2):
            r2s.append(float(r2))
        rmses.append(float(np.sqrt(mean_squared_error(y[te], pred))))
    # Binary/event targets can be constant in a fold.  R² is then mathematically
    # undefined, but RMSE is still meaningful.  Do not abort the whole training
    # run; expose the limitation explicitly in the metric record.
    return {
        "r2_mean": float(np.mean(r2s)) if r2s else None,
        "r2_std": float(np.std(r2s)) if r2s else None,
        "rmse_mean": float(np.mean(rmses)) if rmses else None,
        "rmse_std": float(np.std(rmses)) if rmses else None,
        "n_folds": len(rmses), "r2_defined_folds": len(r2s),
        "r2_folds": [round(v, 5) for v in r2s],
    }


def compare_models(X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
                   feature_names: list[str], target_names: list[str], *,
                   n_splits: int = 5, seed: int = 0,
                   models: list[str] | None = None) -> dict:
    """Tum (hedef x model x sema) karsilastirmasi.

    models: alt kume deemed (varsayilan hepsi). Buyuk veride gp_rbf O(n^3)
    tikanir; gp hicbir hedefte sampiyon degilse cikarmak pratik cozumdur.

    Donus: {"results": {hedef: {sema: {model: metrik}}}, "summary": ...,
            "feature_names": ..., "target_names": ..., "n_samples": N}
    """
    if X.shape[0] != Y.shape[0] or X.shape[0] != groups.shape[0]:
        raise ValueError("X/Y/groups satir sayisi uyusmuyor")
    if X.shape[1] != len(feature_names) or Y.shape[1] != len(target_names):
        raise ValueError("sutun adi sayisi uyusmuyor")
    factories = make_models(seed)
    names = list(factories) if models is None else list(models)
    unknown = [m for m in names if m not in factories]
    if unknown:
        raise ValueError(f"bilinmeyen model: {unknown}")
    results: dict = {}
    for ti, tname in enumerate(target_names):
        y = Y[:, ti]
        results[tname] = {}
        for scheme in SCHEMES:
            results[tname][scheme] = {
                m: evaluate(m, X, y, groups, scheme=scheme,
                            n_splits=n_splits, seed=seed)
                for m in names
            }
    summary: dict[str, dict[str, float]] = {}
    for scheme in SCHEMES:
        summary[scheme] = {}
        for m in names:
            vals = [results[t][scheme][m]["r2_mean"]
                    for t in target_names
                    if results[t][scheme][m]["r2_mean"] is not None]
            summary[scheme][m] = float(np.mean(vals)) if vals else None
    return {
        "results": results,
        "summary": summary,
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "n_samples": int(X.shape[0]),
        "n_splits": n_splits,
        "seed": seed,
    }
