"""Egitilmis vekil modeller: tam veride final egitim + tahmin + kalicilik.

Degerlendirme (evaluate.py) modelleri fold icinde egitip atar; bu modul
KANONIK veri setinde (stabil600cdn) hedef basina sampiyonu secip TUM
veride yeniden egitir ve tahmin servisine sunar:
    bundle = train_final_models()   # bir kez (~1-2 dk)
    predict_for_spec(bundle, spec, thrust_n)  # milisaniyede 8 hedef
Kalicilik joblib ile (API ilk cagrida tembel yukler, sonra bellekte).
Sema secimi LOGO'dur (genelleme); tohum sabittir (tekrarlanabilirlik).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .dataset import ALL_FEATURE_NAMES, GEOM_NAMES, TARGET_NAMES
from .features import physics_features
from .models import make_models

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = REPO_ROOT / "data" / "surrogate" / "dataset_stabil600cdn.csv"
DEFAULT_RESULTS = REPO_ROOT / "data" / "surrogate" / "results_stabil600cdn.json"
BUNDLE_PATH = REPO_ROOT / "data" / "surrogate" / "surrogate_bundle.joblib"

SCHEME = "logo"
SEED = 20261007
# Koruma altindaki girdiler: 6 geometri + itki (tum ozelnitelikler egitim
# araligiyla sinirli degil; nitelesmis ciktilar egitim araliginin disina
# cikabilir — bunlar raporlanir, tahmin yine de doner).
GUARD_FEATURES = tuple(ALL_FEATURE_NAMES[:7])
Z95 = 1.96  # normal approx. %95 guven katsayisi (LOGO RMSE tabanli)


def best_models_from_results(results: dict,
                             scheme: str = SCHEME) -> dict[str, str]:
    """Hedef basina en yuksek R2'li model adi (LOGO genelleme)."""
    out = {}
    for tgt in results["target_names"]:
        best = max(results["results"][tgt][scheme].items(),
                   key=lambda kv: kv[1]["r2_mean"])
        out[tgt] = best[0]
    return out


def train_final_models(csv_path: str | Path = DEFAULT_DATASET,
                       results_path: str | Path = DEFAULT_RESULTS,
                       seed: int = SEED) -> dict:
    """Kanonik veride final egitim; tahmin-hazir demet dondurur."""
    df = pd.read_csv(csv_path)
    results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    feat = [c for c in df.columns
            if c not in tuple(TARGET_NAMES) + ("geometry_id",)]
    if list(feat) != list(ALL_FEATURE_NAMES):
        raise ValueError("egitim CSV'si kanonik ozniteliklerle uyusmuyor: "
                         + str([c for c in ALL_FEATURE_NAMES
                                if c not in feat]))
    X = df[feat].to_numpy()
    factories = make_models(seed)
    best = best_models_from_results(results)
    models = {}
    for tgt in results["target_names"]:
        est = factories[best[tgt]]()
        est.fit(X, df[tgt].to_numpy())
        models[tgt] = est
    # Egitsel araliklar (OOD denetimi icin) + LOGO tabanli %95 bant:
    # sampiyon modelin LOGO RMSE'si kalan hata olcusudur; bant = +-1.96*RMSE
    # (yaklasik; raporlandigi sekilde yorumlanmalidir).
    ranges = {c: [float(df[c].min()), float(df[c].max())] for c in feat}
    interval95 = {}
    for tgt in results["target_names"]:
        rmse = results["results"][tgt][SCHEME][best[tgt]]["rmse_mean"]
        interval95[tgt] = Z95 * float(rmse)
    return {
        "models": models,
        "features": list(feat),
        "targets": list(results["target_names"]),
        "best": best,
        "ranges": ranges,
        "interval95": interval95,
        "meta": {"dataset": str(csv_path), "results": str(results_path),
                 "seed": seed, "scheme": SCHEME,
                 "n_samples": int(len(df)),
                 "interval": f"LOGO RMSE x {Z95} (yaklasik %95)"},
    }


def save_bundle(bundle: dict, path: str | Path = BUNDLE_PATH) -> str:
    """Demeti diske yazar; yol dondurur."""
    joblib.dump(bundle, path)
    return str(path)


def load_bundle(path: str | Path = BUNDLE_PATH) -> dict:
    """Diskten demet yukler."""
    bundle = joblib.load(path)
    if set(bundle["models"]) != set(bundle["targets"]):
        raise ValueError("bozuk demet: model/hedef eslesmiyor")
    return bundle


def features_for_spec(spec_dict: dict, thrust_n: float) -> np.ndarray:
    """Spec + itki -> (25,) girdi vektoru (simulasyonsuz, fizik oznitelikli)."""
    row = [float(spec_dict[name]) for name in GEOM_NAMES]
    row.append(float(thrust_n))
    phys = physics_features(spec_dict, thrust_n)
    row.extend(float(phys[name]) for name in ALL_FEATURE_NAMES[7:])
    return np.asarray(row, dtype=float)


def _targets_from_x(bundle: dict, x: np.ndarray) -> dict[str, float]:
    """(1,25) girdiden hedef sozlugu (ortak cekirdek)."""
    xr = x.reshape(1, -1)
    return {tgt: float(bundle["models"][tgt].predict(xr)[0])
            for tgt in bundle["targets"]}


def predict_for_spec(bundle: dict, spec_dict: dict,
                     thrust_n: float) -> dict[str, float]:
    """Tek spec/itki icin 8 hedef tahmini (sozluk)."""
    return _targets_from_x(bundle, features_for_spec(spec_dict, thrust_n))


def assess_spec(bundle: dict, spec_dict: dict,
                thrust_n: float) -> dict:
    """Tahmin + OOD denetimi + yaklasik %95 bant (dürüstlük zarfi).

    - ood: egitim araliginin disindaki korumali girdiler (adlari).
    - in_range: hicbir korumali girdi disarda degil.
    - lo/hi: hedef basina +-1.96*LOGO RMSE (yaklasik %95 bant).
    Tahmin HER ZAMAN doner; ood varsa kullaniciden motor kontrolu istenir
    (rapor 7.5 kurali).
    """
    x = features_for_spec(spec_dict, thrust_n)
    targets = _targets_from_x(bundle, x)
    ranges = bundle.get("ranges") or {}
    ood = []
    for i, name in enumerate(GUARD_FEATURES):
        if name in ranges:
            lo, hi = ranges[name]
            if not (lo <= x[i] <= hi):
                ood.append(name)
    hw = bundle.get("interval95") or {}
    return {
        "targets": targets,
        "lo": {t: targets[t] - hw.get(t, 0.0) for t in targets},
        "hi": {t: targets[t] + hw.get(t, 0.0) for t in targets},
        "ood": ood,
        "in_range": not ood,
    }
