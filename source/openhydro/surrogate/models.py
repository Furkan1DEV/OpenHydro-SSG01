"""Surrogate model karsilastirmasi (Faz 5.1 guclendirme): 6 model fabrikasi.

Plan "Dürüst not": veri rejimi kucuk (yuzlerce) — bu rejimde GP ve basit
modeller sikla sinir agindan iyi cikar; sonuc ne cikarsa o dogru raporlanir.
Her estimatör sklearn Pipeline icinde (olcekleme onemli: GP/MLP/Ridge).
Agac modelleri olceklemeden etkilenmez ama Pipeline birligi korunur.
"""
from __future__ import annotations

from typing import Callable

from sklearn.ensemble import (ExtraTreesRegressor,
                              GradientBoostingRegressor,
                              HistGradientBoostingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

ModelFactory = Callable[[], Pipeline]


def make_models(seed: int = 0) -> dict[str, ModelFactory]:
    """Alti modelin fabrikalari (her fit yeniden kurulur, durum taşınmaz)."""
    return {
        "poly_ridge": lambda: Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("fit", Ridge(alpha=1e-3)),
        ]),
        "gp_rbf": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("fit", GaussianProcessRegressor(
                kernel=RBF() + WhiteKernel(1e-4),
                normalize_y=True, random_state=seed, n_restarts_optimizer=2,
            )),
        ]),
        "gbr": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("fit", GradientBoostingRegressor(
                n_estimators=500, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=seed,
            )),
        ]),
        "hgb": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("fit", HistGradientBoostingRegressor(
                max_iter=500, learning_rate=0.05, max_depth=8,
                early_stopping=True, random_state=seed,
            )),
        ]),
        "et": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("fit", ExtraTreesRegressor(
                n_estimators=500, min_samples_leaf=2, n_jobs=1,
                random_state=seed,
            )),
        ]),
        "mlp": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("fit", MLPRegressor(
                hidden_layer_sizes=(64, 32), max_iter=3000, random_state=seed,
                early_stopping=True,
            )),
        ]),
    }
