"""Parametrik revolüsyon (dönme) gövdesi: profil, hacim, ıslak alan, kaldırma merkezi (CB).

Tüm birimler SI: L, D_max [m], hacim [m^3], alan [m^2], konum [m].
Profil tanimi (x=0 burun ucu, x=L kuyruk ucu, r = yaricap):
  burun  (0 <= x <= x_n)     : r = R * (1 - (1 - x/x_n)^n)^(1/n),  n = nose_shape
  silindir (x_n <= x <= L-x_t): r = R
  kuyruk (L-x_t <= x <= L)   : r = r_end + (R - r_end) * (1 - u^m)^(1/m),
                                u = (x - (L - x_t)) / x_t, m = tail_shape
n = 1 -> konik (sivri tepe), n = 2 -> eliptik (yuvarlak tepe), n > 2 -> daha dolgun.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson


@dataclass(frozen=True)
class BodyParams:
    L: float
    D_max: float
    nose_ratio: float = 0.3
    tail_ratio: float = 0.25
    nose_shape: float = 2.0
    tail_shape: float = 1.0
    base_radius: float = 0.0

    def __post_init__(self) -> None:
        if self.L <= 0 or self.D_max <= 0:
            raise ValueError("L ve D_max sifirdan buyuk olmali")
        if not (0.0 <= self.nose_ratio <= 1.0 and 0.0 <= self.tail_ratio <= 1.0):
            raise ValueError("nose_ratio ve tail_ratio [0, 1] araliginda olmali")
        if self.nose_ratio + self.tail_ratio > 1.0:
            raise ValueError("nose_ratio + tail_ratio <= 1 olmali")
        # 1 = konik; 1'den buyuk dolgun/eliptik, 1'den kucuk (0, 1) yumusak/
        # basik burun-kuyruk profilleri (biyonik preset n=0.65, m=0.8).
        if self.nose_shape <= 0.0 or self.tail_shape <= 0.0:
            raise ValueError("shape usluplari > 0 olmali (1 = konik)")
        if not (0.0 <= self.base_radius < self.D_max / 2.0):
            raise ValueError("base_radius [0, D_max/2) araliginda olmali")


@dataclass(frozen=True)
class GeometryProperties:
    volume_m3: float
    lateral_area_m2: float
    base_area_m2: float
    wetted_area_m2: float
    cb_x_m: float
    max_diameter_m: float
    x_m: np.ndarray
    r_m: np.ndarray


class RevolutionBody:
    def __init__(self, params: BodyParams, n_points: int = 2001):
        if n_points < 101 or n_points % 2 == 0:
            raise ValueError("n_points tek sayi ve >= 101 olmali (Simpson)")
        self.params = params
        self.n_points = n_points

    def integration_weights(self) -> np.ndarray:
        """Simpson 1/3 agirliklari (uniform tek sayi grid; onbellekli).

        scipy.integrate.simpson ile birebir ayni sonuc verir (rastgele
        integrandlarla <=1e-15 dogrulandi); sik cagirilan strip
        integrallerinde (surukleme sargisi) arac-konu overhead'ini kaldirir.
        """
        cached = getattr(self, "_weights_cache", None)
        if cached is not None:
            return cached
        x = np.linspace(0.0, self.params.L, self.n_points)
        h = float(x[1] - x[0])
        w = np.ones(self.n_points, dtype=float)
        w[1:-1:2] = 4.0
        w[2:-1:2] = 2.0
        w *= h / 3.0
        self._weights_cache = w
        return w

    def radius(self, x) -> np.ndarray:
        p = self.params
        x = np.asarray(x, dtype=float)
        R = p.D_max / 2.0
        r_end = p.base_radius
        xn = p.nose_ratio * p.L
        xt = p.tail_ratio * p.L
        r = np.zeros_like(x)

        if xn > 0.0:
            m = (x >= 0.0) & (x < xn)
            t = x[m] / xn
            r[m] = R * np.power(
                np.clip(1.0 - np.power(1.0 - t, p.nose_shape), 0.0, None),
                1.0 / p.nose_shape,
            )
        if xt > 0.0:
            m = (x > p.L - xt) & (x <= p.L)
            u = (x[m] - (p.L - xt)) / xt
            r[m] = r_end + (R - r_end) * np.power(
                np.clip(1.0 - np.power(u, p.tail_shape), 0.0, None),
                1.0 / p.tail_shape,
            )

        mid_start = xn if xn > 0.0 else 0.0
        mid_end = p.L - xt if xt > 0.0 else p.L
        mm = (x >= mid_start) & (x <= mid_end)
        r[mm] = R
        r[(x < 0.0) | (x > p.L)] = 0.0
        return r

    def profile(self) -> tuple[np.ndarray, np.ndarray]:
        x = np.linspace(0.0, self.params.L, self.n_points)
        return x, self.radius(x)

    def properties(self) -> GeometryProperties:
        """Profil ozellikleri (hacim, alan, CB, istasyonlar); sonuc onbelleklidir.

        BodyParams frozen oldugundan sonuc degismez; sik cagrimlarda
        (simulasyon adimlari) Simpson yeniden hesabi onlenir.
        """
        cached = getattr(self, "_properties_cache", None)
        if cached is not None:
            return cached
        p = self.params
        x, r = self.profile()
        cross = np.pi * r ** 2
        volume = float(simpson(cross, x=x))
        if volume <= 0.0:
            raise ValueError("Hesaplanan hacim sifir; profil parametrelerini kontrol et")

        dr_dx = np.gradient(r, x)
        lateral = float(simpson(2.0 * np.pi * r * np.sqrt(1.0 + dr_dx ** 2), x=x))
        base = float(np.pi * (r[0] ** 2 + r[-1] ** 2))
        cb_x = float(simpson(x * cross, x=x) / volume)

        self._properties_cache = GeometryProperties(
            volume_m3=volume,
            lateral_area_m2=lateral,
            base_area_m2=base,
            wetted_area_m2=lateral + base,
            cb_x_m=cb_x,
            max_diameter_m=float(np.max(r)) * 2.0,
            x_m=x,
            r_m=r,
        )
        return self._properties_cache
