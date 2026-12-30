"""Genellestirilmis yapili (structured) eksenel-simetrik CFD mesh ureteci.

Tek blok transfinite (Coons/TFI) ag + duvar-normal sinir tabaka harmani.
`su2/mesh_tfi.py` uretecinin parametrik genellemesidir:

  * Govde profili `openhydro/core/geometry.py` RevolutionBody.radius ile
    birebir aynidir (0 <= x <= L).
  * Eksenel dagilim: govde uzerinde `local_face_size_m` hedef hucre boyu,
    burun/kuyrukta `edge_sharpness` (0..1) ile geometrik kumeleme.
  * Normal yon: `first_layer_m` ilk katman, `bl_growth` geometrik buyume,
    `bl_layers` kata kadar sinir tabaka; kalan `n_normal` hucre farfield'a
    kademeli gecer. Ilk katmanlar duvar normali boyunca yurutulur (duvarda
    dik hucreler), sonra TFI'ye yumusakca karisir.
  * Kalite metrikleri (alan, ortogonallik, aspect ratio, buyume, skewness)
    hucre bazinda vektorize hesaplanir.
  * `to_su2_text(...)` SU2 ASCII v2 ciktisi uretir (mevcut
    `su2/mesh_tfi.write_su2` bicimiyle birebir uyumlu).

Tum birimler SI. Disariya acilan `build_mesh(...)` sozlugu JSON'a
serilestirilebilir; yalnizca `_X/_Y/_quads/_markers` anahtarlari numpy
dizisi tutar (API bunlari disariya vermez).

Taban notu: tek blok yapili agda taban yuzeyi ayri blok olmadan
kapatilamaz; kuyruk, kisa bir "kuyruk kapagi" ile eksene kapatilir.
Taban suruklemesi panel cozucude (Cp_base) ayri modellendigi icin cift
sayim yoktur. Bu not `warnings` listesinde de bildirilir.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.geometry import RevolutionBody
from ..design.spec import DesignSpec

__all__ = ["build_mesh", "to_su2_text", "DEFAULT_NU"]

DEFAULT_NU = 0.001080 / 1025.0  # ortak manifestodaki 20 °C deniz suyu (m^2/s)

# --- guvenli girdi sinirlari (API de ayni araliklari dogrular) ---------- #
MIN_LOCAL_FACE_M = 5.0e-4       # 0.5 mm
MAX_LOCAL_FACE_M = 5.0e-2       # 50 mm
MIN_BODY_CELLS = 8
MAX_BODY_CELLS = 6000
MIN_NORMAL = 4
MAX_NORMAL = 300
MAX_BL_LAYERS = 40
MIN_GROWTH = 1.0
MAX_GROWTH = 1.5
MAX_TOTAL_CELLS = 800_000

# Kenar oranlari: eksenel dagilimda geometrik oran (<= 1.15 sarti).
_AXIAL_RATIO = 1.12
# BL disi (field) gecisinde kabul edilen en buyuk duvar-normal oran.
_MAX_BL_FRACTION = 0.30
# Normal yon harman olcegi (BL kalinliginin kaci): exp(-(u/scale)^2)
_NORMAL_BLEND_SCALE = 1.25
# Ust sinir x dagiliminda duzgun payi (0 = alt sinir kopyasi).
_TOP_UNIFORM_FRAC = 0.50
# Duvar normali ile TFI arasindaki karisim: |n_x| buyudukce (burun/kuyruk
# gibi eksene dik yuzeylerde) normal yurutme kapatilir; aksi halde eksen
# izgarasiyla kesisen ince dilimler olusur.
_STEEP_NX_LO = 0.50
_STEEP_NX_HI = 0.90
# Onizleme cizgilerinde nokta sayisi.
_PREVIEW_POINTS = 120


# --------------------------------------------------------------------- #
#  Yardimcilar
# --------------------------------------------------------------------- #
def _as_spec(spec) -> DesignSpec:
    """dict / DesignSpec -> DesignSpec (Turkce hata mesaji)."""
    if isinstance(spec, DesignSpec):
        ds = spec
    elif spec is None:
        ds = DesignSpec()
    elif isinstance(spec, dict):
        try:
            ds = DesignSpec.from_dict(spec)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Tasarim spec gecersiz: {exc}") from exc
    else:
        raise ValueError("spec bir JSON nesnesi (dict) olmali")
    # BodyParams dogrulamalari (L, D_max, oranlar, base_radius ...)
    ds.body_params()
    return ds


def _geom_sum(ratio: float, n: int, first: float) -> float:
    """Geometrik seri toplami: first * (1 + r + ... + r^(n-1))."""
    if n <= 0:
        return 0.0
    lr = math.log(ratio)
    if abs(lr) < 1e-12:
        return n * first
    return first * math.expm1(n * lr) / math.expm1(lr)


def _solve_ratio(first: float, n: int, total: float) -> float:
    """first * (r^n - 1)/(r - 1) = total denklemini log-uzayda cozer."""
    if n <= 0:
        return 1.0
    if total <= 0.0:
        return 1.0
    if first * n == total:
        return 1.0
    lo, hi = 1.0e-4, 10.0
    if _geom_sum(lo, n, first) > total:
        return lo
    if _geom_sum(hi, n, first) < total:
        return hi
    for _ in range(90):
        mid = math.sqrt(lo * hi)
        if _geom_sum(mid, n, first) < total:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def _graded_sizes(first: float, n: int, total: float) -> np.ndarray:
    """Toplami tam `total` olan geometrik hucre boylari (n adet)."""
    r = _solve_ratio(first, n, total)
    sizes = first * r ** np.arange(n, dtype=float)
    s = float(sizes.sum())
    if s <= 0.0 or not np.isfinite(s):
        return np.full(n, total / n)
    return sizes * (total / s)


def _axis_sizes(first: float, total: float, cap: float) -> np.ndarray:
    """Eksen bolgesi hucre boylari: `cap`'e kadar geometrik, sonra duzgun.

    Ust sinir, iki eksenin de (giris/cikis) farfield'da asiri uzun
    dortgenler uretmesini onler; boylece aspect ratio ve capraz yaslanma
    kontrol altinda kalir. Hucre sayisi otomatik belirlenir.
    """
    first = max(float(first), 1e-12)
    cap = max(float(cap), first)
    if total <= 0.0:
        return np.zeros(0)
    if cap <= first * (1.0 + 1e-12):
        n = max(8, int(math.ceil(total / cap)))
        return np.full(n, total / n)
    m = int(math.ceil(math.log(cap / first) / math.log(_AXIAL_RATIO)))
    m = max(1, m)
    sizes = first * _AXIAL_RATIO ** np.arange(m, dtype=float)
    sizes[-1] = min(sizes[-1], cap)
    s_geo = float(sizes.sum())
    if s_geo >= total:
        return sizes * (total / s_geo)
    rem = total - s_geo
    n_uni = max(1, int(round(rem / cap)))
    return np.concatenate([sizes, np.full(n_uni, rem / n_uni)])


def _body_axis_nodes(L: float, n_body: int, sharpness: float):
    """Govde eksenel dugumleri (0..L), burun/kuyruk kumelemeli.

    Donus: (x, h_target, m)  m = her uctaki kumeleme hucre sayisi.
    Iki ucta da h0 = h_target * r^-m ile baslar, r oraninda buyur; orta
    bolge h_target ile duzgun. Tum komsu oranlari <= r (1.12).
    """
    if n_body < 4:
        raise ValueError("n_body_cells en az 4 olmali")
    if sharpness <= 1.0e-6:
        h = L / n_body
        return np.linspace(0.0, L, n_body + 1), h, 0

    # Ilk hucre hedefin en fazla ~%15'ine kadar kucultulur (asiri ince
    # hucre / aspect ratio patlamasini onler).
    delta = max(0.15, 1.0 - 0.85 * float(sharpness))
    m = int(math.ceil(math.log(1.0 / delta) / math.log(_AXIAL_RATIO)))
    m = max(0, min(m, (n_body - 4) // 2))
    if m <= 0:
        h = L / n_body
        return np.linspace(0.0, L, n_body + 1), h, 0

    G = (1.0 - _AXIAL_RATIO ** (-m)) / (_AXIAL_RATIO - 1.0)
    h_target = L / (n_body - 2 * m + 2.0 * G)
    h0 = h_target * _AXIAL_RATIO ** (-m)
    nose = h0 * _AXIAL_RATIO ** np.arange(m, dtype=float)
    tail = nose[::-1].copy()
    main = np.full(n_body - 2 * m, h_target)
    cells = np.concatenate([nose, main, tail])
    x = np.concatenate([[0.0], np.cumsum(cells)])
    x[-1] = L
    return x, h_target, m


def _closure_radius(r_prof: np.ndarray, x: np.ndarray, L: float,
                    close_len: float) -> np.ndarray:
    """Kuyruk tabanini kisa, duz bir kuyruk kapagi ile eksene kapatir.

    x > L - close_len bolgesinde r, (L-close_len, r0)'dan (L, 0)'a duz
    bir kiriş ile iner. Duz kiriş boyunca normal sabit kaldigindan kapanis
    hucreleri paralelkenar kalir (keskin 90 derece taban koseleri ve
    duvar-normal isinlarinin kesismesi onlenir).
    """
    if close_len <= 0.0 or close_len >= L:
        return r_prof
    x0 = L - close_len
    r0 = float(np.interp(x0, x, r_prof))
    if r0 <= 0.0:
        return r_prof
    out = r_prof.copy()
    mask = x > x0
    u = (x[mask] - x0) / close_len
    out[mask] = r0 * np.clip(1.0 - u, 0.0, None)
    out[np.isclose(x, L)] = 0.0
    return out


def _decimate_pair(x, y, max_pts: int = _PREVIEW_POINTS):
    """Ayni indekslerle seyreltilmis (x, y) listeleri (UI onizlemesi)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n <= max_pts:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_pts).round().astype(int))
    return ([float(v) for v in x[idx]], [float(v) for v in y[idx]])


def _signed_areas(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Yapili agdaki dortgenlerin isaretli alanlari (vektorize, duz dizi)."""
    p0x, p0y = X[:-1, :-1].ravel(), Y[:-1, :-1].ravel()
    p1x, p1y = X[1:, :-1].ravel(), Y[1:, :-1].ravel()
    p2x, p2y = X[1:, 1:].ravel(), Y[1:, 1:].ravel()
    p3x, p3y = X[:-1, 1:].ravel(), Y[:-1, 1:].ravel()
    # iki ucgen: (p0,p1,p2) + (p0,p2,p3)
    a1 = 0.5 * ((p1x - p0x) * (p2y - p0y) - (p1y - p0y) * (p2x - p0x))
    a2 = 0.5 * ((p2x - p0x) * (p3y - p0y) - (p2y - p0y) * (p3x - p0x))
    return a1 + a2


def _quality(X: np.ndarray, Y: np.ndarray, x_lower: np.ndarray,
             tn: np.ndarray) -> dict:
    """Hucre bazinda kalite metrikleri (vektorize, parcali bellek).

    * ortogonallik: her kosede 90 - |90 - aci|; hucre min'inin global
      min/ortalamasi (0..90, 90 = dik).
    * aspect ratio: hucre en uzun kenari / en kisa kenari.
    * skewness: equiangle skew, max((theta_max-90)/90, (90-theta_min)/90).
    * buyume orani: eksenel dugum araligi ve normal katman araliginin
      komsu-orani (iki yonde de), max.
    """
    x0, y0 = X[:-1, :-1], Y[:-1, :-1]
    x1, y1 = X[1:, :-1], Y[1:, :-1]
    x2, y2 = X[1:, 1:], Y[1:, 1:]
    x3, y3 = X[:-1, 1:], Y[:-1, 1:]

    e01x, e01y = x1 - x0, y1 - y0
    e12x, e12y = x2 - x1, y2 - y1
    e23x, e23y = x3 - x2, y3 - y2
    e30x, e30y = x0 - x3, y0 - y3

    l01 = np.hypot(e01x, e01y)
    l12 = np.hypot(e12x, e12y)
    l23 = np.hypot(e23x, e23y)
    l30 = np.hypot(e30x, e30y)

    # Kose acilari: komsu kenar vektorleri arasinda.
    def _angle(ax, ay, bx, by):
        na = np.maximum(np.hypot(ax, ay), 1e-30)
        nb = np.maximum(np.hypot(bx, by), 1e-30)
        c = np.clip((ax * bx + ay * by) / (na * nb), -1.0, 1.0)
        return np.degrees(np.arccos(c))

    # p0: p0->p3 ve p0->p1; p1: p1->p0 ve p1->p2;
    # p2: p2->p1 ve p2->p3; p3: p3->p2 ve p3->p0
    th0 = _angle(e30x, e30y, e01x, e01y)
    th1 = _angle(-e01x, -e01y, e12x, e12y)
    th2 = _angle(-e12x, -e12y, e23x, e23y)
    th3 = _angle(-e23x, -e23y, e30x, e30y)
    th = np.stack([th0, th1, th2, th3], axis=0)  # (4, ni, nj)

    orth = 90.0 - np.abs(90.0 - th)
    cell_min_orth = orth.min(axis=0)
    cell_max_th = th.max(axis=0)
    cell_min_th = th.min(axis=0)
    skew = np.maximum((cell_max_th - 90.0) / 90.0,
                      (90.0 - cell_min_th) / 90.0)
    skew = np.clip(skew, 0.0, 1.0)

    lmax = np.maximum(np.maximum(l01, l12), np.maximum(l23, l30))
    lmin = np.maximum(np.minimum(np.minimum(l01, l12),
                                 np.minimum(l23, l30)), 1e-30)
    ar = lmax / lmin

    area = np.abs(_signed_areas(X, Y))
    signed = _signed_areas(X, Y)

    dx = np.diff(np.asarray(x_lower, dtype=float))
    dt = np.diff(np.asarray(tn, dtype=float))
    gr_x = 1.0
    if dx.size >= 2:
        pos = np.maximum(dx, 1e-30)
        gr_x = float(max(np.max(pos[1:] / pos[:-1]),
                         np.max(pos[:-1] / pos[1:])))
    gr_t = 1.0
    if dt.size >= 2:
        pos = np.maximum(dt, 1e-30)
        gr_t = float(np.max(pos[1:] / pos[:-1]))

    return {
        "min_orthogonality_deg": float(np.min(cell_min_orth)),
        "mean_orthogonality_deg": float(np.mean(cell_min_orth)),
        "max_aspect_ratio": float(np.max(ar)),
        "max_growth_ratio": float(max(gr_x, gr_t)),
        "max_skewness": float(np.max(skew)),
        "min_cell_area_m2": float(np.min(area)),
        "max_cell_area_m2": float(np.max(area)),
        "_min_signed_area": float(np.min(signed)),
    }


def _y_plus(u_inf: float, L: float, first_layer: float,
            nu: float = DEFAULT_NU) -> dict:
    """Duz levha turbulansli Cf ile y+ tahmini (x = L/2)."""
    u_inf = max(float(u_inf), 1e-12)
    re_length = u_inf * L / nu
    re_x = u_inf * (0.5 * L) / nu
    cf = 0.058 * max(re_x, 1e-12) ** (-0.2)
    u_tau = u_inf * math.sqrt(max(cf, 0.0) / 2.0)
    return {
        "estimate": float(u_tau * first_layer / nu),
        "u_tau_ms": float(u_tau),
        "first_layer_m": float(first_layer),
        "re_length": float(re_length),
        "cf": float(cf),
    }


# --------------------------------------------------------------------- #
#  Ana uretici
# --------------------------------------------------------------------- #
def build_mesh(
    spec,
    u_inf_m_s: float = 1.8,
    local_face_size_m: float | None = None,
    n_body_cells: int | None = None,
    n_normal: int = 70,
    bl_layers: int = 12,
    bl_growth: float = 1.2,
    first_layer_m: float = 4.0e-5,
    edge_sharpness: float = 0.5,
    farfield_L: float = 5.0,
    preview_max_lines: int = 70,
) -> dict:
    """Eksenel-simetrik yapili mesh uretir ve kalite raporunu dondurur.

    Parametreler
    ------------
    spec : dict | DesignSpec
        `openhydro/design/spec.py` ile ayni yapidaki tasarim (L, D_max,
        nose_ratio, tail_ratio, nose_shape, tail_shape, base_radius ...).
    u_inf_m_s : serbest akis hizi (y+ tahmini icin).
    local_face_size_m : govde uzerindeki hedef hucre boyu [m].
    n_body_cells : verilirse local_face_size yerine bu sayi kullanilir.
    n_normal : duvar-normal toplam hucre sayisi.
    bl_layers : sinir tabaka katman sayisi (0 -> BL yok).
    bl_growth : BL geometrik buyume orani (1.0..1.5).
    first_layer_m : ilk katman yuksekligi [m].
    edge_sharpness : burun/kuyruk eksenel kumeleme (0..1).
    farfield_L : giris -farfield_L*L, cikis +2*farfield_L*L, ust +farfield_L*L.
    preview_max_lines : onizleme cizgi butcesi (~70).

    Donus
    -----
    dict: ok, cells, quality, y_plus, preview, warnings, params (+ _X, _Y,
    _quads, _markers; API bunlari disariya vermez).
    """
    # ---------------- girdi dogrulama ----------------
    ds = _as_spec(spec)
    L, D = float(ds.L), float(ds.D_max)
    body = RevolutionBody(ds.body_params())

    u_inf = float(u_inf_m_s)
    if not (0.05 <= u_inf <= 20.0):
        raise ValueError("u_inf_m_s 0.05 - 20 m/s araliginda olmali")

    if n_body_cells is not None:
        n_body = int(n_body_cells)
        if not (MIN_BODY_CELLS <= n_body <= MAX_BODY_CELLS):
            raise ValueError(
                f"n_body_cells {MIN_BODY_CELLS} - {MAX_BODY_CELLS} "
                "araliginda olmali")
        lfs_eff = L / n_body
    else:
        if local_face_size_m is None:
            # Geriye uyumlu varsayilan: ~160 govde hucresi.
            lfs = L / 160.0
        else:
            lfs = float(local_face_size_m)
        if not (MIN_LOCAL_FACE_M <= lfs <= MAX_LOCAL_FACE_M):
            raise ValueError(
                "local_face_size_m 0.5 - 50 mm (0.0005 - 0.05 m) "
                "araliginda olmali")
        n_body = int(round(L / lfs))
        if not (MIN_BODY_CELLS <= n_body <= MAX_BODY_CELLS):
            raise ValueError(
                f"local_face_size_m bu govde icin {MIN_BODY_CELLS} - "
                f"{MAX_BODY_CELLS} hucre uretmeli (hesaplanan: {n_body})")
        lfs_eff = L / n_body

    n_normal = int(n_normal)
    if not (MIN_NORMAL <= n_normal <= MAX_NORMAL):
        raise ValueError(
            f"n_normal {MIN_NORMAL} - {MAX_NORMAL} araliginda olmali")
    bl_layers = int(bl_layers)
    if not (0 <= bl_layers <= MAX_BL_LAYERS):
        raise ValueError(f"bl_layers 0 - {MAX_BL_LAYERS} araliginda olmali")
    bl_growth = float(bl_growth)
    if not (MIN_GROWTH <= bl_growth <= MAX_GROWTH):
        raise ValueError("bl_growth 1.0 - 1.5 araliginda olmali")
    first_layer = float(first_layer_m)
    if not (1.0e-7 <= first_layer <= 1.0e-2):
        raise ValueError("first_layer_m 1e-7 - 1e-2 m araliginda olmali")
    sharpness = float(edge_sharpness)
    if not (0.0 <= sharpness <= 1.0):
        raise ValueError("edge_sharpness 0 - 1 araliginda olmali")
    ff = float(farfield_L)
    if not (1.0 <= ff <= 20.0):
        raise ValueError("farfield_L 1 - 20 araliginda olmali")
    preview_max_lines = int(preview_max_lines)
    if not (4 <= preview_max_lines <= 400):
        raise ValueError("preview_max_lines 4 - 400 araliginda olmali")

    H = ff * L
    x_in = -ff * L
    x_out = 2.0 * ff * L
    if first_layer >= 0.1 * H:
        raise ValueError(
            "first_layer_m toplam alan yuksekligine (farfield_L*L) gore "
            "cok buyuk")

    # ---------------- govde eksenel dagilimi ----------------
    xb, h_target, m_tip = _body_axis_nodes(L, n_body, sharpness)
    r_prof = body.radius(xb)
    r_prof[0] = 0.0
    r_prof = np.maximum(r_prof, 0.0)

    base_r = float(ds.base_radius)
    close_len = 0.0
    if base_r > 0.0:
        close_len = max(2.0 * lfs_eff, 0.5 * base_r, 0.01 * L)
        if ds.tail_ratio > 0.0:
            close_len = min(close_len, 0.5 * ds.tail_ratio * L)
        close_len = min(close_len, 0.2 * L)
    r_prof = _closure_radius(r_prof, xb, L, close_len)
    r_prof[0] = 0.0
    r_prof[-1] = 0.0

    # ---------------- eksen bolgeleri ----------------
    h_nose = float(xb[1] - xb[0])
    h_tail = float(xb[-1] - xb[-2])
    d_front = 0.0 - x_in
    d_rear = x_out - L
    # Farfield'da eksenel hucre ust siniri: ortalama normal hucrenin
    # yarisini gecmesin (asiri AR / capraz yaslanmayi onler).
    axis_cap = max(2.0 * lfs_eff, 0.5 * H / max(n_normal, 1))
    front = _axis_sizes(max(h_nose, 1e-12), d_front, axis_cap)
    rear = _axis_sizes(max(h_tail, 1e-12), d_rear, axis_cap)
    # x_in .. 0 (0 dahil) ve L .. x_out; hucre boylari uca dogru kuculur.
    x_front = np.concatenate([(-np.cumsum(front))[::-1], [0.0]])
    x_rear = L + np.concatenate([[0.0], np.cumsum(rear)])

    x_lower = np.concatenate([x_front[:-1], xb, x_rear[1:]])
    y_lower = np.concatenate([np.zeros(x_front.size - 1), r_prof,
                              np.zeros(x_rear.size - 1)])
    n_lower = x_lower.size
    i0 = x_front.size - 1                  # burun dugumu (x=0)
    i1 = i0 + n_body                       # kuyruk dugumu (x=L)

    # ---------------- normal (duvar-disi) dagilim ----------------
    n_bl = min(int(bl_layers), max(0, n_normal - 3))
    if bl_layers > 0 and n_bl < bl_layers:
        bl_truncated = True
    else:
        bl_truncated = False

    bl_heights = (first_layer * bl_growth ** np.arange(n_bl, dtype=float)
                  if n_bl > 0 else np.zeros(0))
    if n_bl > 0 and bl_heights.sum() > _MAX_BL_FRACTION * H:
        acc, keep = 0.0, 0
        for h in bl_heights:
            if acc + h > _MAX_BL_FRACTION * H:
                break
            acc += h
            keep += 1
        keep = max(1, min(keep, n_bl))
        bl_heights = bl_heights[:keep]
        n_bl = keep
        bl_truncated = True
    delta_bl = float(bl_heights.sum()) if n_bl > 0 else 0.0
    if delta_bl >= H:
        raise ValueError(
            "Sinir tabaka toplam kalinligi alan yuksekligini asti; "
            "first_layer_m / bl_layers / bl_growth kucultun")

    n_field = n_normal - n_bl
    if n_field < 1:
        raise ValueError("n_normal bl_layers'a gore cok kucuk")

    if n_bl > 0:
        first_field = float(bl_heights[-1]) * bl_growth
        field_sizes = _graded_sizes(first_field, n_field, H - delta_bl)
        cell_h = np.concatenate([bl_heights, field_sizes])
    else:
        cell_h = _graded_sizes(first_layer, n_normal, H)
    cell_h = np.maximum(cell_h, 1e-12)
    tn = np.concatenate([[0.0], np.cumsum(cell_h)])
    tn *= H / tn[-1]                       # yuvarlama birikimini kapat
    tn[-1] = H

    # ---------------- normaller (duvar dik yonu) ----------------
    P = np.stack([x_lower, y_lower], axis=1)
    tang = np.empty_like(P)
    tang[1:-1] = P[2:] - P[:-2]
    tang[0] = P[1] - P[0]
    tang[-1] = P[-1] - P[-2]
    tang[i0] = P[i0 + 1] - P[i0]           # burun: govde kirişi
    tang[i1] = P[i1] - P[i1 - 1]           # kuyruk: govde kirişi
    # Eksen bolgelerinde normal daima +r yonunde.
    tang[:i0] = np.array([1.0, 0.0])
    tang[i1 + 1:] = np.array([1.0, 0.0])
    tlen = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-30)
    n_hat = np.stack([-tang[:, 1] / tlen, tang[:, 0] / tlen], axis=1)
    # n_r negatif olamaz (govde disina dogru).
    n_hat[:, 1] = np.maximum(n_hat[:, 1], 0.0)
    nl = np.maximum(np.hypot(n_hat[:, 0], n_hat[:, 1]), 1e-30)
    n_hat /= nl[:, None]

    Pnorm = P[:, None, :] + tn[None, :, None] * n_hat[:, None, :]

    # ---------------- TFI / Coons ----------------
    # Ust sinir x dagilimi: alt siniri buyuk olcude takip eder. Saf kopya
    # (frac=0) izgara cizgilerini dikey tutar -> burun/kuyrukta s-edge ile
    # j-edge arasindaki aci korunur; kucuk bir duzgun pay farfield'da
    # asiri seyrelmeyi onler.
    xt = ((1.0 - _TOP_UNIFORM_FRAC) * x_lower
          + _TOP_UNIFORM_FRAC * np.linspace(x_in, x_out, n_lower))

    h = (tn / H)[None, :]
    X = (1.0 - h) * x_lower[:, None] + h * xt[:, None]
    Y = tn[None, :] + (1.0 - h) * y_lower[:, None]

    # ---------------- BL normal harmani (katlanma guvenli) --------
    def _assemble(strength: float):
        if n_bl <= 0 or delta_bl <= 0.0 or strength <= 0.0:
            return X.copy(), Y.copy()
        u = tn / delta_bl
        omega = np.exp(-(u / _NORMAL_BLEND_SCALE) ** 2) * float(strength)
        # Eksene dik (burun/kuyruk) yuzeylerde normal yurutmeyi kapat.
        steep = np.clip(
            (np.abs(n_hat[:, 0]) - _STEEP_NX_LO)
            / (_STEEP_NX_HI - _STEEP_NX_LO), 0.0, 1.0)
        w_node = 1.0 - steep * steep * (3.0 - 2.0 * steep)
        om = omega[None, :] * w_node[:, None]
        xx = X + om * (Pnorm[:, :, 0] - X)
        yy = Y + om * (Pnorm[:, :, 1] - Y)
        yy = np.maximum(yy, 0.0)
        return xx, yy

    fold_note = None
    Xf, Yf = _assemble(1.0)
    signed = _signed_areas(Xf, Yf)
    if float(np.min(signed)) <= 0.0:
        for strength in (0.5, 0.25, 0.0):
            Xf, Yf = _assemble(strength)
            signed = _signed_areas(Xf, Yf)
            if float(np.min(signed)) > 0.0:
                fold_note = (
                    "Duvar-normal harman katlanmayi onlemek icin "
                    f"%{int(100 * strength)} gucunde uygulandi.")
                break
    if float(np.min(signed)) <= 0.0:
        raise ValueError(
            "Mesh katlandi (negatif hucre alani); parametreleri "
            "kucultun (edge_sharpness / bl_growth / n_normal)")

    X, Y = Xf, Yf
    total_cells = (n_lower - 1) * (tn.size - 1)
    if total_cells > MAX_TOTAL_CELLS:
        raise ValueError(
            f"Mesh cok buyuk ({total_cells} hucre > {MAX_TOTAL_CELLS}); "
            "local_face_size_m buyutun veya n_normal kucultun")

    # ---------------- kalite ----------------
    q = _quality(X, Y, x_lower, tn)
    signed_min = q.pop("_min_signed_area")
    if signed_min <= 0.0:
        raise ValueError("Mesh katlandi (negatif hucre alani)")

    # ---------------- y+ ----------------
    yp = _y_plus(u_inf, L, float(cell_h[0]))

    # ---------------- hucre sayilari ----------------
    # Radyal dilim: duvara komsu ilk katman (body), BL'nin kalan
    # katmanlari (bl), dis alan + eksen bloklari (field).
    body_cells = n_body
    bl_cells = n_body * max(0, n_bl - 1)
    field_cells = total_cells - body_cells - bl_cells
    cells = {
        "total": int(total_cells),
        "body": int(body_cells),
        "bl": int(bl_cells),
        "field": int(max(0, field_cells)),
    }

    # ---------------- onizleme ----------------
    pmax = max(4, preview_max_lines)
    # Once normal (dikey) cizgiler: burun/kuyruk dahil; sonra kalan butce
    # eksenel (yatay) cizgilere verilir. Toplam <= pmax.
    n_n_target = max(2, int(round(0.40 * pmax)))
    base = np.linspace(0, n_lower - 1,
                       max(2, n_n_target - 2)).round().astype(int)
    iis = np.unique(np.concatenate([base, [i0, i1]]))
    n_s = max(2, pmax - iis.size)
    js = np.unique(np.linspace(0, tn.size - 1, n_s).round().astype(int))

    x_lines, r_lines = [], []
    for j in js:
        xx, rr = _decimate_pair(X[:, j], Y[:, j])
        x_lines.append(xx)
        r_lines.append(rr)
    for i in iis:
        xx, rr = _decimate_pair(X[i, :], Y[i, :])
        x_lines.append(xx)
        r_lines.append(rr)

    bl_x, bl_r = [], []
    if n_bl > 0:
        bi = np.unique(np.linspace(i0, i1, 5).round().astype(int))
        jmax = min(tn.size - 1, max(2, n_bl))
        for i in bi:
            xx, rr = _decimate_pair(X[i, :jmax + 1], Y[i, :jmax + 1],
                                    max_pts=_PREVIEW_POINTS)
            bl_x.append(xx)
            bl_r.append(rr)

    # Govde profili (fiziksel, kuyruk kapagi olmadan).
    xb_prof = np.linspace(0.0, L, 121)
    rb_prof = body.radius(xb_prof)
    rb_prof[0] = 0.0
    rb_prof[-1] = base_r

    # ---------------- uyarilar ----------------
    warnings: list[str] = []
    if yp["estimate"] > 5.0:
        warnings.append(
            f"Duvar cozunurlugu kaba (y+ ~ {yp['estimate']:.1f} > 5); "
            f"ilk katman {cell_h[0]:.3g} m, hedef y+<=1 icin "
            f"~{cell_h[0] / max(yp['estimate'], 1e-12):.3g} m kullanin.")
    if q["min_orthogonality_deg"] < 20.0:
        warnings.append(
            f"Minimum ortogonallik {q['min_orthogonality_deg']:.1f} < 20 "
            "derece; burun/kuyruk kapanisinda hucreler carpik.")
    if q["max_aspect_ratio"] > 2000.0:
        warnings.append(
            f"Maksimum aspect ratio {q['max_aspect_ratio']:.0f} > 2000; "
            "ilk katman inceligi veya eksenel dagilim kontrol edilmeli.")
    if q["max_growth_ratio"] > 1.3:
        warnings.append(
            f"Maksimum buyume orani {q['max_growth_ratio']:.3f} > 1.3; "
            "BL/farfield gecisini yumusatin (bl_growth veya n_normal).")
    if bl_truncated:
        warnings.append(
            f"Istenen {bl_layers} BL katmani {n_bl} kata indirildi "
            "(toplam BL kalinligi alan yuksekliginin %30'unu asiyordu).")
    if close_len > 0.0:
        warnings.append(
            f"Taban, tek blok yapili ag icin {close_len:.3g} m'lik kisa "
            "bir kuyruk kapagi ile eksene kapatildi; taban suruklemesi "
            "panel cozucude ayri modellenir.")
    if fold_note:
        warnings.append(fold_note)

    params_eff = {
        "L_m": L,
        "D_max_m": D,
        "u_inf_m_s": u_inf,
        "local_face_size_m": float(local_face_size_m)
        if local_face_size_m is not None else float(lfs_eff),
        "local_face_size_effective_m": float(lfs_eff),
        "n_body_cells": int(n_body),
        "n_axial": int(n_lower - 1),
        "n_normal_cells": int(n_normal),
        "n_normal": int(tn.size - 1),
        "bl_layers": int(bl_layers),
        "bl_layers_effective": int(n_bl),
        "bl_growth": float(bl_growth),
        "first_layer_m": float(cell_h[0]),
        "edge_sharpness": float(sharpness),
        "farfield_L": float(ff),
        "height_m": float(H),
        "inlet_x_m": float(x_in),
        "outlet_x_m": float(x_out),
        "tail_closure_m": float(close_len),
        "bl_thickness_m": float(delta_bl),
        "tip_cluster_cells": int(m_tip),
    }

    out = {
        "ok": True,
        "cells": cells,
        "quality": {
            "min_orthogonality_deg": q["min_orthogonality_deg"],
            "mean_orthogonality_deg": q["mean_orthogonality_deg"],
            "max_aspect_ratio": q["max_aspect_ratio"],
            "max_growth_ratio": q["max_growth_ratio"],
            "max_skewness": q["max_skewness"],
            "min_cell_area_m2": q["min_cell_area_m2"],
            "max_cell_area_m2": q["max_cell_area_m2"],
        },
        "y_plus": {
            "estimate": yp["estimate"],
            "u_tau_ms": yp["u_tau_ms"],
            "first_layer_m": yp["first_layer_m"],
            "re_length": yp["re_length"],
        },
        "preview": {
            "x_lines": x_lines,
            "r_lines": r_lines,
            "bl_x_lines": bl_x,
            "bl_r_lines": bl_r,
            "body": {"x_m": [float(v) for v in xb_prof],
                     "r_m": [float(v) for v in rb_prof]},
        },
        "warnings": warnings,
        "params": {"effective": params_eff},
        # ozel (API disariya vermez)
        "_X": X,
        "_Y": Y,
    }

    # Dortgenler (SU2 icin; yapili indeksleme)
    ni, nj = X.shape
    ii = np.arange(ni - 1)[:, None]
    jj = np.arange(nj - 1)[None, :]
    a = (ii * nj + jj).ravel()
    b = ((ii + 1) * nj + jj).ravel()
    c = ((ii + 1) * nj + jj + 1).ravel()
    d = (ii * nj + jj + 1).ravel()
    out["_quads"] = np.stack([a, b, c, d], axis=1)
    out["_markers"] = {
        "wall": [(int(i * nj), int((i + 1) * nj))
                 for i in range(i0, i1)],
        "axis": [(int(i * nj), int((i + 1) * nj))
                 for i in range(0, i0)]
        + [(int(i * nj), int((i + 1) * nj))
           for i in range(i1, ni - 1)],
        "inlet": [(int(j), int(j + 1)) for j in range(nj - 1)],
        "outlet": [(int((ni - 1) * nj + j), int((ni - 1) * nj + j + 1))
                   for j in range(nj - 1)],
        "farfield": [(int(i * nj + (nj - 1)), int((i + 1) * nj + (nj - 1)))
                     for i in range(ni - 1)],
    }
    return out


# --------------------------------------------------------------------- #
#  SU2 ASCII v2
# --------------------------------------------------------------------- #
def to_su2_text(mesh, Y=None, quads=None, markers=None) -> str:
    """SU2 ASCII v2 metni (mevcut `su2/mesh_tfi.write_su2` bicimi).

    Kullanim:
        to_su2_text(mesh_dict)                  # build_mesh ciktisi
        to_su2_text(X, Y, quads, markers)       # acik diziler
    """
    if isinstance(mesh, dict):
        X = mesh.get("_X", mesh.get("X"))
        Yv = mesh.get("_Y", mesh.get("Y"))
        quads = mesh.get("_quads", mesh.get("quads"))
        markers = mesh.get("_markers", mesh.get("markers"))
        if X is None or Yv is None or quads is None or markers is None:
            raise ValueError("to_su2_text: mesh sozlugunde _X/_Y/_quads/"
                             "_markers eksik")
    else:
        X, Yv = mesh, Y
        if Yv is None or quads is None or markers is None:
            raise ValueError("to_su2_text: X, Y, quads, markers gerekli")

    X = np.asarray(X, dtype=float)
    Yv = np.asarray(Yv, dtype=float)
    Q = np.asarray(quads, dtype=np.int64)
    npoin = int(X.size)
    xs, ys = X.ravel(), Yv.ravel()
    lines = ["NDIME= 2", f"NELEM= {int(Q.shape[0])}"]
    lines.extend(f"9 {int(a)} {int(b)} {int(c)} {int(d)}"
                 for a, b, c, d in Q)
    lines.append(f"NPOIN= {npoin}")
    lines.extend(f"{xs[i]:.12e} {ys[i]:.12e} {i}" for i in range(npoin))
    lines.append(f"NMARK= {len(markers)}")
    for name, edges in markers.items():
        lines.append(f"MARKER_TAG= {name}")
        lines.append(f"MARKER_ELEMS= {len(edges)}")
        lines.extend(f"3 {int(a)} {int(b)}" for a, b in edges)
    return "\n".join(lines) + "\n"
