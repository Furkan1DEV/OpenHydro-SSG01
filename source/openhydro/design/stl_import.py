"""Disaridan STL importu: ayrıştırma + esdeger donel govde uyumu.

Harici CAD'den alinan bir STL dosyasini OpenHydro govdesi olarak kullanma
akisi. STL, parametrik govde ailesinin (superelips donel profil) disinda
oldugu icin oncelikle governun en iyi eslesen DONEL esdegeri bulunur:

1) parse_stl      : binary/ASCII STL -> (vertices, triangles)
2) orient_along_x : en uzun bbox kenari govde ekseni (+x burundan kuyruga),
                    burun = keskin uc; gerekirse 180 derece dondurme
3) mesh_stats     : hacim (iraksama), islatlan alan, dis kutu, CB, kapalilik
4) radius_profile : ornekli r(x) profili (tepe + kenar-orta noktalari)
5) fit_equivalent : scipy least_squares ile BodyParams uyumu + sapma raporu

Boylece hidrostatik, eklenik kukle, surukleme, simulasyon ve vekil model
AYNI cekirdek fonksiyonlar uzerinden calisir; yaklasiklik "fit" olcumleri
(hacim/cap/profil sapmasi) ile raporlanir ve arayuzde goruntulenir.
Birim: STL metre disinda olabilir; L araliga girmiyorsa 0.1/0.01/0.001
olcekleri denenir (scale_f raporlanir).
"""
from __future__ import annotations

import struct

import numpy as np

from .mesh import signed_volume

MAX_STL_BYTES = 64 * 1024 * 1024


# --------------------------------------------------------------------------- #
#  Ayrıştırma
# --------------------------------------------------------------------------- #
def parse_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """STL baytlarini (vertices (N,3), triangles (M,3)) cozumer.

    Binary: 80 bayt baslik + uint32 ucgen sayisi + 50 bayt/ucgen.
    ASCII : 'solid ... facet normal ... vertex ... endfacet' metni.
    Ikisinde de tepe noktalari ucgen basina tekrar eder (kaynak bicimi);
    birlestirme isteyen fonksiyonlar kendi _weld'ini cagirir.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("STL verisi bayt olmali")
    data = bytes(data)
    if len(data) < 84:
        raise ValueError("STL dosyasi cok kucuk (84 bayt altinda)")
    n = struct.unpack("<I", data[80:84])[0]
    if n > 0 and 84 + 50 * n <= len(data) and not data[:5].lower() == b"solid":
        return _parse_binary(data, n)
    if data.lstrip()[:5].lower() == b"solid":
        try:
            return _parse_ascii(data)
        except ValueError:
            # 'solid' ile baslayan binary dosyalar var; binary'yi dene
            if n > 0 and 84 + 50 * n <= len(data):
                return _parse_binary(data, n)
            raise
    if n > 0 and 84 + 50 * n <= len(data):
        return _parse_binary(data, n)
    raise ValueError("STL bicimi taninamadi (binary/ASCII degil)")


def _parse_binary(data: bytes, n: int) -> tuple[np.ndarray, np.ndarray]:
    rec = np.frombuffer(
        data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                              ("a", "<u2")]), count=n, offset=84)
    verts = rec["v"].reshape(-1, 3).astype(float)
    tris = np.arange(3 * n, dtype=np.int64).reshape(-1, 3)
    return verts, tris


def _parse_ascii(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    text = data.decode("utf-8", "replace")
    tokens = text.split()
    coords: list[float] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "vertex" and i + 3 < len(tokens):
            try:
                coords.extend(float(tokens[i + j]) for j in (1, 2, 3))
            except ValueError as exc:
                raise ValueError("ASCII STL'de gecersiz vertex sayisi") from exc
            i += 4
        else:
            i += 1
    if len(coords) < 9 or len(coords) % 9 != 0:
        raise ValueError("ASCII STL'de tam ucgen bulunamadi")
    verts = np.asarray(coords, dtype=float).reshape(-1, 3)
    tris = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    return verts, tris


def _weld(verts: np.ndarray, tris: np.ndarray,
          tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Yaklasik ayni noktalari birlestirir (kenar-kapalilik kontrolu icin)."""
    key = np.round(verts / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True,
                              return_inverse=True)
    new_verts = verts[first]
    return new_verts, inv[tris].astype(np.int64)


# --------------------------------------------------------------------------- #
#  Istatistik + oryantasyon
# --------------------------------------------------------------------------- #
def mesh_stats(verts: np.ndarray, tris: np.ndarray) -> dict:
    """Hacim, islatlan alan, dis kutu, hacim merkezi, kapalilik.

    Hacim iraksama teoremiyle; ters (ic-e) normallerde isaret duzeltilir
    (flipped_normals raporlanir). Kapalilik, tolere edilebilir yakinlikta
    birlestirilmis tepe noktalarinda her kenarin tam 2 ucgen paylasmasidir.
    """
    corners = verts[tris]
    v0, v1, v2 = corners[:, 0], corners[:, 1], corners[:, 2]
    vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    volume = float(vol6.sum() / 6.0)
    flipped = volume < 0.0
    volume = abs(volume)
    e1, e2 = v1 - v0, v2 - v0
    area = 0.5 * float(np.linalg.norm(np.cross(e1, e2), axis=1).sum())
    tet_c = (v0 + v1 + v2) / 4.0
    w = np.abs(vol6) / 6.0
    centroid = (tet_c * w[:, None]).sum(axis=0) / max(w.sum(), 1e-30)
    mn, mx = verts.min(axis=0), verts.max(axis=0)
    extent = mx - mn
    scale = float(extent.max())
    tol = max(scale * 1e-6, 1e-12)
    wv, wt = _weld(verts, tris, tol)
    edges = np.sort(np.stack(
        [wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]]).reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    closed = bool(np.all(counts == 2))
    return {
        "n_triangles": int(len(tris)),
        "volume_m3": volume,
        "wetted_area_m2": area,
        "bbox_m": [float(e) for e in extent],
        "centroid_m": [float(c) for c in centroid],
        "closed": closed,
        "flipped_normals": flipped,
    }


def orient_along_x(verts: np.ndarray, tris: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, dict]:
    """En uzun dis-kutu kenarini +x'e hizalar; burun (x ~ 0) = ince uc.

    Burun yonu: iki uc duzlemdeki MAKS yaricap karsilastirilir; sifira
    daralan uc burundur, duz taban (kuyruk: r = base_radius diski) kuyruk
    kalir; gerekirse govde 180 derece dondurulur (U-donusu:
    (x,y,z) -> (L-x,-y,-z); normal yonleri korunur). Donusum geri
    dondurulebilir: p' = (p - center) @ R.T + t.
    """
    mn, mx = verts.min(axis=0), verts.max(axis=0)
    center = (mn + mx) / 2.0
    extent = mx - mn
    axis = int(np.argmax(extent))
    others = [j for j in range(3) if j != axis]
    m = np.zeros((3, 3))
    m[0, axis] = 1.0
    m[1, others[0]] = 1.0
    m[2, others[1]] = 1.0
    length = float(extent[axis])
    v = (verts - center) @ m.T                    # x: [−L/2, +L/2]
    # Burun = sifira daralan uc, kuyruk tabani = duz disk (r = base_radius).
    # Uc duzlemlerdeki MAKS yaricap karsilastirilir; %10 dilim ORTALAMASI
    # yaniltir (torpidoda uzun ogiv burnun ORTALAMASINI buyuk tutarken
    # kuyruk konisi ortalamayi kucuk tutar -> duz dosya yanlis cevrilir).
    # Dilim, iki uc da yakalanana dek genisletilir; yon belirsizse donme yok.
    r = np.sqrt(v[:, 1] ** 2 + v[:, 2] ** 2)
    half = length / 2.0
    r_lo = r_hi = 0.0
    for frac in (0.0025, 0.005, 0.01):
        gap = frac * length
        lo = v[:, 0] <= -half + gap
        hi = v[:, 0] >= half - gap
        if np.any(lo) and np.any(hi):
            r_lo = float(r[lo].max())
            r_hi = float(r[hi].max())
            break
    flipped = bool(r_hi < 0.9 * r_lo)
    f = np.diag([-1.0, 1.0, -1.0]) if flipped else np.eye(3)
    rot = f @ m                                   # toplam donme (det=+1)
    v = (verts - center) @ rot.T
    v[:, 0] += length / 2.0                       # x: [0, L]
    tris_out = tris[:, ::-1].copy() if flipped else tris.copy()
    # tersinusum (sutun vektor): p' = offset + scale_f * R @ (p - center)
    meta = {"axis": axis, "flipped": flipped, "length_m": length,
            "matrix": [float(x) for x in rot.ravel()],
            "offset": [float(length / 2.0), 0.0, 0.0],
            "center": [float(c) for c in center]}
    return v, tris_out, meta


def radius_profile(verts: np.ndarray, tris: np.ndarray,
                   n_stations: int = 61) -> tuple[np.ndarray, np.ndarray]:
    """Eksen boyunca ornekli r(x): tepe + kenar-orta noktalarindan max.

    Yalnizca tepe noktalari kaba mesh'te kesitleri kacirabilir; her ucgenin
    3 kenarina birer orta nokta eklenerek profil doygunlastirilir.
    """
    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    mids = np.vstack([(v0 + v1) / 2.0, (v1 + v2) / 2.0, (v2 + v0) / 2.0])
    pts = np.vstack([verts, mids])
    x = pts[:, 0]
    rad = np.sqrt(pts[:, 1] ** 2 + pts[:, 2] ** 2)
    length = float(x.max() - x.min())
    stations = np.linspace(x.min(), x.max(), int(n_stations))
    dx = length / max(int(n_stations) - 1, 1)
    r = np.zeros(len(stations))
    for i, xs in enumerate(stations):
        mask = np.abs(x - xs) <= dx
        if not np.any(mask):
            j = int(np.argmin(np.abs(x - xs)))
            mask = np.zeros(len(x), dtype=bool)
            mask[j] = True
        r[i] = float(rad[mask].max())
    return stations - float(x.min()), r


# --------------------------------------------------------------------------- #
#  Esdeger donel govde uyumu
# --------------------------------------------------------------------------- #
def fit_equivalent_body(x: np.ndarray, r_meas: np.ndarray,
                        volume_meas: float) -> dict:
    """Olculen r(x) + hacme gore en iyi BodyParams (scipy least_squares).

    Amaç fonksiyonu: r sapmasi (rmax'ye gore normalize) + 3x agirlikli hacim
    sapmasi + nr+tr<=0.98 yumusak ceza. Iki baslangic (kuyruk ucu acik/kapali)
    denenir, daha iyi uyum secer. Donen sapmalar yaklasikligin sirasiyla
    raporlanir; govde ailesi her sekli temsil edemez (r_rms_rel buyukse
    dis geometri cok farkli demektir).
    """
    from scipy.optimize import least_squares

    from ..core.geometry import BodyParams, RevolutionBody

    rmax = float(np.max(r_meas))
    if not np.isfinite(rmax):
        raise ValueError("STL profilinde gecersiz deger (NaN/Inf tepe noktasi)")
    if rmax <= 0.0:
        raise ValueError("STL profilinde sifir yaricap (cizgi geometri?)")
    length = float(x[-1] - x[0])
    if length <= 0.0:
        raise ValueError("govde ekseni boyu sifir")

    def _clip_params(d_max: float, nr: float, tr: float,
                     ns: float, ts: float, br: float) -> BodyParams:
        tr_c = float(np.clip(tr, 0.02, 0.90))
        nr_c = float(np.clip(nr, 0.02, 0.98 - tr_c))
        d_c = float(np.clip(d_max, 1.05 * rmax, 4.0 * rmax))
        br_c = float(np.clip(br, 0.0, 0.95 * d_c / 2.0))
        return BodyParams(L=length, D_max=d_c, nose_ratio=nr_c,
                          tail_ratio=tr_c,
                          nose_shape=float(np.clip(ns, 1.0, 6.0)),
                          tail_shape=float(np.clip(ts, 1.0, 6.0)),
                          base_radius=br_c)

    def residuals(p: np.ndarray) -> np.ndarray:
        params = _clip_params(*p)
        body = RevolutionBody(params, n_points=401)
        r_mod = np.asarray(body.radius(x), dtype=float)
        vol = float(body.properties().volume_m3)
        pen = max(0.0, params.nose_ratio + params.tail_ratio - 0.98) * 10.0
        return np.concatenate([
            (r_mod - r_meas) / rmax,
            [3.0 * (vol - volume_meas) / max(volume_meas, 1e-30)],
            [pen],
        ])

    x_max = float(x[int(np.argmax(r_meas))])
    guess_mid = np.array([2.0 * rmax * 1.02, x_max / length, 0.25,
                          2.0, 1.0, 0.0])
    guess_blunt = np.array([2.0 * rmax * 1.05, 0.3, 0.3,
                            2.0, 2.0, 0.5 * rmax])
    lower = np.array([rmax, 0.02, 0.02, 1.0, 1.0, 0.0])
    upper = np.array([4.0 * rmax, 0.90, 0.90, 6.0, 6.0, 0.95 * rmax])
    best = None
    last_err: Exception | None = None
    for x0 in (guess_mid, guess_blunt):
        try:
            res = least_squares(residuals, np.clip(x0, lower, upper),
                                bounds=(lower, upper), method="trf")
        except Exception as exc:  # tekil/kararsiz problem: digerini dene
            last_err = exc
            continue
        if not (np.all(np.isfinite(res.x)) and np.isfinite(res.cost)):
            last_err = ValueError("sonlu olmayan uyum sonucu")
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        raise ValueError(
            "esdeger govde uyumu yakinsamadi (STL profili bu govde ailesine "
            f"uyarlanamadi): {last_err}")
    params = _clip_params(*best.x)
    body = RevolutionBody(params, n_points=2001)
    geo = body.properties()
    r_mod = np.asarray(body.radius(x), dtype=float)
    return {
        "geometry": {
            "L": float(params.L),
            "D_max": float(params.D_max),
            "nose_ratio": float(params.nose_ratio),
            "tail_ratio": float(params.tail_ratio),
            "nose_shape": float(params.nose_shape),
            "tail_shape": float(params.tail_shape),
            "base_radius": float(params.base_radius),
        },
        "fit": {
            "volume_err_pct": float(
                100.0 * (geo.volume_m3 - volume_meas)
                / max(volume_meas, 1e-30)),
            "r_rms_rel": float(
                np.sqrt(np.mean((r_mod - r_meas) ** 2)) / rmax),
            "diameter_err_pct": float(
                100.0 * (params.D_max - 2.0 * rmax) / (2.0 * rmax)),
        },
    }


# --------------------------------------------------------------------------- #
#  Uç akis
# --------------------------------------------------------------------------- #
def import_stl(data: bytes, n_stations: int = 61,
               scale_f: float | None = None) -> dict:
    """STL -> istatistik + esdeger donel govde + profil (arayuz akisi).

    scale_f None ise birim aranir: aday carpanlar mm-once sirayla
    (0.001, 0.01, 0.1, 1.0) denenir ve once tasarim zarfina
    ([0.30, 2.00] m = arayuz L sinirlari), yoksa genis kabule
    ([0.15, 3] m) giren ilk carpan secilir (CAD'ler mm cinsinden disa
    aktarir). Sonuc 'scale_f' anahtariyla raporlanir; arayuz ayni
    carpani goruntuleme icin kullanir.
    """
    n_stations = int(np.clip(n_stations, 21, 201))
    verts, tris = parse_stl(data)
    if len(tris) < 4:
        raise ValueError("STL'de yeterli ucgen yok (en az 4)")
    verts, tris, orient = orient_along_x(verts, tris)
    stats = mesh_stats(verts, tris)
    if stats["volume_m3"] <= 1e-12:
        raise ValueError("STL kapali bir govde degil (hacim ~ 0)")
    length0 = stats["bbox_m"][0]
    if scale_f is None:
        # Birim secimi: adaylar mm-once (0.001, 0.01, 0.1, 1.0) sirayla
        # denenir; ONCE tasarim zarfina ([0.30, 2.00] m = UI L sinirlari),
        # yoksa genis kabule ([0.15, 3] m) giren ilk carpan alinir.
        # (a) mm CAD kucuk govdeleri (L ~ 0.2-0.3 m, ham 200-300) eskiden
        # 0.01 ile 2-3 m'ye sisiyordu; mm-once sira 0.001'i secer.
        # (b) metre ihraclari (L <= 2 m) zarf taramasinda 1.0 ile cozulur.
        # Kalan belirsizlik: ham L0 zarfin disinda (mm L<0.2 / m L>2) ise
        # mm varsayilir (egemen CAD birimi); rapor 'scale_f' ile saydamdir.
        for lo, hi in ((0.30, 2.00), (0.15, 3.00)):
            for cand in (0.001, 0.01, 0.1, 1.0):
                if lo <= length0 * cand <= hi:
                    scale_f = cand
                    break
            if scale_f is not None:
                break
        if scale_f is None:
            raise ValueError(
                f"govde boyu (L={length0:.3g}) tasarisin disinda "
                "(0.15-3 m); birim metre mi?")
    verts = verts * scale_f
    stats = mesh_stats(verts, tris)
    orient["length_m"] = float(orient["length_m"] * scale_f)
    orient["offset"] = [orient["offset"][0] * scale_f, 0.0, 0.0]
    orient["center"] = [c * scale_f for c in orient["center"]]

    x, r = radius_profile(verts, tris, n_stations)
    fitted = fit_equivalent_body(x, r, stats["volume_m3"])
    d_max = fitted["geometry"]["D_max"]
    if not (0.03 <= d_max <= 0.50):
        raise ValueError(
            f"esdeger cap (D={d_max:.3g} m) tasarim araligi disinda "
            "(0.03-0.50 m)")
    return {
        "stats": stats,
        "geometry": fitted["geometry"],
        "fit": fitted["fit"],
        "profile": {"x": [float(v) for v in x],
                    "r": [float(v) for v in r]},
        "transform": {"matrix": orient["matrix"], "offset": orient["offset"],
                      "center": orient["center"],
                      "axis": orient["axis"], "flipped": orient["flipped"]},
        "scale_f": float(scale_f),
    }
