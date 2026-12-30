"""Revolüsyon gövdesi üçgen ağı (mesh) üretimi ve hacim kontrolü.

Gövde ekseni x (0 = burun, L = kuyruk); kesit düzlemleri y-z (NED:
y sancak, z aşağı). Yüzey, profil istasyonlarına yerleştirilen halkalar
ve bunları birleştiren dörtgenlerin (ikişer üçgen) birleşimidir.
Uçlar (burun/kuyruk) merkez nokta yelpazesiyle kapatılır.

Sözleşmeler:
- Dışa doğru sarmal (CCW, sağ el): işaretli hacim pozitiftir.
- Hacim, ıraksama teoremi ile kontrol edilir: testlerde gövde
  geometri hacmiyle karşılaştırılır (mesh çözümlemesi).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..core.geometry import RevolutionBody
from ..core.hydrodynamics import Fin

if TYPE_CHECKING:
    from .spec import DesignSpec


def body_mesh(
    body: RevolutionBody,
    n_axial: int = 120,
    n_circum: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Gövde yüzey üçgen ağını döndürür: (vertices (Nv,3), tris (Nt,3)).

    n_axial: eksenel istasyon sayısı (>= 12); n_circum: çevresel dilim
    sayısı (>= 8). Profil, gövde.radius() ile n_axial noktadan yeniden
    örneklenir (2001 noktalık Simpson profili yerine hafif mesh).
    """
    if n_axial < 12:
        raise ValueError("n_axial >= 12 olmali")
    if n_circum < 8:
        raise ValueError("n_circum >= 8 olmali")

    x = np.linspace(0.0, body.params.L, n_axial)
    r = body.radius(x)
    theta = np.linspace(0.0, 2.0 * np.pi, n_circum, endpoint=False)

    # Halka tepe noktalari: satir = eksenel istasyon, sutun = acisal dilim
    ys = np.outer(r, np.cos(theta))          # (n_axial, n_circum)
    zs = np.outer(r, np.sin(theta))
    verts = np.column_stack([
        np.repeat(x, n_circum),
        ys.ravel(),
        zs.ravel(),
    ])

    # Kapatma merkezleri: burun (x=0) ve kuyruk (x=L)
    cap_nose = len(verts)
    verts = np.vstack([verts, [0.0, 0.0, 0.0]])
    cap_tail = len(verts)
    verts = np.vstack([verts, [body.params.L, 0.0, 0.0]])

    tris: list[tuple[int, int, int]] = []
    for i in range(n_axial - 1):
        for j in range(n_circum):
            jn = (j + 1) % n_circum
            a = i * n_circum + j
            b = i * n_circum + jn
            c = (i + 1) * n_circum + jn
            d = (i + 1) * n_circum + j
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Uc yelpazeleri (disari dogru sarmal); ucu sivir olan (r = 0) uc
    # yelpazesiz kapanir (dejenere tepe ucgenleri asagida elelenir).
    r0, rL = float(r[0]), float(r[-1])
    if r0 > 0.0:
        for j in range(n_circum):
            jn = (j + 1) % n_circum
            tris.append((cap_nose, jn, j))
    if rL > 0.0:
        tail_start = (n_axial - 1) * n_circum
        for j in range(n_circum):
            jn = (j + 1) % n_circum
            tris.append((cap_tail, tail_start + j, tail_start + jn))

    tri_arr = np.asarray(tris, dtype=np.int64)
    # Sivri uclarda (r = 0) ayni koordinatli iki koseli ucgen dejenere olur
    # (iki kosun noktasi birlesir); bunlar silinir, yuzey yine kapalidir.
    corners = verts[tri_arr]
    deg = (
        np.all(corners[:, 0] == corners[:, 1], axis=1)
        | np.all(corners[:, 1] == corners[:, 2], axis=1)
        | np.all(corners[:, 0] == corners[:, 2], axis=1)
    )
    return verts, tri_arr[~deg]


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Üçgen ağın işaretli hacmi [m^3] (iraksama teoremi).

    Pozitif değer, dışa doğru sarmalı doğrular.
    """
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def fin_box_mesh(fin: Fin, cb_x_m: float,
                 thickness_m: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Kanatcigin kapali kutu/daraltma agi (8 kose, 12 ucgen; govde cercevesi).

    Konum: profil cercevesinde x_p = cb_x - x_m (govde +x ileri, kuyrukta
    x_m < 0 -> x_p kuyruga yakin), y/z span orta duzlemi = h * span_dir.
    Taper, kütle merkezini bu düzlemden içeri/dışarı kaydırır. Eksenler
    (kordon, aciklik, normal) sag-ellidir, sarmal disaridir; hacim
    chord*span*thickness degil, span*(chord + chord*taper)/2*thickness
    (isaretli hacimle dogrulanir; sweep hacmi degistirmez).

    taper = 1 -> orijinal dikdortgen kutu. taper = 0 -> ucgen (uc kordonu
    numerik olarak 1 um'ye sikistirilir; sifir-alanli ucgen CFD'ye girmesin).
    sweep_deg > 0 -> uc kordonu kokten +span*tan(sweep) kadar kuyruga
    (geri supurme; profil +x = burundan kuyruga) kayar, negatif -> uca.

    thickness_m None ise fin.thickness_m kullanilir (CFD/3B-baski icin
    ince kati kalinligi; sifir-kalinlik levha degil).
    """
    th = float(fin.thickness_m) if thickness_m is None else float(thickness_m)
    if th <= 0.0:
        raise ValueError("thickness_m sifirdan buyuk olmali")
    chord, span = float(fin.chord_m), float(fin.span_m)
    root_half = chord / 2.0
    tip_half = max(chord * float(fin.taper) / 2.0, 1e-6)
    u = np.array([1.0, 0.0, 0.0])                       # kordon (profil +x)
    v = np.concatenate([[0.0], fin.span_dir()[1:]])     # aciklik
    v = v / float(np.linalg.norm(v))
    w = np.concatenate([[0.0], fin.normal()[1:]])       # normal
    w = w / float(np.linalg.norm(w))
    c = np.array([float(cb_x_m) - float(fin.x_m), 0.0, 0.0]
                 ) + float(fin.h_m) * v
    # sweep: uc merkezi kok merkezinden kuyruga dogru +span*tan(sweep) kayar
    # (profil +x = burundan kuyruga; govde cercevesindeki x ileri yonunun
    # tersi, bkz. Fin.centroid: govde cercevesinde -0.5*span*tan)
    c_tip = c + span * np.tan(np.radians(float(fin.sweep_deg))) * u
    b, d = span / 2.0, th / 2.0
    corners = np.array([
        c - root_half * u - b * v - d * w,
        c + root_half * u - b * v - d * w,
        c_tip - tip_half * u + b * v - d * w,
        c_tip + tip_half * u + b * v - d * w,
        c - root_half * u - b * v + d * w,
        c + root_half * u - b * v + d * w,
        c_tip - tip_half * u + b * v + d * w,
        c_tip + tip_half * u + b * v + d * w,
    ])
    tris = np.array([
        [4, 5, 7], [4, 7, 6],   # +w (normal)
        [0, 2, 3], [0, 3, 1],   # -w
        [1, 3, 7], [1, 7, 5],   # +u (kordon ucu)
        [0, 4, 6], [0, 6, 2],   # -u
        [2, 6, 7], [2, 7, 3],   # +v (aciklik ucu)
        [0, 1, 5], [0, 5, 4],   # -v
    ], dtype=np.int64)
    return corners, tris


def propeller_mesh(
    x_m: float,
    diameter_m: float = 0.075,
    hub_radius_m: float = 0.012,
    blades: int = 3,
    blade_chord_m: float = 0.020,
    thickness_m: float = 0.003,
    pitch_m: float = 0.060,
    handedness: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Basit, kapali pervane geometri agi (gorsel/STL on modeli).

    Govde ekseni x yonundedir; pervane diski y-z duzlemindedir. Bu fonksiyon
    donen pervanenin gercek akisini cozmez; Fluent/OpenFOAM icin geometri ve
    statik engel modeli hazirlar. Donen referans cercevesi/actuator-disk
    modeli ayri bir CFD kurulumu gerektirir.
    """
    if diameter_m <= 2 * hub_radius_m or blades < 2 or thickness_m <= 0:
        raise ValueError("gecersiz pervane boyutlari")
    # Overlap each blade root into the hub. A tangential root contact makes
    # three disconnected solids in STL Boolean processing and is fragile at
    # float32 STL precision. The overlap is buried inside the hub after union.
    r0, r1 = hub_radius_m * 0.70, diameter_m / 2.0
    half_c = blade_chord_m / 2.0
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []

    # Hub: short cylinder aligned with x, including end caps.
    n = 24
    for xx in (x_m - thickness_m, x_m + thickness_m):
        for j in range(n):
            a = 2.0 * np.pi * j / n
            verts.append([xx, hub_radius_m * np.cos(a), hub_radius_m * np.sin(a)])
    for j in range(n):
        jn = (j + 1) % n
        tris.extend([(j, jn, n + jn), (j, n + jn, n + j)])
    cap_left = len(verts); verts.append([x_m - thickness_m, 0.0, 0.0])
    cap_right = len(verts); verts.append([x_m + thickness_m, 0.0, 0.0])
    for j in range(n):
        jn = (j + 1) % n
        tris.extend([(cap_left, jn, j), (cap_right, n + j, n + jn)])

    # Static visual blade sections. Constant lead gives atan(P / (2*pi*r)).
    # Place transverse chord offsets on a circle to preserve the nominal disk.
    for b in range(blades):
        a = 2.0 * np.pi * b / blades
        start = len(verts)
        for j,t in enumerate(np.linspace(0.,1.,13)):
            r = r0 + t*(r1-r0)
            beta = handedness*np.arctan2(pitch_m,2*np.pi*r)
            chord = min(half_c*(.56+.58*np.sin(np.pi*t)-.28*t),r*.75)
            for side,dx in [(-1,-1),(1,-1),(1,1),(-1,1)]:
                s = side*chord
                phi = a + handedness*.28*t*t + s*np.cos(beta)/r
                verts.append([x_m+s*np.sin(beta)+dx*thickness_m/2,r*np.cos(phi),r*np.sin(phi)])
            k = start+4*j
            if j == 0:
                tris.extend([(k,k+2,k+1),(k,k+3,k+2)])
            else:
                for q in range(4):
                    h = (q+1)%4
                    tris.extend([(k-4+q,k-4+h,k+h),(k-4+q,k+h,k+q)])
        tris.extend([(k,k+1,k+2),(k,k+2,k+3)])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=np.int64)


def shaft_mesh(x0_m: float, x1_m: float, radius_m: float,
               n_circum: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Gövde kuyrugu ile pervane göbegini birlestiren kapali saft mesh'i."""
    if x1_m <= x0_m or radius_m <= 0.0 or n_circum < 8:
        raise ValueError("gecersiz saft boyutlari")
    verts = []
    for x in (x0_m, x1_m):
        for j in range(n_circum):
            a = 2.0 * np.pi * j / n_circum
            verts.append([x, radius_m * np.cos(a), radius_m * np.sin(a)])
    tris = []
    for j in range(n_circum):
        jn = (j + 1) % n_circum
        tris.extend([(j, jn, n_circum + jn), (j, n_circum + jn, n_circum + j)])
    left = len(verts); verts.append([x0_m, 0.0, 0.0])
    right = len(verts); verts.append([x1_m, 0.0, 0.0])
    for j in range(n_circum):
        jn = (j + 1) % n_circum
        tris.extend([(left, jn, j), (right, n_circum + j, n_circum + jn)])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=np.int64)


def rod_between_mesh(p0: np.ndarray, p1: np.ndarray, radius_m: float,
                     n_circum: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Iki nokta arasinda kapali silindir; kafes tasiyicilari icin."""
    axis = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    length = float(np.linalg.norm(axis))
    if length <= 1e-9:
        raise ValueError("rod noktalarinin ayrik olmasi gerekir")
    e = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(e[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(e, ref); u /= np.linalg.norm(u)
    v = np.cross(e, u); v /= np.linalg.norm(v)
    verts = []
    for p in (p0, p1):
        for j in range(n_circum):
            a = 2 * np.pi * j / n_circum
            verts.append((p + radius_m * (np.cos(a) * u + np.sin(a) * v)).tolist())
    tris = []
    for j in range(n_circum):
        nj = (j + 1) % n_circum
        tris.extend([(j, nj, n_circum + nj), (j, n_circum + nj, n_circum + j)])
    c0 = len(verts); verts.append(np.asarray(p0, dtype=float).tolist())
    c1 = len(verts); verts.append(np.asarray(p1, dtype=float).tolist())
    for j in range(n_circum):
        nj = (j + 1) % n_circum
        tris.extend([(c0, nj, j), (c1, n_circum + j, n_circum + nj)])
    return np.asarray(verts, dtype=float), np.asarray(tris, dtype=np.int64)


def propeller_guard_mesh(x_m: float, diameter_m: float, clearance_m: float,
                         rod_radius_m: float, rod_count: int,
                         axial_length_m: float = 0.080,
                         mount_x_m: float | None = None,
                         mount_radius_m: float | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Pervane koruma kafesi: iki halka ve eksenel cubuklardan olusan kapali mesh.

    Bu parca hidrodinamik duct degildir; temel amaci pervane temasini azaltan
    koruyucu kafesi gostermektir. Kafesin suruklemesi ayrica CFD ile olculmelidir.
    """
    R = diameter_m / 2.0 + clearance_m
    x0, x1 = x_m - axial_length_m / 2.0, x_m + axial_length_m / 2.0
    parts_v: list[np.ndarray] = []
    parts_t: list[np.ndarray] = []
    n_ring = 32
    # Torus-like circular rings in y-z plane.
    for xx in (x0, x1):
        v = []
        t = []
        n_tube = 10
        for i in range(n_ring):
            a = 2 * np.pi * i / n_ring
            for j in range(n_tube):
                b = 2 * np.pi * j / n_tube
                rr = R + rod_radius_m * np.cos(b)
                v.append([xx + rod_radius_m * np.sin(b), rr * np.cos(a), rr * np.sin(a)])
        for i in range(n_ring):
            for j in range(n_tube):
                ni, nj = (i + 1) % n_ring, (j + 1) % n_tube
                a = i * n_tube + j; b = ni * n_tube + j
                c = ni * n_tube + nj; d = i * n_tube + nj
                t.extend([(a, b, c), (a, c, d)])
        parts_v.append(np.asarray(v, dtype=float)); parts_t.append(np.asarray(t, dtype=np.int64))
    # Axial rods are represented as closed cylinders translated to the ring.
    for i in range(rod_count):
        a = 2 * np.pi * i / rod_count
        rv, rt = shaft_mesh(x0, x1, rod_radius_m, n_circum=10)
        rv[:, 1] += R * np.cos(a); rv[:, 2] += R * np.sin(a)
        parts_v.append(rv); parts_t.append(rt)
    # Govde kuyrugundan kafes halkasina giden tasiyici kollar. Kafesin havada
    # duruyor gibi gorunmesini engeller; kollar da STL/CFD geometrisinin parcasi.
    if mount_x_m is not None and mount_radius_m is not None:
        mount_r = float(mount_radius_m)
        for i in range(4):
            a = 2 * np.pi * i / 4.0
            p0 = np.array([float(mount_x_m), mount_r * np.cos(a), mount_r * np.sin(a)])
            # Destek, kafesin govdeye bakan on halkasina baglanir; merkeze
            # degil. Boylece montajda acik bir mekanik baglanti gorulur.
            p1 = np.array([x0, R * np.cos(a), R * np.sin(a)])
            rv, rt = rod_between_mesh(p0, p1, rod_radius_m, n_circum=10)
            parts_v.append(rv); parts_t.append(rt)
    out_v: list[np.ndarray] = []; out_t: list[np.ndarray] = []; off = 0
    for v, t in zip(parts_v, parts_t):
        out_v.append(v); out_t.append(t + off); off += len(v)
    return np.vstack(out_v), np.vstack(out_t)


def propeller_duct_mesh(x_m: float, diameter_m: float, clearance_m: float,
                        length_m: float, exit_ratio: float,
                        thickness_m: float = 0.004
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Basit kapali annuler duct/nozul on modeli; donen akisi cozmez."""
    ri = diameter_m / 2.0 + clearance_m
    ro0 = ri + thickness_m
    ro1 = ri * exit_ratio + thickness_m
    x0, x1 = x_m - length_m / 2.0, x_m + length_m / 2.0
    n = 48
    v = []; t = []
    for xx, ro in ((x0, ro0), (x1, ro1)):
        for r in (ri, ro):
            for j in range(n):
                a = 2 * np.pi * j / n
                v.append([xx, r * np.cos(a), r * np.sin(a)])
    # layer index: x0 inner, x0 outer, x1 inner, x1 outer
    for j in range(n):
        nj = (j + 1) % n
        for a, b, c, d in ((j, nj, 2*n+nj, 2*n+j),
                           (n+j, 3*n+j, 3*n+nj, n+nj),
                           (j, n+j, n+nj, nj),
                           (2*n+j, 2*n+nj, 3*n+nj, 3*n+j)):
            t.extend([(a, b, c), (a, c, d)])
    return np.asarray(v, dtype=float), np.asarray(t, dtype=np.int64)


def assembly_mesh(spec: "DesignSpec", n_axial: int = 120,
                  n_circum: int = 48,
                  fin_thickness_m: float | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Govde + kanatciklarin tek STL'lik montaj agi (CFD/3B-baski).

    Her kati (govde + her kanat) kendi icinde kapalidir; dosya cok-katilidir.
    Kanat kokleri govde icinde kalir (h_m kucuk) -> Fluent'te boolean-union
    ile tek akişkan hacmi elde edilir (bkz. docs/cfd_case0.md).
    """
    body = spec.body()
    geo = body.properties()
    verts, tris = body_mesh(body, n_axial=n_axial, n_circum=n_circum)
    out_v = [np.asarray(verts, dtype=float)]
    out_t = [np.asarray(tris, dtype=np.int64)]
    for fin in spec.fin_list():
        fv, ft = fin_box_mesh(fin, geo.cb_x_m, fin_thickness_m)
        ft = ft + sum(len(v) for v in out_v)
        out_v.append(np.asarray(fv, dtype=float))
        out_t.append(np.asarray(ft, dtype=np.int64))
    for _, (pv, pt) in propulsion_parts(spec):
        out_t.append(pt + sum(len(v) for v in out_v)); out_v.append(pv)
    return np.vstack(out_v), np.vstack(out_t)


def propulsion_parts(spec):
    """Named static parts shared by the workbench and the STL exporter."""
    mode = str(spec.motor_tipi).lower()
    if not spec.propeller_enabled or mode not in {'pervane','suzulme','cift_pervane','torpido'}:
        return
    # Twin layout is schematic; provide separate shafts and mounting struts.
    offsets = (0.,) if mode != 'cift_pervane' else (-1.,1.)
    clearance = spec.propeller_guard_radial_clearance_m + spec.propeller_guard_rod_radius_m + .005
    for side in offsets:
        y = side * (max(1.,spec.propeller_duct_exit_ratio)*spec.propeller_diameter_m/2 + clearance)
        if side:
            yield 'mount', rod_between_mesh(np.array([spec.L-.025,0.,0.]),np.array([spec.L-.002,y,0.]),spec.propeller_hub_diameter_m*.32)
        for name,(v,t) in _single_propulsion(spec):
            v[:,1] += y
            yield name,(v,t)


def _single_propulsion(spec):
    if spec.propeller_enabled:
        body = spec.body()
        shaft_v, shaft_t = shaft_mesh(
            x0_m=spec.L - 0.002,
            x1_m=spec.L + 0.018,
            radius_m=spec.propeller_hub_diameter_m / 2.0,
        )
        yield 'shaft', (shaft_v, shaft_t)
        pv, pt = propeller_mesh(
            x_m=spec.L + 0.018,
            diameter_m=spec.propeller_diameter_m,
            hub_radius_m=spec.propeller_hub_diameter_m / 2.0,
            blades=spec.propeller_blades,
            blade_chord_m=max(0.012, spec.propeller_pitch_m * 0.33),
            pitch_m=spec.propeller_pitch_m, handedness=spec.propeller_rotation_direction,
        )
        yield 'rotor', (pv, pt)
        enclosure = str(spec.propeller_enclosure).lower()
        if enclosure == "guard":
            gv, gt = propeller_guard_mesh(
                x_m=spec.L + 0.018,
                diameter_m=spec.propeller_diameter_m,
                clearance_m=spec.propeller_guard_radial_clearance_m,
                rod_radius_m=spec.propeller_guard_rod_radius_m,
                rod_count=spec.propeller_guard_rod_count,
                axial_length_m=spec.propeller_guard_axial_length_m,
                mount_x_m=spec.L - 0.008,
                mount_radius_m=float(body.radius(np.asarray([spec.L - 0.008]))[0]),
            )
            yield 'guard', (gv, gt)
        elif enclosure == "duct":
            dv, dt = propeller_duct_mesh(
                x_m=spec.L + 0.018,
                diameter_m=spec.propeller_diameter_m,
                clearance_m=spec.propeller_guard_radial_clearance_m,
                length_m=spec.propeller_duct_length_m,
                exit_ratio=spec.propeller_duct_exit_ratio,
            )
            yield 'duct', (dv, dt)
