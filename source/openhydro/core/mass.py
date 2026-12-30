"""Kütle özellikleri: gövde kabuğu + iç elemanlardan toplam kütle, CG, atalet tensörü.

Tüm birimler SI: kütle [kg], konum [m], atalet [kg m^2], yoğunluk [kg/m^3].
Koordinat: x profil istasyonu (x=0 burun, artan x kuyruk); y ve z gövde
eksenleridir (NED: y sağ, z aşağı - denge ağırlığı CB'nin altında z > 0).
cg_m ve cb_m profil çerçevesindedir; CG'nin CB'ye göre gövde çerçevesi (x ileri)
konumu dynamics'te r_g = [cb_x - cg_x, cg_y, cg_z] ve I_body = S I S
(S = diag(-1, 1, 1)) biçiminde bulunur.
Gövde kabuğu, dış profilin içine wall_thickness kadar içeri çekilerek elde edilen
kabuk olarak modellenir (eksenel simetri). İç elemanlar (x, y, z) nokta kütlesi.
Atalet tensörü ağırlık merkezine (CG) göredir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import simpson

from .geometry import RevolutionBody
from .hydrodynamics import Fin
from .materials import density_of


@dataclass(frozen=True)
class Component:
    name: str
    mass_kg: float
    x_m: float
    y_m: float = 0.0
    z_m: float = 0.0
    material: str = "generic"
    mass_override_kg: float | None = None
    cg_override_m: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        from .materials import MATERIAL_NAMES
        if self.material not in MATERIAL_NAMES:
            raise ValueError(
                f"bilinmeyen malzeme: {self.material} "
                f"(beklenen: {', '.join(MATERIAL_NAMES)})")
        if self.mass_override_kg is not None and self.mass_override_kg < 0.0:
            raise ValueError("mass_override_kg negatif olamaz")
        if self.cg_override_m is not None:
            if len(tuple(self.cg_override_m)) != 3:
                raise ValueError("cg_override_m 3 boyutlu olmali")

    @property
    def effective_mass_kg(self) -> float:
        """Hesapta kullanilan kutle: override varsa o, yoksa etiket."""
        return self.mass_kg if self.mass_override_kg is None \
            else float(self.mass_override_kg)

    @property
    def effective_pos_m(self) -> np.ndarray:
        """Hesapta kullanilan konum: override varsa o, yoksa (x, y, z)."""
        if self.cg_override_m is None:
            return np.array([self.x_m, self.y_m, self.z_m])
        return np.asarray(self.cg_override_m, dtype=float)


@dataclass(frozen=True)
class MassProperties:
    mass_kg: float
    cg_m: np.ndarray
    inertia_cg_kg_m2: np.ndarray
    shell_mass_kg: float
    volume_m3: float
    cb_m: np.ndarray
    wetted_area_m2: float
    components: tuple = field(default_factory=tuple)
    fin_mass_kg: float = 0.0
    fins_excluded_unknown_density: int = 0


def mass_properties(
    body: RevolutionBody,
    shell_density_kg_m3: float = 1240.0,
    wall_thickness_m: float = 0.003,
    shell_mass_kg: float | None = None,
    components: list[Component] | None = None,
    fins: tuple[Fin, ...] | list[Fin] | None = None,
) -> MassProperties:
    if wall_thickness_m <= 0.0:
        raise ValueError("wall_thickness_m sifirdan buyuk olmali")
    if shell_density_kg_m3 <= 0.0:
        raise ValueError("shell_density_kg_m3 sifirdan buyuk olmali")

    comps = list(components or [])
    geo = body.properties()
    x, r_o = geo.x_m, geo.r_m
    r_i = np.clip(r_o - wall_thickness_m, 0.0, None)

    area_shell = np.pi * (r_o ** 2 - r_i ** 2)
    v_shell = float(simpson(area_shell, x=x))
    m_shell_geom = shell_density_kg_m3 * v_shell
    if m_shell_geom <= 0.0:
        raise ValueError("Kabuk kutlesi sifirdan buyuk olmali")

    scale = 1.0
    if shell_mass_kg is not None:
        if shell_mass_kg <= 0.0:
            raise ValueError("shell_mass_kg sifirdan buyuk olmali")
        scale = shell_mass_kg / m_shell_geom
    m_shell = m_shell_geom * scale

    shell_cg_x = float(simpson(x * area_shell, x=x) / v_shell)

    polar = (np.pi / 2.0) * (r_o ** 4 - r_i ** 4)
    diametral = 0.5 * polar
    ixx_shell = shell_density_kg_m3 * float(simpson(polar, x=x)) * scale
    iyy_shell_origin = shell_density_kg_m3 * float(
        simpson(diametral + area_shell * x ** 2, x=x)
    ) * scale

    fin_elements: list[tuple[float, np.ndarray, np.ndarray]] = []
    for fin in fins or ():
        rho_fin = density_of(fin.material)
        # A generic material has no density: do not invent a fin mass.
        if rho_fin is None:
            continue
        lam = float(fin.taper)
        span = float(fin.span_m)
        chord = float(fin.chord_m)
        thickness = float(fin.thickness_m)
        volume = fin.area_m2 * thickness
        mass = float(rho_fin * volume)

        # Centroidal covariance of a linearly tapered, swept plate. The
        # coordinates are (chord, span, normal); thickness is uniform.
        mean_s = span * (1.0 + 2.0 * lam) / (3.0 * (1.0 + lam))
        mean_s2 = span**2 * (1.0 + 3.0 * lam) / (6.0 * (1.0 + lam))
        var_s = mean_s2 - mean_s**2
        var_chord = chord**2 * (1.0 + lam**2) / 24.0
        var_normal = thickness**2 / 12.0
        sweep = np.tan(np.radians(fin.sweep_deg))
        var_x = var_chord + sweep**2 * var_s
        cov_xs = sweep * var_s
        covariance = np.array([
            [var_x, cov_xs, 0.0],
            [cov_xs, var_s, 0.0],
            [0.0, 0.0, var_normal],
        ])
        inertia_local = mass * (np.trace(covariance) * np.eye(3) - covariance)

        phi = np.radians(fin.phi_deg)
        # Local fin axes expressed in the profile frame. The mesh chord axis
        # follows profile +x (nose-to-tail); only the centroid's x coordinate
        # needs conversion from the body frame.
        basis = np.column_stack((
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, np.sin(phi), np.cos(phi)]),
            np.array([0.0, -np.cos(phi), np.sin(phi)]),
        ))
        inertia_profile = basis @ inertia_local @ basis.T
        r_body = fin.centroid()
        position_profile = np.array([
            geo.cb_x_m - float(r_body[0]), float(r_body[1]), float(r_body[2])
        ])
        fin_elements.append((mass, position_profile, inertia_profile))

    comp_mass = sum(c.effective_mass_kg for c in comps)
    if any(c.effective_mass_kg < 0.0 for c in comps):
        raise ValueError("Eleman kutleleri negatif olamaz")

    comp_cg = np.zeros(3)
    if comps and comp_mass > 0.0:
        comp_cg = sum(c.effective_mass_kg * c.effective_pos_m
                      for c in comps) / comp_mass

    fin_mass = sum(item[0] for item in fin_elements)
    fin_first_moment = sum((m * pos for m, pos, _ in fin_elements),
                           start=np.zeros(3))
    total_mass = m_shell + comp_mass + fin_mass
    cg = (m_shell * np.array([shell_cg_x, 0.0, 0.0])
          + comp_mass * comp_cg + fin_first_moment) / total_mass

    iyy_shell = iyy_shell_origin - m_shell * shell_cg_x ** 2
    d_shell = np.array([shell_cg_x, 0.0, 0.0]) - cg
    inertia_shell = np.diag([ixx_shell, iyy_shell, iyy_shell])
    inertia_shell = inertia_shell + m_shell * (
        np.dot(d_shell, d_shell) * np.eye(3) - np.outer(d_shell, d_shell)
    )

    inertia = inertia_shell.copy()
    for c in comps:
        d = c.effective_pos_m - cg
        inertia += c.effective_mass_kg * (np.dot(d, d) * np.eye(3)
                                          - np.outer(d, d))
    for m_fin, pos_fin, inertia_fin in fin_elements:
        d = pos_fin - cg
        inertia += inertia_fin + m_fin * (
            np.dot(d, d) * np.eye(3) - np.outer(d, d))

    return MassProperties(
        mass_kg=total_mass,
        cg_m=cg,
        inertia_cg_kg_m2=inertia,
        shell_mass_kg=m_shell,
        volume_m3=geo.volume_m3,
        cb_m=np.array([geo.cb_x_m, 0.0, 0.0]),
        wetted_area_m2=geo.wetted_area_m2,
        components=tuple(comps),
        fin_mass_kg=fin_mass,
        fins_excluded_unknown_density=max(0, len(fins or ()) - len(fin_elements)),
    )
