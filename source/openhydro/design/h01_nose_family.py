"""H01 V27-derived flooded-nose research family, not a hydrodynamic surrogate.

All dimensions are mm here. Camera/window are fixed; no sealed dome is invented.
Closed-form conical-shell geometry and planar-window optical screening only.
"""
from dataclasses import dataclass
import math
from numbers import Real


def number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError('Finite non-Boolean real dimension required')
    return float(value)


@dataclass(frozen=True)
class NoseDesign:
    geometry_id: str
    tip_x_mm: float
    mouth_outer_radius_mm: float
    end_x_mm: float = 165.
    end_radius_mm: float = 67.5
    radial_wall_mm: float = 2.5

    def __post_init__(self):
        if not isinstance(self.geometry_id, str) or not self.geometry_id.strip():
            raise ValueError('Explicit geometry ID required')
        for name in ('tip_x_mm','mouth_outer_radius_mm','end_x_mm','end_radius_mm','radial_wall_mm'):
            number(getattr(self,name))
        if not (0 < self.tip_x_mm < self.end_x_mm < 169.44987878342624):
            raise ValueError('Nose must remain ahead of the existing window')
        if not (0 < self.radial_wall_mm < self.mouth_outer_radius_mm <= self.end_radius_mm):
            raise ValueError('Positive open mouth and monotone outer radius required')

    @property
    def stations_mm(self):
        # Retain baseline V26 normalized station locations and normalized radii.
        length=self.end_x_mm-self.tip_x_mm
        dr=self.end_radius_mm-self.mouth_outer_radius_mm
        return [(self.tip_x_mm,self.mouth_outer_radius_mm),
                (self.tip_x_mm+length*20/55,self.mouth_outer_radius_mm+dr*3.5/7.5),
                (self.tip_x_mm+length*40/55,self.mouth_outer_radius_mm+dr*6.5/7.5),
                (self.end_x_mm,self.end_radius_mm)]


def shell_properties(design):
    """Exact frustum-shell volume, axial first moment and lateral wetted areas.

    Fully flooded space is NOT counted as displaced sealed volume. Both inner
    and outer lateral areas plus annular rims are geometric wetted candidates;
    adjacency/flow connectivity still needs full-assembly review.
    """
    if not isinstance(design,NoseDesign):raise ValueError('NoseDesign required')
    volume=moment=outer=inner=0.
    t=design.radial_wall_mm
    for (x0,r0),(x1,r1) in zip(design.stations_mm,design.stations_mm[1:]):
        length=x1-x0;dr=r1-r0
        # A(s)=pi*(2t*(r0+dr*s)-t²); s in [0,1].
        a=math.pi*(2*t*r0-t*t);b=math.pi*2*t*dr
        v=length*(a+b/2)
        volume+=v;moment+=length*(x0*(a+b/2)+length*(a/2+b/3))
        slant=math.hypot(length,dr)
        outer+=math.pi*(r0+r1)*slant
        inner+=math.pi*(r0+r1-2*t)*slant
    rims=sum(math.pi*(2*t*r-t*t) for r in (design.mouth_outer_radius_mm,design.end_radius_mm))
    return dict(material_volume_mm3=volume,uniform_material_centroid_x_mm=moment/volume,
                outer_lateral_area_mm2=outer,inner_lateral_area_mm2=inner,
                end_annuli_area_mm2=rims,total_shell_surface_area_mm2=outer+inner+rims,
                flooded_cavity_counted_as_sealed_displacement=False)


def optical_screen(design, *, lens_x_mm=201.5, air_half_fov_deg=37.5, lateral_offset_mm=2.):
    """Worst radial ray-envelope gap for declared centered point-pupil scenario.

    Planar parallel air/acrylic/water window, fixed archival refractive indices.
    Linear ray and piecewise-linear wall mean segment endpoint checks suffice.
    Not full hardware occlusion, lens/pupil calibration, sealing or image quality.
    """
    if not isinstance(design,NoseDesign):raise ValueError('NoseDesign required')
    lens,angle,offset=map(number,(lens_x_mm,air_half_fov_deg,lateral_offset_mm))
    inside,outside=182.14987878342623,169.44987878342624
    if lens<inside or not 0<=angle<90 or offset<0:raise ValueError('Unsupported optical scenario')
    ta=math.radians(angle);tg=math.asin(math.sin(ta)/1.49);tw=math.asin(math.sin(ta)/1.333)
    cap=(lens-inside)*math.tan(ta)+(inside-outside)*math.tan(tg)
    rows=[]
    for x,r in design.stations_mm:
        ray=cap+(outside-x)*math.tan(tw)
        rows.append(dict(x_mm=x,ray_radius_mm=ray,inner_radius_mm=r-design.radial_wall_mm,
                         radial_gap_after_offset_mm=r-design.radial_wall_mm-ray-offset))
    gap=min(r['radial_gap_after_offset_mm'] for r in rows)
    return dict(min_radial_gap_mm=gap,profile_screen_passed=gap>=0,stations=rows,
                actual_optical_performance_accepted=False)


def research_family():
    """3x3 analyst-selected local DOE, not an optimized or statistically powered DOE."""
    return [NoseDesign(f'H01N_T{tip}_R{radius}',float(tip),float(radius))
            for tip in (90,110,130) for radius in (54,60,64)]
