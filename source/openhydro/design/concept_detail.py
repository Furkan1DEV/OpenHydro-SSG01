"""Independent packaging and kinematic audit of frozen G16 concept allocations.

No change to the frozen v1 screen. Explicit geometric reservations are not
measured hardware, manufacturing tolerances, or structural certification.
"""
from dataclasses import replace, dataclass
from math import pi

import numpy as np
from scipy.optimize import linprog

from .concept_family import Concept, family, geometry, hydrostatics


@dataclass(frozen=True)
class DetailedConcept(Concept):
    tube_center_ratio: float = .50

    @property
    def tube_center_m(self):
        return self.tube_center_ratio*self.body_length_m


def g16():
    return replace(family()[7], geometry_id="G16", fin_span_m=.160)


def fin_points(c, root_radius, angle_deg, count=41):
    """Solid fin surface points rotated about radial mid-chord shaft (+y).

    Local axes x aft, y radial, z tangential. Both thickness faces included.
    Tip/root chord centre aligned; taper 0.6, no sweep.
    """
    span, chord, thickness = c.fin_span_m, c.fin_chord_m, .004
    s, t = np.meshgrid(np.linspace(0, span, count), np.linspace(-.5,.5,count))
    local_x = t*chord*(1-.4*s/span)
    local_y = root_radius+s
    a=np.radians(angle_deg)
    points=[]
    for z in [-thickness/2,thickness/2]:
        points.append(np.column_stack((
            (.82*c.body_length_m+local_x*np.cos(a)+z*np.sin(a)).ravel(),
            local_y.ravel(), (-local_x*np.sin(a)+z*np.cos(a)).ravel())))
    return np.concatenate(points)


def sweep_audit(c, root_radius, angles=None):
    """Sampled body/fin swept-volume separation; continuous certification absent."""
    angles=np.linspace(-15,15,61) if angles is None else angles
    minimum=float("inf"); worst=None; min_x=1.; max_x=0.; extent=0.
    for angle in angles:
        p=fin_points(c,root_radius,float(angle))
        clearance=np.hypot(p[:,1],p[:,2])-c.radius(p[:,0])
        i=int(np.argmin(clearance))
        if float(clearance[i])<minimum:
            minimum=float(clearance[i]); worst=dict(angle_deg=float(angle),point_m=p[i].tolist())
        min_x=min(min_x,float(p[:,0].min())); max_x=max(max_x,float(p[:,0].max()))
        extent=max(extent,float(np.hypot(p[:,1],p[:,2]).max()))
    return dict(sample_min_body_clearance_m=minimum,worst=worst,
                axial_range_m=[min_x,max_x],radial_extent_m=extent,
                tip_to_tip_bound_m=2*extent,
                fin_to_propeller_plane_axial_gap_m=c.body_length_m+.070-max_x,
                continuous_collision_certified=False)


def raised_root(c, gap=.003):
    """Conservative bound: root beyond largest radius at ANY fin chord station.

    Rotation reduces chordwise reach; thickness can add at most 2 mm. Keeping
    radial y >= root makes the body clearance bound independent of angle.
    """
    x=np.linspace(.82*c.body_length_m-c.fin_chord_m/2-.002,
                  .82*c.body_length_m+c.fin_chord_m/2+.002,4001)
    return float(c.radius(x).max())+gap


def foam_cells(c, step=.004):
    """Conservative full-voxel interior, avoiding explicit reservation volumes.

    Voxel circumsphere must fit inside the fairing minus 3 mm; its bounding
    extent may not intersect the sealed tube, fin service band, cable route,
    keel frame, motor region. Actual hardware envelopes still unavailable.
    """
    half=step/2; margin=np.sqrt(3)*half
    x=np.arange(half,c.body_length_m-half,step)
    yz=np.arange(-c.diameter_m/2+half,c.diameter_m/2,step)
    X,Y,Z=np.meshgrid(x,yz,yz,indexing="ij")
    p=np.column_stack([X.ravel(),Y.ravel(),Z.ravel()])
    rbound=np.minimum(c.radius(p[:,0]-half),c.radius(p[:,0]+half))-.003
    ok=np.hypot(p[:,1],p[:,2])+margin<=rbound
    tube_x=np.abs(p[:,0]-c.tube_center_m)<=.210+half+.002
    tube_r=np.hypot(p[:,1],p[:,2])-np.sqrt(2)*half<=.055+.002
    ok &= ~(tube_x & tube_r)
    # Fin/servo service exclusion across entire section: conservative.
    ok &= ~((p[:,0]+half>=.560)&(p[:,0]-half<=.655))
    ok &= p[:,0]+half<=.710
    # Starboard cable route and lower keel reservation.
    ok &= ~((p[:,1]+half>.030)&(np.abs(p[:,2])<.012+half))
    ok &= ~(p[:,2]+half>.025)
    return p[ok]


def pack_foam(c, volume, target_x, target_z, step=.004):
    """LP chooses full/partial conservative cells with exact requested moments.

    Fractional cells represent trim cuts, not off-the-shelf foam blocks.
    Symmetry about y=0 is constrained, not assumed from exclusion geometry.
    """
    p=foam_cells(c,step)
    dv=step**3
    # Scale rows to similar magnitudes for solver conditioning.
    A=np.vstack([np.ones(len(p)),p[:,0]/.74,p[:,1]/.07,p[:,2]/.07])
    b=np.array([volume,volume*target_x/.74,0.,volume*target_z/.07])/dv
    cost=(p[:,0]-target_x)**2+4*(p[:,2]-target_z)**2
    result=linprog(cost,A_eq=A,b_eq=b,bounds=(0,1),method="highs")
    out=dict(feasible=bool(result.success),solver_message=result.message,
             cell_size_m=step,available_volume_m3=len(p)*dv,
             requested_volume_m3=volume,target_centroid_m=[target_x,0.,target_z],
             physical_block_layout_released=False)
    if not result.success:
        return out,np.empty((0,4))
    weights=result.x
    selected=weights>1e-8
    actual_volume=float(weights.sum()*dv)
    out.update(volume_m3=actual_volume,
               centroid_m=(np.sum(weights[:,None]*p,axis=0)*dv/actual_volume).tolist(),
               selected_cells=int(selected.sum()),
               fractional_cut_cells=int(((weights>1e-8)&(weights<1-1e-8)).sum()),
               equality_residual=float(np.max(np.abs(A@weights-b))))
    return out,np.column_stack([p[selected],weights[selected]])


def inertia_budget(c,hs,root):
    """Finite-size allocation tensor; point-only unknowns explicitly enumerated.

    Replaces only the four-fin aggregate with distributed quadrature. Other
    unmeasured component positions/masses remain the frozen allocations.
    """
    elements=[]; unknown=[]
    def add(m,pos,cov):
        elements.append((m,np.asarray(pos,float),np.asarray(cov,float)))
    for row in hs["components"]:
        name=row["name"]; m=row["mass_kg"]; x=row["x_m"]; z=row["z_m"]
        if name=="four_fins_4mm":
            for phi in [0,pi/2,pi,3*pi/2]:
                b=c.fin_span_m; lam=.6
                mean_s=b*(1+2*lam)/(3*(1+lam))
                var_s=b*b*(1+3*lam)/(6*(1+lam))-mean_s**2
                var_x=c.fin_chord_m**2*(1+lam**2)/24
                basis=np.array([[1,0,0],[0,np.cos(phi),-np.sin(phi)],
                                [0,np.sin(phi),np.cos(phi)]])
                cov=basis@np.diag([var_x,var_s,.004**2/12])@basis.T
                add(m/4,[x,(root+mean_s)*np.cos(phi),(root+mean_s)*np.sin(phi)],cov)
            continue
        if name=="sealed_tube":
            cov=np.diag([.380**2/12,(.055**2+.052**2)/4,(.055**2+.052**2)/4])
        elif name=="90Wh_battery_envelope":
            cov=np.diag(np.square([.150,.064,.060])/12)
        elif name=="electronics_camera_and_navigation":
            cov=np.diag(np.square([.060,.050,.060])/12)
        else:
            cov=np.zeros((3,3)); unknown.append(name)
        add(m,[x,0,z],cov)
    mass=sum(e[0] for e in elements)
    cg=sum(m*p for m,p,_ in elements)/mass
    tensor=np.zeros((3,3))
    for m,pos,cov in elements:
        d=pos-cg
        tensor+=m*((np.trace(cov)+np.dot(d,d))*np.eye(3)-cov-np.outer(d,d))
    return dict(mass_kg=mass,cg_m=cg.tolist(),inertia_cg_kg_m2=tensor.tolist(),
                eigenvalues_kg_m2=np.linalg.eigvalsh(tensor).tolist(),
                point_only_unknown_intrinsic_inertia=unknown,
                complete_assembly_inertia_accepted=False)


def audit():
    c=g16(); geo=geometry(c); hs=hydrostatics(c,geo,998.)
    oldroot=float(c.radius([.82*c.body_length_m])[0])-.006
    root=raised_root(c)
    foam=hs["foam_volume_m3"]
    requested,cells=pack_foam(c,foam,.73*c.body_length_m,-.030)
    return dict(old_fin_sweep=sweep_audit(c,oldroot),
                corrected_fin_root_radius_m=root,
                corrected_fin_sweep=sweep_audit(c,root),
                foam_requested=requested,
                inertia=inertia_budget(c,hs,root)),cells


def revised_budget(c, tube_outer=.060, tube_inner=.057, rho=998.,
                   foam_x=.20, foam_z=-.020, battery_nominal_offset=-.070,
                   ballast_x=None, ballast_z=.040):
    """G17 revision: explicit larger sealed module, same 420 mm length.

    Reserve 180 g for four fin supports; it is NOT an engineered bracket mass.
    Tube endcap load/strength must be recalculated for the new diameter.
    """
    from .concept_family import hardware_budget, G
    geo=geometry(c)
    rows=hardware_budget(c,geo)
    for r in rows:
        if r['name']=='sealed_tube':
            r['mass_kg']=pi*(tube_outer**2-tube_inner**2)*.380*2700
            r['displaced_volume_m3']=pi*tube_outer**2*.420
        if r['name']=='90Wh_battery_envelope':
            r['x_m']=c.tube_center_m+battery_nominal_offset
        if r['name']=='electronics_camera_and_navigation':
            r['x_m']=c.tube_center_m+.110
    rows.append(dict(name='four_fin_supports_reserve',mass_kg=.180,
                     displaced_volume_m3=.180/2700,x_m=.82*c.body_length_m,z_m=0,
                     status='allocation_not_engineered_or_measured'))
    m0=sum(r['mass_kg'] for r in rows); v0=sum(r['displaced_volume_m3'] for r in rows)
    foam=max(0.,(m0+.250-.997*998*(v0+.250/7800))/(.997*998-100))
    rows.append(dict(name='depth_rated_foam_allocation',mass_kg=foam*100,
        displaced_volume_m3=foam,x_m=foam_x,z_m=foam_z,status='allocation_not_measurement'))
    m=m0+foam*100; v=v0+foam
    ballast=max(0.,(.997*rho*v-m)/(1-.997*rho/7800))
    rows.append(dict(name='removable_trim_ballast',mass_kg=ballast,
        displaced_volume_m3=ballast/7800,
        x_m=c.tube_center_m if ballast_x is None else ballast_x,
        z_m=ballast_z,status='allocation_not_measurement'))
    mass=sum(r['mass_kg'] for r in rows); volume=sum(r['displaced_volume_m3'] for r in rows)
    cb=np.array([sum(r['displaced_volume_m3']*r[k] for r in rows)/volume for k in ['x_m','z_m']])
    cg0=sum(r['mass_kg']*r['x_m'] for r in rows)/mass
    slide=float(np.clip((cb[0]-cg0)*mass,-.080,.080))
    for r in rows:
        if r['name']=='90Wh_battery_envelope':
            r['x_m']+=slide
    cg=np.array([sum(r['mass_kg']*r[k] for r in rows)/mass for k in ['x_m','z_m']])
    tube_x=np.linspace(c.tube_center_m-.210,c.tube_center_m+.210,2001)
    battery=next(r for r in rows if r['name']=='90Wh_battery_envelope')
    battery_fit=(battery['x_m']-.075 >= c.tube_center_m-.190+.003 and
                 battery['x_m']+.075 <= c.tube_center_m+.190-.003)
    return dict(mass_kg=mass,displaced_volume_m3=volume,foam_volume_m3=foam,
        ballast_kg=ballast,positive_buoyancy_n=(rho*volume-mass)*G,
        cg_x_m=float(cg[0]),cb_x_m=float(cb[0]),bg_m=float(cg[1]-cb[1]),
        residual_trim_m=float(cg[0]-cb[0]),battery_slide_m=slide,
        tube_radial_clearance_m=float(c.radius(tube_x).min()-tube_outer-.002),
        battery_axial_fit=battery_fit,tube_outer_radius_m=tube_outer,
        tube_inner_radius_m=tube_inner,components=rows,
        actual_assembly_mass_kg=None,pressure_certified=False)
