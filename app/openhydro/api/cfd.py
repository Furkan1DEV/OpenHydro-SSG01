"""CFD API ucu (router): panel yontemi + sinir katmani + yapili mesh + SU2.

Coordinator `openhydro/api/app.py` icine `app.include_router(cfd.router)`
ile baglar. Uclar:
    POST /api/cfd/run              (mevcut; mesh alanlari opsiyonel, additive)
    POST /api/cfd/mesh             (yeni; mesh + kalite + y+ + onizleme)
    POST /api/cfd/export-su2       (yeni; SU2 ASCII .su2 indirme)
    GET  /api/cfd/su2/info         (SU2 kurulum/yetki bilgisi)
    POST /api/cfd/su2/run          (yuksek dogruluk: gercek SU2 INC_RANS)
    GET  /api/cfd/su2/jobs         (is listesi)
    GET  /api/cfd/su2/jobs/{id}    (is durumu/ilerleme/sonuc)
    POST /api/cfd/su2/jobs/{id}/cancel

`/api/cfd/run` sozlesmesi geriye uyumludur: eski istemciler ayni alanlari
gondermeye devam edebilir; `summary` yalnizca `mesh_cells` ve `y_plus`
anahtarlariyla genisletilir. SU2 uclari panel yontemini degistirmez.
"""
from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import Field
from .validation import FiniteModel

from ..cfd import run_cfd, run_custom_fv
from ..cfd import su2 as su2mod
from ..cfd.mesh import build_mesh, to_su2_text

router = APIRouter(prefix="/api/cfd", tags=["cfd"])

_DEFAULT_MESH = {
    "u_inf_m_s": 1.8,
    "local_face_size_m": 0.005,
    "n_body_cells": None,
    "n_normal": 70,
    "bl_layers": 12,
    "bl_growth": 1.2,
    "first_layer_m": 4.0e-5,
    "edge_sharpness": 0.5,
    "farfield_L": 5.0,
    "preview_max_lines": 70,
}


class CfdIn(FiniteModel):
    """CFD calistirma girdisi. spec: /api/design/profile ile ayni yapi."""

    spec: dict = Field(default_factory=dict)
    u_inf_m_s: float = Field(default=1.8, ge=0.05, le=20.0)
    # None -> eski varsayilan 160; local_face_size/n_body_cells verilirse
    # govde yuzeyi hucre sayisindan turetilir.
    n_panels: int | None = Field(default=None, ge=20, le=600)
    nu_m2_s: float = Field(default=0.001080 / 1025.0, gt=0.0, le=1e-3)
    transition_x_m: float | None = Field(default=None, gt=0.0)
    include_field: bool = True
    # None -> eski varsayilan 60; n_normal verilirse ondan turetilir.
    field_resolution: int | None = Field(default=None, ge=10, le=240)
    # --- yeni, opsiyonel mesh alanlari (geriye uyumlu) ---
    local_face_size_m: float | None = Field(default=None, gt=0.0)
    n_body_cells: int | None = Field(default=None, ge=8, le=6000)
    n_normal: int | None = Field(default=None, ge=4, le=300)
    bl_layers: int | None = Field(default=None, ge=0, le=40)
    bl_growth: float | None = Field(default=None, ge=1.0, le=1.5)
    first_layer_m: float | None = Field(default=None, gt=0.0, le=1e-2)
    edge_sharpness: float | None = Field(default=None, ge=0.0, le=1.0)


class CustomFvIn(FiniteModel):
    """OpenHydro'nun bağımsız sonlu hacim integral çözücüsü."""

    spec: dict = Field(default_factory=dict)
    u_inf_m_s: float = Field(default=0.6, ge=0.05, le=20.0)
    n_cells: int = Field(default=180, ge=20, le=800)
    rho_kg_m3: float | None = Field(default=None, gt=0.0, le=2000.0)
    nu_m2_s: float = Field(default=0.001080 / 1025.0, gt=0.0, le=1e-3)
    transition_re: float = Field(default=5.0e5, ge=1e4, le=5e6)
    include_profile: bool = True


class MeshIn(FiniteModel):
    """Mesh/export girdisi (contract: /api/cfd/mesh).

    Alanlar bilincli olarak pydantic araligiyla kisitlanmaz; hatali
    degerler 422 yerine Turkce mesajli HTTP 400 dondurur.
    """

    spec: dict = Field(default_factory=dict)
    u_inf_m_s: float = 1.8
    local_face_size_m: float | None = 0.005
    n_body_cells: int | None = None
    n_normal: int = 70
    bl_layers: int = 12
    bl_growth: float = 1.2
    first_layer_m: float = 4.0e-5
    edge_sharpness: float = 0.5
    farfield_L: float = 5.0
    preview_max_lines: int = 70


class Su2In(MeshIn):
    """SU2 RANS kosusu girdisi: mesh alanlari + cozucu ayarlari."""

    turbulence_model: str = "SST"
    iterations: int = 1000
    cfl: float = 10.0
    muscl: bool = True
    cfl_adapt: bool = True
    conv_residual: float = -7.0
    threads: int | None = None


def _bad(msg: str) -> HTTPException:
    return HTTPException(status_code=400, detail=msg)


def _validate_mesh_in(req: MeshIn) -> None:
    """Mesh parametrelerini Turkce mesajlarla dogrular (HTTP 400)."""
    if req.local_face_size_m is None and req.n_body_cells is None:
        raise _bad("local_face_size_m veya n_body_cells verilmelidir")
    if req.local_face_size_m is not None and not (
            5.0e-4 <= req.local_face_size_m <= 5.0e-2):
        raise _bad("local_face_size_m 0.5 - 50 mm (0.0005 - 0.05 m) "
                   "araliginda olmali")
    if req.n_body_cells is not None and not (8 <= req.n_body_cells <= 6000):
        raise _bad("n_body_cells 8 - 6000 araliginda olmali")
    if not (0.05 <= req.u_inf_m_s <= 20.0):
        raise _bad("u_inf_m_s 0.05 - 20 m/s araliginda olmali")
    if not (4 <= req.n_normal <= 300):
        raise _bad("n_normal 4 - 300 araliginda olmali")
    if not (0 <= req.bl_layers <= 40):
        raise _bad("bl_layers 0 - 40 araliginda olmali")
    if not (1.0 <= req.bl_growth <= 1.5):
        raise _bad("bl_growth 1.0 - 1.5 araliginda olmali")
    if not (1.0e-7 <= req.first_layer_m <= 1.0e-2):
        raise _bad("first_layer_m 1e-7 - 1e-2 m araliginda olmali")
    if not (0.0 <= req.edge_sharpness <= 1.0):
        raise _bad("edge_sharpness 0 - 1 araliginda olmali")
    if not (1.0 <= req.farfield_L <= 20.0):
        raise _bad("farfield_L 1 - 20 araliginda olmali")
    if not (4 <= req.preview_max_lines <= 400):
        raise _bad("preview_max_lines 4 - 400 araliginda olmali")


def _mesh_result(req: MeshIn) -> dict:
    """build_mesh'i cagirir; ValueError -> HTTP 400 (TR mesaj)."""
    try:
        return build_mesh(
            spec=req.spec,
            u_inf_m_s=req.u_inf_m_s,
            local_face_size_m=req.local_face_size_m,
            n_body_cells=req.n_body_cells,
            n_normal=req.n_normal,
            bl_layers=req.bl_layers,
            bl_growth=req.bl_growth,
            first_layer_m=req.first_layer_m,
            edge_sharpness=req.edge_sharpness,
            farfield_L=req.farfield_L,
            preview_max_lines=req.preview_max_lines,
        )
    except ValueError as exc:
        raise _bad(str(exc)) from exc


def _mesh_payload(res: dict) -> dict:
    # Numpy dizileri (SU2 icin) JSON yanitina girmez.
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _validate_su2_in(req: Su2In) -> None:
    """SU2 kosu parametrelerini Turkce mesajlarla dogrular (HTTP 400)."""
    _validate_mesh_in(req)
    model = str(req.turbulence_model or "").strip().upper()
    if model not in ("SST", "SA"):
        raise _bad("turbulence_model 'SST' veya 'SA' olmali")
    if not (100 <= int(req.iterations) <= 20000):
        raise _bad("iterations 100 - 20000 araliginda olmali")
    if not (0.5 <= float(req.cfl) <= 50.0):
        raise _bad("cfl 0.5 - 50 araliginda olmali")
    if not (-10.0 <= float(req.conv_residual) <= -4.0):
        raise _bad("conv_residual -10 .. -4 araliginda olmali")
    max_threads = max(1, int(os.cpu_count() or 1))
    if req.threads is not None and not (1 <= int(req.threads) <= max_threads):
        raise _bad(f"threads 1 - {max_threads} araliginda olmali "
                   "(bu makinenin cekirdek sayisi)")


def _su2_mesh_params(req: Su2In) -> dict:
    return {
        "u_inf_m_s": req.u_inf_m_s,
        "local_face_size_m": req.local_face_size_m,
        "n_body_cells": req.n_body_cells,
        "n_normal": req.n_normal,
        "bl_layers": req.bl_layers,
        "bl_growth": req.bl_growth,
        "first_layer_m": req.first_layer_m,
        "edge_sharpness": req.edge_sharpness,
        "farfield_L": req.farfield_L,
        "preview_max_lines": 8,
    }


def _su2_solver_params(req: Su2In) -> dict:
    return {
        "turbulence_model": str(req.turbulence_model or "SST").strip().upper(),
        "iterations": int(req.iterations),
        "cfl": float(req.cfl),
        "muscl": bool(req.muscl),
        "cfl_adapt": bool(req.cfl_adapt),
        "conv_residual": float(req.conv_residual),
        "threads": req.threads,
    }


@router.get("/info")
def cfd_info() -> dict:
    """Varsayilan degerler ve yontem bilgisi (arayuz ipuclari)."""
    return {
        "ok": True,
        "method": "OpenHydro-FV integral boundary-layer solver + "
                  "axisymmetric source-panel outer flow + structured TFI mesh",
        "defaults": {
            "u_inf_m_s": 1.8,
            "n_panels": 160,
            "nu_m2_s": 0.001080 / 1025.0,
            "transition_x_m": None,
            "include_field": True,
            "field_resolution": 60,
        },
        "mesh_defaults": dict(_DEFAULT_MESH),
        "reference_area": "front (π D_max² / 4)",
        "custom_solver": {
            "endpoint": "/api/cfd/custom-fv",
            "name": "OpenHydro-FV integral boundary-layer",
            "status": "experimental research solver; cross-validation required",
        },
    }


@router.post("/mesh")
def cfd_mesh(req: MeshIn) -> dict:
    """Yapili CFD mesh onizlemesi + kalite metrikleri + y+ tahmini."""
    _validate_mesh_in(req)
    return _mesh_payload(_mesh_result(req))


@router.post("/export-su2")
def cfd_export_su2(req: MeshIn) -> Response:
    """Ayni mesh parametreleriyle SU2 ASCII v2 dosyasi indirir."""
    _validate_mesh_in(req)
    res = _mesh_result(req)
    payload = _mesh_payload(res)
    text = to_su2_text(res)
    L = float(res["params"]["effective"]["L_m"])
    D = float(res["params"]["effective"]["D_max_m"])
    cells = int(payload["cells"]["total"])
    return Response(
        content=text.encode("utf-8"),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition":
                f'attachment; filename="openhydro_{L:g}x{D:g}.su2"',
            "X-OpenHydro-Cells": str(cells),
        },
    )


@router.post("/run")
def cfd_run(req: CfdIn) -> dict:
    """Sualti govdesi icin hizli CFD: Cp(s), Cf(s), Cd kirilimi, akinti alani.

    Yeni opsiyonel mesh alanlari verilirse n_panels/field_resolution
    bunlardan turetilir; response summary'ye `mesh_cells` ve `y_plus`
    eklenir (mevcut alanlar aynen korunur).
    """
    try:
        # n_panels: istekte yoksa govde yuzeyi hucre sayisindan turet.
        n_body = req.n_body_cells
        if n_body is None and req.local_face_size_m is not None:
            # L'yi spec'ten oku (build_mesh ayni spec'i dogrular).
            from ..design.spec import DesignSpec
            L = float(DesignSpec.from_dict(req.spec).L)
            n_body = int(round(L / req.local_face_size_m))
        if req.n_panels is not None:
            n_panels = int(req.n_panels)
        elif n_body is not None:
            n_panels = int(min(600, max(20, n_body)))
        else:
            n_panels = 160

        if req.field_resolution is not None:
            field_res = int(req.field_resolution)
        elif req.n_normal is not None:
            field_res = int(min(240, max(10, req.n_normal)))
        else:
            field_res = 60

        # Kalite/y+ ozeti icin mesh (panel cozumunden bagimsiz).
        mesh_body = req.n_body_cells
        if mesh_body is None and req.local_face_size_m is None:
            mesh_body = n_panels
        mesh_res = build_mesh(
            spec=req.spec,
            u_inf_m_s=req.u_inf_m_s,
            local_face_size_m=req.local_face_size_m,
            n_body_cells=mesh_body,
            n_normal=(req.n_normal if req.n_normal is not None else 70),
            bl_layers=(req.bl_layers if req.bl_layers is not None else 12),
            bl_growth=(req.bl_growth if req.bl_growth is not None else 1.2),
            first_layer_m=(req.first_layer_m
                           if req.first_layer_m is not None else 4.0e-5),
            edge_sharpness=(req.edge_sharpness
                            if req.edge_sharpness is not None else 0.5),
            preview_max_lines=8,
        )

        out = run_cfd(
            spec_dict=req.spec,
            u_inf=req.u_inf_m_s,
            n_panels=n_panels,
            nu=req.nu_m2_s,
            transition_x_m=req.transition_x_m,
            include_field=req.include_field,
            field_res=field_res,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Additive ozet alanlari (eski anahtarlar dokunulmaz).
    out["summary"]["mesh_cells"] = mesh_res["cells"]
    out["summary"]["y_plus"] = mesh_res["y_plus"]
    return out


@router.post("/custom-fv")
def cfd_custom_fv(req: CustomFvIn) -> dict:
    """OpenHydro'nun kendi sonlu hacim momentum-integral çözümü."""
    try:
        return run_custom_fv(
            spec_dict=req.spec,
            u_inf=req.u_inf_m_s,
            n_cells=req.n_cells,
            rho=req.rho_kg_m3,
            nu=req.nu_m2_s,
            transition_re=req.transition_re,
            include_profile=req.include_profile,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# --------------------------------------------------------------------- #
#  SU2 yuksek dogruluk modu (gercek RANS)
# --------------------------------------------------------------------- #
@router.get("/su2/info")
def cfd_su2_info() -> dict:
    """SU2 kurulumu, varsayilanlar ve dogrulama referansi."""
    info = su2mod.su2_info()
    return {"ok": True, **info}


@router.post("/su2/run")
def cfd_su2_run(req: Su2In) -> dict:
    """Gercek SU2 2B eksenel-simetrik INC_RANS kosusu baslatir (tek aktif)."""
    _validate_su2_in(req)
    info = su2mod.su2_info()
    if not info.get("available"):
        raise HTTPException(
            status_code=503,
            detail="SU2 bulunamadı: yüksek doğruluk modu için SU2 8.5.0 "
                   "gerekli. Kurulum: .\\scripts\\setup_su2.ps1 veya "
                   "OPENHYDRO_SU2_CFD ortam değişkeni. Panel yöntemi "
                   "çalışmaya devam eder.",
        )
    try:
        return su2mod.start_job(
            spec=req.spec,
            mesh_params=_su2_mesh_params(req),
            solver_params=_su2_solver_params(req),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/su2/jobs")
def cfd_su2_jobs() -> dict:
    """Bu surecte baslatilan SU2 islerinin kisa listesi."""
    return {"ok": True, "jobs": su2mod.list_jobs()}


@router.get("/su2/jobs/{job_id}")
def cfd_su2_job(job_id: str) -> dict:
    """Is durumu: ilerleme, history, sonuc (Cd, Cp, Cf, y+)."""
    try:
        return su2mod.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"SU2 işi bulunamadı: {job_id}") from exc


@router.post("/su2/jobs/{job_id}/cancel")
def cfd_su2_cancel(job_id: str) -> dict:
    """Calisan SU2 isini iptal eder."""
    try:
        job = su2mod.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"SU2 işi bulunamadı: {job_id}") from exc
    if job.get("status") not in ("queued", "running"):
        raise HTTPException(
            status_code=400,
            detail=f"SU2 işi zaten sonlanmış ({job.get('status')}); "
                   "iptal edilemez.",
        )
    return su2mod.cancel_job(job_id)
