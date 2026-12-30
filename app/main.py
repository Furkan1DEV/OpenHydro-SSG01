"""OpenHydro SSG-01 — genel erişim API'si (Vercel FastAPI).

Tasarım, 6-DOF simülasyon, karşılaştırma/güncelleme, tarama, OpenHydro-FV CFD
ve kanıt uçları çalışır. Sunucusuz ortam için ağır işlerde güvenli üst sınırlar
uygulanır (dt >= 10 ms, kısa süre, az değerlendirme). Bu üst sınırlar yanıtın
meta alanında görünür; bilimsel tam koşular yerel sürümde çalışır.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np

from openhydro.api import demo, engine
from openhydro.api import compare as compare_mod
from openhydro.api import sweep as sweep_mod
from openhydro.api import update as update_mod
from openhydro.api.cfd import router as cfd_router
from openhydro.api.optimize import router as optimize_router
from openhydro.api.schemas import (
    CompareIn, DesignIn, DispersionIn, ProfileOut, PropertiesOut, ProjectOut,
    SimulateIn, SimulateOut, SweepIn, UpdateIn,
)

BASE = Path(__file__).resolve().parent
API_VERSION = "0.2.1-public"
MAX_DEMO_DURATION_S = 30.0

app = FastAPI(title="OpenHydro SSG-01 (genel erişim)",
              version=API_VERSION,
              description="OpenHydro tasarım, 6-DOF ve OpenHydro-FV tanıtım API'si.")
app.include_router(optimize_router)
app.include_router(cfd_router)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
        for e in exc.errors()]})


@app.middleware("http")
async def public_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


def _spec(design: DesignIn):
    try:
        return engine.spec_from_dict(design.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@lru_cache(maxsize=16)
def _baked(name: str) -> dict:
    return json.loads((BASE / "baked" / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _sample_csv(variant: str) -> str:
    return demo.demo_experiment_csv(variant)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": API_VERSION, "name": "OpenHydro",
            "public_demo": True}


@app.get("/api/ml/holdout-v3")
def ml_holdout_v3() -> dict:
    return _baked("ml_holdout_v3.json")


@app.get("/api/ml/pilot")
def ml_pilot() -> dict:
    return _baked("ml_pilot.json")


@app.get("/api/evidence/delivery")
def delivery_evidence() -> dict:
    return _baked("delivery.json")


@app.get("/api/evidence/decisions")
def decision_evidence() -> dict:
    return _baked("decisions.json")


@app.get("/api/evidence/engineering")
def engineering_evidence() -> dict:
    return _baked("engineering.json")


@app.get("/api/evidence/hardware")
def hardware_evidence() -> dict:
    return _baked("hardware.json")


@app.get("/api/design/presets")
def design_presets() -> dict:
    from openhydro.design import PRESET_META
    try:
        from openhydro.design import preset_meta_list
        return {"presets": preset_meta_list()}
    except ImportError:
        return {"presets": [{"name": n, "label": PRESET_META[n]["label"],
                             "hint": PRESET_META[n]["hint"]}
                            for n in ("torpido", "gozlem", "planor")]}


@app.get("/api/design/preset/{name}")
def design_preset(name: str) -> dict:
    from openhydro.design import preset_spec_trimmed
    try:
        spec = preset_spec_trimmed(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"spec": spec.to_dict(), "properties": engine.compute_properties(spec)}


@app.post("/api/design/balance")
def design_balance(design: DesignIn) -> dict:
    spec = _spec(design)
    try:
        return engine.balance_design(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/design/properties", response_model=PropertiesOut)
def design_properties(design: DesignIn) -> dict:
    spec = _spec(design)
    try:
        return engine.compute_properties(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/design/profile", response_model=ProfileOut)
def design_profile(design: DesignIn, n_points: int = 121) -> dict:
    spec = _spec(design)
    try:
        return engine.design_profile(spec, n_points=n_points)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/simulate", response_model=SimulateOut)
def simulate(req: SimulateIn) -> dict:
    if float(req.duration) > MAX_DEMO_DURATION_S:
        raise HTTPException(status_code=422, detail=(
            f"Genel tanıtım sürümünde tek simülasyon en fazla {MAX_DEMO_DURATION_S:g} s'dir; "
            "120 s'lik tam koşu yerel sürümdedir."))
    spec = _spec(req.spec)
    try:
        result = engine.run_simulation(spec, req.model_dump())
        return SimulateOut.model_validate(result).model_dump()
    except (ValueError, OverflowError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _public_cfg(cfg: dict, *, duration_cap: float, dt_floor: float = 0.01) -> dict:
    cfg = dict(cfg)
    cfg.pop("spec", None)
    cfg.pop("csv", None)
    if "duration" in cfg and cfg["duration"] is not None:
        cfg["duration"] = min(float(cfg["duration"]), float(duration_cap))
    if "dt" in cfg and cfg["dt"] is not None:
        cfg["dt"] = max(float(cfg["dt"]), float(dt_floor))
    return cfg


@app.post("/api/compare")
def compare_endpoint(req: CompareIn) -> dict:
    cfg = req.model_dump()
    csv_text = cfg.pop("csv", "")
    spec = _spec(req.spec)
    cfg = _public_cfg(cfg, duration_cap=20.0, dt_floor=0.01)
    try:
        return compare_mod.compare(spec, cfg, csv_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/update")
def update_endpoint(req: UpdateIn) -> dict:
    cfg = req.model_dump()
    csv_text = cfg.pop("csv", "")
    params = cfg.pop("params", [])
    method = cfg.pop("method", "least_squares")
    holdout_csv = cfg.pop("holdout_csv", None)
    spec_dict = cfg.pop("spec", {})
    cfg = _public_cfg(cfg, duration_cap=8.0, dt_floor=0.01)
    try:
        return update_mod.estimate(spec_dict, cfg, csv_text, params, method=method,
                                   holdout_csv=holdout_csv)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/sweep")
def sweep_endpoint(req: SweepIn) -> dict:
    cfg = req.model_dump()
    spec_dict = cfg.pop("spec", {})
    cfg = _public_cfg(cfg, duration_cap=8.0, dt_floor=0.01)
    if cfg.get("mode") != "properties":
        cfg["count"] = min(int(cfg.get("count", 5)), 6)
    else:
        cfg["count"] = min(int(cfg.get("count", 11)), 25)
    try:
        return sweep_mod.sweep(spec_dict, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/dispersion")
def dispersion_endpoint(req: DispersionIn) -> dict:
    spec = _spec(req.spec)
    cfg = _public_cfg(req.model_dump(), duration_cap=10.0, dt_floor=0.01)
    n_runs = min(int(req.n_runs), 4)
    try:
        return engine.run_dispersion(spec, cfg, n_runs=n_runs, seed=req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/export/stl")
def export_stl(design: DesignIn) -> Response:
    spec = _spec(design)
    try:
        data = engine.build_stl(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=data, media_type="model/stl",
                    headers={"Content-Disposition": 'attachment; filename="openhydro_body.stl"'})


@app.post("/api/design/propulsion-mesh")
def design_propulsion_mesh(design: DesignIn) -> dict:
    from openhydro.design.mesh import propulsion_parts
    try:
        return {"parts": [{"name": k, "vertices": v.tolist(), "faces": t.tolist()}
                          for k, (v, t) in propulsion_parts(_spec(design))]}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/export/project", response_model=ProjectOut)
def export_project(design: DesignIn) -> JSONResponse:
    spec = _spec(design)
    try:
        doc = engine.project_document(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(content=doc,
                        headers={"Content-Disposition": 'attachment; filename="openhydro_project.json"'})


@app.get("/api/experiments/sample")
def sample_experiment(variant: str = "e1") -> Response:
    try:
        csv_text = _sample_csv(variant)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    fname = {"e1": "sample_e1.csv", "train": "sample_train.csv",
             "heldout": "sample_holdout.csv"}[variant]
    return Response(content=csv_text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


# ---- Genel tanıtım sürümünde bilinçli olarak kapalı kalan uçlar ----
_DISABLED = ("Bu işlem genel tanıtım sürümünde kapalıdır; OpenHydro'nun yerel "
             "sürümünde çalışır.")


@app.api_route("/api/import/stl", methods=["POST"])
def import_stl_disabled():
    raise HTTPException(status_code=503, detail=_DISABLED)


@app.api_route("/api/surrogate/predict", methods=["POST"])
def surrogate_disabled():
    raise HTTPException(status_code=503, detail=_DISABLED)


if os.environ.get("OPENHYDRO_LOCAL_STATIC") == "1":
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(BASE / "public"), html=True), name="public")
