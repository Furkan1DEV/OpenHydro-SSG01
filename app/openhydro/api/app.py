"""FastAPI uygulamasi: tasarim/simulasyon servisleri + WebSocket akisi.

Calistirma (repo kokunden):
    python -m uvicorn openhydro.api.app:app --reload
    -> http://127.0.0.1:8000/docs  (Swagger)

Ucuncu parti arayuz (openhydro/ui, Vite gelistirme sunucusu) icin CORS
aciktir; uretimde `ui/dist` varsa kokten statik yayinlanir.
Fizik/kabul: her ucun sonucu cekirdekle birebir aynidir (tests/test_api.py).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from . import demo, engine
from .compare import compare as run_compare
from .schemas import (
    CompareIn,
    CompareOut,
    DesignIn,
    DispersionIn,
    ProjectOut,
    ProfileOut,
    PropertiesOut,
    SimulateIn,
    SimulateOut,
    SurrogatePredictIn,
    SurrogatePredictOut,
    SweepIn,
    SweepOut,
    UpdateIn,
    UpdateOut,
)
from .sweep import sweep as run_sweep
from .update import estimate as run_estimate
from .workload import run_admitted
from .local_security import LocalBrowserBoundary

# Only genuinely absent optional modules are skipped. A broken dependency
# inside an installed router must fail visibly instead of silently hiding APIs.
try:  # pragma: no cover - modul varligina bagli
    from .optimize import router as optimize_router
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name != f"{__package__}.optimize":
        raise
    optimize_router = None  # type: ignore[assignment]
try:  # pragma: no cover - modul varligina bagli
    from .cfd import router as cfd_router
except ModuleNotFoundError as exc:  # pragma: no cover
    if exc.name != f"{__package__}.cfd":
        raise
    cfd_router = None  # type: ignore[assignment]

API_VERSION = "0.2.0"

app = FastAPI(
    title="OpenHydro API",
    version=API_VERSION,
    description="Sualti araci tasarim + 6-DOF simulasyon servisleri "
                "(cekirdek: openhydro.core, tasarim: openhydro.design).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LocalBrowserBoundary)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError):
    # Pydantic errors may contain NaN/Infinity or ValueError objects in
    # input/ctx. Never echo these through the strict JSON response encoder.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
        for e in exc.errors()
    ]})

# Opsiyonel router'lar (varsa) baglanir.
if optimize_router is not None:  # pragma: no cover
    app.include_router(optimize_router)
if cfd_router is not None:  # pragma: no cover
    app.include_router(cfd_router)


def _spec(design: DesignIn):
    try:
        return engine.spec_from_dict(design.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _run_simulation(spec, cfg):
    """Both transports reject diverged/nonfinite outputs before streaming."""
    try:
        result = run_admitted(engine.run_simulation, spec, cfg)
        return SimulateOut.model_validate(result).model_dump()
    except (ValueError, OverflowError, FloatingPointError) as exc:
        raise HTTPException(status_code=422, detail="Simülasyon girdisi/sonucu geçersiz veya sayısal çözüm ıraksadı.") from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": API_VERSION, "name": "OpenHydro"}


@app.get('/api/ml/holdout-v3')
def ml_holdout_v3() -> dict:
    source = 'data/surrogate/SSG01_LOCKED_HOLDOUT16_V3_AUDIT_20261203_v1/receipt.json'
    expected = 'e42b4caeb4f8b00bcd3bc85c7a2898c875e142f70e94fb2990550fb6baaee02f'
    try:
        raw = (Path(__file__).resolve().parents[2] / source).read_bytes()
    except OSError as exc:
        raise HTTPException(503, 'Kör test makbuzu okunamadı.') from exc
    if hashlib.sha256(raw).hexdigest() != expected:
        raise HTTPException(503, 'Kör test makbuzunun sürümü eşleşmiyor.')
    return {**json.loads(raw), 'receipt_path': source, 'receipt_sha256': expected}


@app.get("/api/ml/pilot")
def ml_pilot() -> dict:
    """Read-only report for the current 12-second, geometry-grouped pilot."""
    path = (Path(__file__).resolve().parents[2]
            / "data/surrogate/SSG01_PILOT_LOGO_20261028/pilot_model_metrics.json")
    if not path.is_file():
        raise HTTPException(status_code=503, detail="ML pilot metrik dosyası bulunamadı.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=503, detail="ML pilot metrik dosyası okunamadı.") from exc
    metadata = raw.get("metadata", {})
    training = metadata.get("training_configuration", {})
    features = raw.get("features", training.get("features", []))
    targets = raw.get("targets", training.get("targets", []))
    study_path = path.parent.parent / "SSG01_COMBINED_DIGITAL_PILOT_20261108/dive_depth_evidence_20261113.json"
    dive_study = None
    if study_path.is_file():
        try:
            dive_study = json.loads(study_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass  # The archived follow-up is optional for the original pilot endpoint.
    return {
        "status": metadata.get("model_status", "provisional"),
        "dataset_version": metadata.get("dataset_version"),
        "rows": metadata.get("rows"),
        "geometry_groups": metadata.get("geometry_groups"),
        "validation": metadata.get("validation"),
        "label_scope": metadata.get("label_scope"),
        "dataset_sha256": metadata.get("dataset_sha256"),
        "feature_count": len(features),
        "targets": targets,
        "models": raw.get("models", {}),
        "limits": metadata.get("known_limits", []),
        "excluded_claims": metadata.get("excluded_claims", []),
        "dive_study": dive_study,
    }


@app.get("/api/evidence/delivery")
def delivery_evidence() -> dict:
    """Frozen, source-hash-checked results; no training or solver side effects."""
    from .delivery_evidence import load_delivery_evidence
    try:
        return load_delivery_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Teslim kanıtı eksik veya hash denetimi başarısız.") from exc


@app.get("/api/evidence/decisions")
def decision_evidence() -> dict:
    """Frozen design-selection studies and one replayable list."""
    from .decision_evidence import load_decision_evidence
    try:
        return load_decision_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Tasarım seçimi kanıtı eksik veya kimlik denetimi başarısız.") from exc


@app.get("/api/evidence/engineering")
def engineering_evidence() -> dict:
    """Current versioned CAD facts; never a hardware/solver release."""
    from openhydro.design.engineering_evidence import load_engineering_evidence
    try:
        return load_engineering_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Güncel mühendislik kanıtı eksik veya kimlik denetimi başarısız.") from exc


@app.get("/api/evidence/hardware")
def hardware_evidence() -> dict:
    """Frozen H01 snapshot, deliberately separate from historical CFD/ML."""
    from .hardware_evidence import load_hardware_evidence
    try:
        return load_hardware_evidence()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="H01 kanıtı eksik veya hash denetimi başarısız.") from exc


@app.get("/api/design/presets")
def design_presets() -> dict:
    """Hazir tasarim ornekleri (Faz 2 preset + galeri contract).

    Yeni contract: her preset icin name/label/hint + description,
    category, target_speed_m_s, recommended_thrust_n ve thumbnail
    (48 nokta [x_norm, r_m]). Eski `label`/`hint` alanlari korunur;
    `preset_meta_list` yoksa eski govdeye dusulur.
    """
    from ..design import PRESET_META
    try:
        from ..design import preset_meta_list
        return {"presets": preset_meta_list()}
    except ImportError:  # pragma: no cover - eski surum geri uyumlulugu
        return {"presets": [
            {"name": name, "label": PRESET_META[name]["label"],
             "hint": PRESET_META[name]["hint"]}
            for name in ("torpido", "gozlem", "planor")
        ]}


@app.get("/api/design/preset/{name}")
def design_preset(name: str) -> dict:
    """Preset spec + hesaplanan ozellikler (trimli, suya atilabilir)."""
    from ..design import preset_spec_trimmed
    try:
        spec = preset_spec_trimmed(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"spec": spec.to_dict(),
            "properties": engine.compute_properties(spec)}


@app.post("/api/design/balance")
def design_balance(design: DesignIn) -> dict:
    """Verilen tasarimi dengeler: notr balast + tam boyuna trim."""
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
    """Profil kesiti: canli 3B onizleme (slider guncellemeleri icin hafif)."""
    spec = _spec(design)
    try:
        return engine.design_profile(spec, n_points=n_points)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/simulate", response_model=SimulateOut)
def simulate(req: SimulateIn) -> dict:
    spec = _spec(req.spec)
    try:
        return _run_simulation(spec, req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/dispersion")
def dispersion(req: DispersionIn) -> dict:
    """Monte-Carlo dagilim kosusu (belirsizlik altinda sonuclar)."""
    spec = _spec(req.spec)
    try:
        return run_admitted(engine.run_dispersion, spec, req.model_dump(),
                                     n_runs=req.n_runs, seed=req.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/surrogate/predict", response_model=SurrogatePredictOut)
def surrogate_predict(req: SurrogatePredictIn) -> dict:
    """Egitilmis vekil modelden 8 hedef tahmini (simulasyonsuz).

    Cevap: tahmin + yaklasik %95 bant + OOD denetimi (egitim araligi
    disindaki girdiler). ood bos degilse tahmin karar destekidir,
    motor kontrolu zorunludur (rapor 7.5).
    """
    import time

    spec = _spec(req.spec)
    try:
        t0 = time.perf_counter()
        out = engine.assess_surrogate(spec, req.thrust_n)
        wall = time.perf_counter() - t0
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    bundle = engine.surrogate_bundle()
    return {**out,
            "meta": {"best": bundle["best"],
                     "wall_time_s": wall,
                     "n_samples": bundle["meta"]["n_samples"],
                     "interval": bundle["meta"].get("interval")}}


@app.post("/api/export/stl")
def export_stl(design: DesignIn) -> Response:
    spec = _spec(design)
    try:
        data = engine.build_stl(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="model/stl",
        headers={"Content-Disposition":
                 'attachment; filename="openhydro_body.stl"'},
    )


@app.post("/api/import/stl")
async def import_stl_endpoint(request: Request, n_stations: int = 61) -> dict:
    """Harici STL dosyasini govde olarak yukler (ham bayt govdesi).

    Yanit: istatistik (hacim/alan/kapalilik) + esdeger donel govde
    parametreleri + uyum sapmalari + goruntuleme donusumu. Boylece
    parametreli tasarim/simulasyon/vekil model ayni cekirdek uzerinde
    dis geometriyle de calisir (yaklasiklik sapma raporunda).
    """
    # Bound the raw upload while streaming; do not trust Content-Length.
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="STL dosyasi en fazla 20 MiB olabilir")
        data.extend(part)
    if not data:
        raise HTTPException(status_code=422, detail="bos STL dosyasi")
    try:
        return engine.import_stl(bytes(data), n_stations=n_stations)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post('/api/design/propulsion-mesh')
def design_propulsion_mesh(design: DesignIn) -> dict:
    from ..design.mesh import propulsion_parts
    try:
        return {'parts': [{'name': k, 'vertices': v.tolist(), 'faces': t.tolist()}
                          for k, (v, t) in propulsion_parts(_spec(design))]}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/export/project", response_model=ProjectOut)
def export_project(design: DesignIn) -> JSONResponse:
    spec = _spec(design)
    try:
        doc = engine.project_document(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return JSONResponse(
        content=doc,
        headers={"Content-Disposition":
                 'attachment; filename="openhydro_project.json"'},
    )


@app.post("/api/compare", response_model=CompareOut)
def compare_endpoint(req: CompareIn) -> dict:
    """Deney CSV'yi gecerli tasarim + sim ayarlariyla karsilastirir (Faz 2c)."""
    cfg = req.model_dump()
    csv_text = cfg.pop("csv")
    spec = _spec(req.spec)
    try:
        return run_admitted(run_compare, spec, cfg, csv_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/update", response_model=UpdateOut)
def update_endpoint(req: UpdateIn) -> dict:
    """Parametre kestirimi: once/sonra model hatasi (Faz 2 + Faz 5 held-out)."""
    cfg = req.model_dump()
    csv_text = cfg.pop("csv")
    params = cfg.pop("params")
    method = cfg.pop("method")
    holdout_csv = cfg.pop("holdout_csv")
    spec_dict = cfg.pop("spec")
    try:
        return run_admitted(run_estimate, spec_dict, cfg, csv_text, params,
                            method=method, holdout_csv=holdout_csv)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/sweep", response_model=SweepOut)
def sweep_endpoint(req: SweepIn) -> dict:
    """Tek tasarim alanini tarar: ozellik tablosu / simulasyon ozetleri (Faz 2d)."""
    cfg = req.model_dump()
    spec_dict = cfg.pop("spec")
    try:
        return run_admitted(run_sweep, spec_dict, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/experiments/sample")
def sample_experiment(variant: str = "e1") -> Response:
    """Ornek deney CSV'si (sentetik, tohumlu uretim: openhydro.api.demo).

    variant: e1 (varsayilan) | train | heldout — Faz 5 egitim/held-out bolme.
    """
    try:
        csv_text = demo.demo_experiment_csv(variant)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    fname = {"e1": "sample_e1.csv", "train": "sample_train.csv",
             "heldout": "sample_holdout.csv"}[variant]
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition":
                 f'attachment; filename="{fname}"'},
    )


@app.websocket("/ws/simulate")
async def ws_simulate(ws: WebSocket) -> None:
    """Simulasyon akisi: istek -> hesap -> parca parca sonuc -> done.

    Istek:  {"type": "simulate", "spec": {...}, "duration": ..., ...}
    Yanit:  {"type": "progress"|"result"|"chunk"|"done"|"error", ...}
    """
    await ws.accept()
    try:
        raw = await ws.receive_text()
        if len(raw) > 1_000_000:
            raise ValueError("WebSocket istegi en fazla 1000000 karakter olabilir")
        msg = json.loads(raw)
        if not isinstance(msg, dict):
            raise ValueError("simulasyon mesaji JSON nesnesi olmali")
        if msg.get("type") != "simulate":
            await ws.send_text(json.dumps(
                {"type": "error", "detail": "beklenen mesaj tipi: simulate"}))
            return

        req = SimulateIn.model_validate({k: v for k, v in msg.items() if k != "type"})
        cfg = req.model_dump()
        spec = _spec(req.spec)

        await ws.send_text(json.dumps({"type": "progress",
                                       "phase": "compute"}))
        result = await asyncio.to_thread(_run_simulation, spec, cfg)

        await ws.send_text(json.dumps({"type": "result",
                                       "meta": result["meta"]}))
        n = len(result["t"])
        chunk = max(1, n // 10)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            await ws.send_text(json.dumps({
                "type": "chunk",
                "t": result["t"][start:end],
                "eta": result["eta"][start:end],
                "quat": result["quat"][start:end],
                "nu": result["nu"][start:end],
                "energy": result["energy"][start:end],
            }))
            await asyncio.sleep(0)
        await ws.send_text(json.dumps({"type": "done"}))
    except HTTPException as exc:
        await ws.send_text(json.dumps({"type": "error",
                                       "detail": str(exc.detail)}))
    except WebSocketDisconnect:
        return
    except (ValueError, KeyError, TypeError, AttributeError,
            json.JSONDecodeError) as exc:
        await ws.send_text(json.dumps({"type": "error", "detail": str(exc)}))
    except Exception as exc:  # noqa: BLE001 - ws'yi yikmadan hata don
        await ws.send_text(json.dumps({"type": "error", "detail": str(exc)}))
    finally:
        try:
            await ws.close()
        except RuntimeError:
            pass


# Uretimde arayuz derlemesi (openhydro/ui/dist) kokten yayinlanir;
# gelistirme modunda Vite ayri porttan calisir (yukaridaki CORS).
_ui_dist = Path(__file__).resolve().parent.parent / "ui" / "dist"
if _ui_dist.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=str(_ui_dist), html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("openhydro.api.app:app", host="127.0.0.1", port=8000)
