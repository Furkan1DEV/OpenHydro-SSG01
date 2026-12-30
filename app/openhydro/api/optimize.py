"""Tasarim optimizasyonu ucu: POST /api/design/optimize.

UI "Optimize et" dugmesi bu uca ``spec`` + ``free_vars`` gonderir; sunucu
kutle kisiti altinda amaci minimize eden geometriyi dondurur. Hesaplama
yalnizca ozellik (properties) seviyesindedir; simulasyon kosulmaz.

Sozlesme (birebir):
    req  = {"spec": {...}, "objective": "min_drag", "target_speed_m_s": 1.8,
            "free_vars": [{"name": "L", "min": 0.7, "max": 1.3}],
            "mass_tolerance": 0.01, "max_iter": 60}
    resp = openhydro.design.optimize.optimize_design(...) ciktisi

Bos ``free_vars`` -> 400 + Turkce mesaj. Diger girdi hatalari da 400.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import Field
from .validation import FiniteModel

from ..design.optimize import OBJECTIVES, optimize_design

router = APIRouter(tags=["design"])


class FreeVarIn(FiniteModel):
    """Serbest tasarim alani: ad + arama araligi (SI)."""
    name: str = Field(min_length=1)
    min: float
    max: float


class OptimizeIn(FiniteModel):
    """Optimizasyon istegi: mevcut spec + amac + serbest alanlar."""
    spec: dict = Field(default_factory=dict)
    objective: str = "min_drag"
    target_speed_m_s: float = Field(default=1.8, gt=0.0)
    free_vars: list[FreeVarIn] = Field(default_factory=list)
    mass_tolerance: float = Field(default=0.01, ge=0.0, le=1.0)
    max_iter: int = Field(default=12, ge=1, le=500)


@router.post("/api/design/optimize")
def optimize_endpoint(req: OptimizeIn) -> dict:
    """Kutle kisiti altinda en iyi geometriyi arar (simulasyonsuz)."""
    if not req.free_vars:
        raise HTTPException(
            status_code=400,
            detail="En az bir serbest tasarım alanı seçmelisiniz "
                   "(free_vars boş olamaz).",
        )
    if req.objective not in OBJECTIVES:
        raise HTTPException(
            status_code=400,
            detail=f"Bilinmeyen amaç '{req.objective}' "
                   f"(izinli: {', '.join(OBJECTIVES)}).",
        )
    try:
        return optimize_design(
            req.spec,
            objective=req.objective,
            free_vars=[v.model_dump() for v in req.free_vars],
            target_speed_m_s=req.target_speed_m_s,
            mass_tolerance=req.mass_tolerance,
            max_iter=min(req.max_iter, 12),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


__all__ = ["router"]
