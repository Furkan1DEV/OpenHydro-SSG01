"""Shared finite-input contract for API models (including untyped JSON specs)."""
from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, model_validator


def reject_nonfinite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("sayisal girdiler sonlu olmali (NaN/Infinity kabul edilmez)")
    if isinstance(value, dict):
        for item in value.values():
            reject_nonfinite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_nonfinite(item)
    return value


class FiniteModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _finite_json(cls, value):
        return reject_nonfinite(value)
