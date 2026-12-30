"""OpenHydro ana görev referansı: SSG-01 sığ su gözlem aracı.

Bu tasarım, genel preset galerisinden ayrıdır. Raporun ana uygulama senaryosu
olarak 0-30 m sığ su gözlem görevini temsil eder; gerçek bir ürün veya basınç
gövdesi sertifikası değildir.
"""
from __future__ import annotations

import json
from pathlib import Path

def ssg01_spec() -> dict:
    """Return a fresh copy of the shared cross-tool reference specification."""
    source = Path(__file__).with_name("ssg01_reference.json")
    return json.loads(source.read_text(encoding="utf-8"))


SSG01_SCOPE = {
    "name": "SSG-01",
    "purpose": "0-30 m sığ su gözlem ve görüntüleme senaryosu",
    "length_m": (0.60, 1.00),
    "length_basis": "total assembly, including propeller and selected guard/duct",
    "diameter_m": (0.12, 0.16),
    "speed_m_s": (0.30, 1.20),
    "speed_basis": "through-water body-frame surge speed",
    "cruise_speed_m_s": 0.60,
    "maximum_design_speed_m_s": 1.20,
    "water": ("tatlı su", "deniz suyu"),
    "depth_m": (0.0, 30.0),
    "control": "dört kuyruk kanatçığı ve diferansiyel/vektörel itki simülasyonu",
}
