"""CFD paketi: eksenel simetrik kaynak panel yontemi + integral sinir katmani.

Tarayicida (FastAPI uzerinden) calisan hafif ama gercek sayisal bir
"CFD" modulu. Agir hacim cozucu degil; muhendislik mertebesi dogrulukta
surukleme kirilimini hizli verir (200 panel + 60x60 alan < 2 s).

SU2 8.5 entegrasyonu (yuksek dogruluk modu): `build_su2_config`,
`su2_info`, `start_job/get_job/cancel_job`.

Alt moduller:
  panels         : govde donusum yuzeyi -> N panel, kaynak siddeti, Ue/Cp
  boundary_layer : Thwaites (laminer) + Head (turbulent) integral yontemi
  solver         : run_cfd(...) orkestrasyonu
  post           : akinti alani (grid hiz/Cp) + streamlines
  mesh           : yapili eksenel-simetrik mesh + kalite metrikleri + SU2
  su2            : SU2_CFD RANS kosusu (config, is parcacigi, VTU okuma)
"""
from __future__ import annotations

from .mesh import build_mesh, to_su2_text
from .solver import run_cfd
from .custom_solver import run_custom_fv
from .su2 import (build_su2_config, cancel_job, find_su2, get_job,
                  history_payload, list_jobs, start_job, su2_info)

__all__ = [
    "run_cfd",
    "run_custom_fv",
    "build_mesh",
    "to_su2_text",
    "find_su2",
    "su2_info",
    "build_su2_config",
    "history_payload",
    "start_job",
    "get_job",
    "list_jobs",
    "cancel_job",
]
