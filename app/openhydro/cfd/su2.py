"""SU2 8.5 RANS koprusu: 2B eksenel-simetrik INC_RANS (k-omega SST / SA).

Panel yontemi hizli tasarim icin kalir; bu modul yuksek dogruluk modudur.
Mevcut yapili eksenel-simetrik mesh (`openhydro.cfd.mesh`) SU2 ASCII v2
olarak yazilir, dogrulanmis `su2/cfg/s1c_rans_io.cfg` semasindan uretilen
config ile `SU2_CFD` arka planda calistirilir.

Dogrulanmis referans (bu makinede):
    torpido L=1.1 m, D=0.12 m, U=0.30 m/s, rho=1025, mu=1.08e-3 Pa.s
    15.717 hucre, 2000 iter, 12 thread -> 77 s
    SU2 Cd = 0.16770 | OpenFOAM simpleFoam Cd = 0.1676 (fark %0.06)

Kritik ayarlar: `TIME_MARCHING= NO`, `AXISYMMETRIC= YES`,
`LINEAR_SOLVER= BCGSTAB` (FGMRES 8.5'te uzun kosuda "subspace too large"
hatasi verir). Wedge mesh kullanilmaz (iraksiyor).

Is akislari is parcacigi (thread) icinde yurutulur; durum `_JOBS` sozlugunde
tutulur ve `get_job()` JSON-guvenli kopya dondurur. Bu modul FastAPI'ye
bagimli degildir (API katmani `openhydro/api/cfd.py`).
"""
from __future__ import annotations

import copy
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..design.spec import DesignSpec
from .mesh import _as_spec, build_mesh, to_su2_text

__all__ = [
    "find_su2",
    "su2_info",
    "build_su2_config",
    "history_payload",
    "start_job",
    "get_job",
    "list_jobs",
    "cancel_job",
    "job_root",
]

# --------------------------------------------------------------------- #
#  Sabitler (dogrulanmis referans kosusu)
# --------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SU2_RELATIVE = Path("tools") / "su2" / "bin" / "SU2_CFD.exe"
RHO_SEAWATER = 1025.0
NU_SEAWATER = 0.001080 / 1025.0
MU_SEAWATER = RHO_SEAWATER * NU_SEAWATER          # 1.07625e-3 Pa.s
T_INLET_K = 288.15
TURB_INTENSITY = 0.01
TURB_VISC_RATIO = 16.0
JOB_RETENTION_DAYS = 7
_POLL_S = 0.8
_SURFACE_MAX_POINTS = 400
_HISTORY_MAX_POINTS = 400

VALIDATION = {
    "case": "Torpido L=1.1 m, D=0.12 m, U=0.30 m/s, rho=1025 kg/m3, "
            "nu=1.05e-6 m2/s; 2B eksenel-simetrik, INC_RANS k-omega SST",
    "su2_cd": 0.16770,
    "openfoam_cd": 0.1676,
    "difference_pct": 0.06,
    "note": "SU2 8.5.0, referans ag 15.717 hucre, 2000 iter, BCGSTAB; "
            "OpenFOAM simpleFoam ayni kosulda Cd=0.1676.",
    "generic_mesh": {
        "cells": 57600,
        "n_normal": 90,
        "bl_layers": 20,
        "bl_growth": 1.2,
        "edge_sharpness": 0.8,
        "cd": 0.16775,
        "difference_pct": 0.09,
        "note": "OpenHydro kendi TFI mesh ureteci; 90 radyal, 20 BL, "
                "growth 1.2, keskinlik 0.8; 1500 iter, rms -9.37.",
    },
}

_DEFAULT_SOLVER = {
    "turbulence_model": "SST",
    "iterations": 1000,
    "cfl": 10.0,
    "muscl": True,
    "cfl_adapt": True,
    "conv_residual": -7.0,
    "threads": None,
}

# Is durumu (modul duzeyinde; API tek surec icinde paylasir).
_JOBS: dict[str, dict] = {}
_ACTIVE_JOB: str | None = None
_LOCK = threading.RLock()

_INFO_CACHE: dict | None = None
_INFO_LOCK = threading.Lock()


# --------------------------------------------------------------------- #
#  Binary kesif / bilgi
# --------------------------------------------------------------------- #
def _cpu_count() -> int:
    return max(1, int(os.cpu_count() or 1))


def default_threads() -> int:
    """Varsayilan OpenMP thread sayisi: min(12, cekirdek sayisi)."""
    return min(12, _cpu_count())


def find_su2() -> Path | None:
    """SU2_CFD calistirilabilirini sirasiyla arar.

    1) `OPENHYDRO_SU2_CFD` ortam degiskeni
    2) proje koku `tools/su2/bin/SU2_CFD.exe`
    3) PATH uzerindeki `SU2_CFD.exe` / `SU2_CFD`
    """
    env = os.environ.get("OPENHYDRO_SU2_CFD")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p.resolve()
    local = PROJECT_ROOT / SU2_RELATIVE
    if local.is_file():
        return local.resolve()
    for name in ("SU2_CFD.exe", "SU2_CFD"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    return None


def _read_version(exe: Path) -> str | None:
    """Binary'yi `--help` ile calistirip ilk satirdan surumu okur."""
    try:
        proc = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m = re.search(r"SU2\s+v?(\d+\.\d+\.\d+)", text)
    return m.group(1) if m else None


def su2_info() -> dict:
    """SU2 kurulum bilgisi + dogrulama referansi (TR mesajlar).

    SU2 yoksa `available=False` ve `install_hint` doner; API bunu 200
    olarak iletir.
    """
    global _INFO_CACHE
    with _INFO_LOCK:
        if _INFO_CACHE is not None:
            return copy.deepcopy(_INFO_CACHE)

    exe = find_su2()
    threads_max = _cpu_count()
    defaults = dict(_DEFAULT_SOLVER)
    defaults["threads"] = default_threads()

    if exe is None:
        info = {
            "available": False,
            "version": None,
            "executable": None,
            "threads_default": default_threads(),
            "threads_max": threads_max,
            "models": ["SST", "SA"],
            "defaults": defaults,
            "validation": dict(VALIDATION),
            "message": "SU2 bulunamadi. Yuksek dogruluk modu icin SU2 8.5.0 "
                       "kurun (scripts/setup_su2.ps1) veya OPENHYDRO_SU2_CFD "
                       "ortam degiskenini tanimlayin. Panel yontemi "
                       "calismaya devam eder.",
            "install_hint": "PowerShell: .\\scripts\\setup_su2.ps1",
        }
    else:
        version = _read_version(exe)
        try:
            rel = exe.resolve().relative_to(PROJECT_ROOT.resolve())
            exe_disp = str(rel).replace("\\", "/")
        except ValueError:
            exe_disp = str(exe)
        info = {
            "available": True,
            "version": version or "bilinmiyor",
            "executable": exe_disp,
            "threads_default": default_threads(),
            "threads_max": threads_max,
            "models": ["SST", "SA"],
            "defaults": defaults,
            "validation": dict(VALIDATION),
            "message": (f"SU2 {version or '(surum okunamadi)'} hazir: "
                        f"{exe_disp}. 2B eksenel-simetrik INC_RANS "
                        "(k-omega SST / SA) yuksek dogruluk modu."),
        }

    with _INFO_LOCK:
        _INFO_CACHE = copy.deepcopy(info)
    return info


def _reset_info_cache() -> None:
    """Testler/yeniden kurulum icin onbellegi temizler."""
    global _INFO_CACHE
    with _INFO_LOCK:
        _INFO_CACHE = None


# --------------------------------------------------------------------- #
#  SU2 config uretimi
# --------------------------------------------------------------------- #
def _fmt(value: float) -> str:
    return f"{float(value):.10g}"


def build_su2_config(
    spec,
    u_inf_m_s: float,
    iterations: int = 1000,
    cfl: float = 10.0,
    turbulence_model: str = "SST",
    muscl: bool = True,
    cfl_adapt: bool = True,
    conv_residual: float = -7.0,
    mesh_filename: str = "mesh.su2",
    stop_residual: float | None = None,
    cauchy_eps: float = 1e-6,
) -> str:
    """Dogrulanmis 2B eksenel-simetrik INC_RANS config metni uretir.

    `conv_residual` kullanicinin raporlama/yakinsama esigidir.
    `stop_residual` verilirse SU2'nin kendi erken durma esigi olarak yazilir;
    is parcacigi bunu cok dusuk tutup tam iterasyonu kosturur ve Cd
    stabilitesini kendisi denetler (erken durma Cd'yi oturmadan kesmesin).
    """
    ds = _as_spec(spec)
    L = float(ds.L)
    D = float(ds.D_max)
    u = float(u_inf_m_s)
    if not (0.05 <= u <= 20.0):
        raise ValueError("u_inf_m_s 0.05 - 20 m/s araliginda olmali")
    model = str(turbulence_model or "SST").strip().upper()
    if model not in ("SST", "SA"):
        raise ValueError("turbulence_model SST veya SA olmali")
    it = int(iterations)
    if not (1 <= it <= 100000):
        raise ValueError("iterations 1 - 100000 araliginda olmali")
    cfl = float(cfl)
    if not (0.0 < cfl <= 200.0):
        raise ValueError("cfl 0 - 200 araliginda olmali")
    res = float(conv_residual)
    if not (-14.0 <= res <= -2.0):
        raise ValueError("conv_residual -14 .. -2 araliginda olmali")
    stop_res = float(stop_residual) if stop_residual is not None else res
    if not (-20.0 <= stop_res <= -2.0):
        raise ValueError("stop_residual -20 .. -2 araliginda olmali")
    cauchy = float(cauchy_eps)
    if not (0.0 < cauchy <= 1.0):
        raise ValueError("cauchy_eps 0 - 1 araliginda olmali")


    area = math.pi * D * D / 4.0
    yesno = lambda flag: "YES" if flag else "NO"  # noqa: E731

    lines = [
        "%" * 78,
        "% OpenHydro SU2 8.5 - 2B eksenel-simetrik INC_RANS                 %",
        f"% Model: k-omega {model} | U={_fmt(u)} m/s | rho={_fmt(RHO_SEAWATER)}"
        " kg/m3 | nu=1.05e-6 m2/s %",
        "% Dogrulama: SU2 Cd=0.16770 / OpenFOAM 0.1676 (fark %0.06)          %",
        "%" * 78,
        "",
        "% ------------- PROBLEM DEFINITION -------------%",
        "SOLVER= INC_RANS",
        f"KIND_TURB_MODEL= {model}",
        "MATH_PROBLEM= DIRECT",
        "RESTART_SOL= NO",
        "AXISYMMETRIC= YES",
        "",
        "% ------------------- UNSTEADY -----------------%",
        "TIME_MARCHING= NO",
        "",
        "% ------------- FREESTREAM DEFINITION ----------%",
        f"INC_DENSITY_INIT= {_fmt(RHO_SEAWATER)}",
        f"INC_VELOCITY_INIT= ( {_fmt(u)}, 0.0, 0.0 )",
        f"FREESTREAM_TURBULENCEINTENSITY= {_fmt(TURB_INTENSITY)}",
        f"FREESTREAM_TURB2LAMVISCRATIO= {_fmt(TURB_VISC_RATIO)}",
        "",
        "% ----------------- VISCOSITY ------------------%",
        "VISCOSITY_MODEL= CONSTANT_VISCOSITY",
        f"MU_CONSTANT= {_fmt(MU_SEAWATER)}",
        "",
        "% ---------- REFERENCE VALUES (CD = Cd) -------%",
        f"REF_ORIGIN_MOMENT_X= {_fmt(L / 2.0)}",
        "REF_ORIGIN_MOMENT_Y= 0.0",
        "REF_ORIGIN_MOMENT_Z= 0.0",
        f"REF_LENGTH= {_fmt(L)}",
        f"REF_AREA= {area:.10f}",
        "",
        "% ------------ BOUNDARY CONDITIONS -------------%",
        "MARKER_HEATFLUX= ( wall, 0.0 )",
        "MARKER_SYM= ( axis )",
        f"MARKER_INLET= ( inlet, {_fmt(T_INLET_K)}, {_fmt(u)}, 1.0, 0.0, 0.0 )",
        "MARKER_OUTLET= ( outlet, 0.0 )",
        "MARKER_FAR= ( farfield )",
        "INC_INLET_TYPE= VELOCITY_INLET",
        "INC_OUTLET_TYPE= PRESSURE_OUTLET",
        "MARKER_MONITORING= ( wall )",
        "MARKER_PLOTTING= ( wall )",
        "",
        "% ------------- NUMERICAL METHOD ---------------%",
        "NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES",
        f"CFL_NUMBER= {_fmt(cfl)}",
        f"CFL_ADAPT= {yesno(cfl_adapt)}",
        "CFL_ADAPT_PARAM= ( 0.8, 1.1, 1.0, 100.0 )",
        f"ITER= {it}",
        "OBJECTIVE_FUNCTION= DRAG",
        "",
        "% ------------------- FLOW ---------------------%",
        "CONV_NUM_METHOD_FLOW= FDS",
        f"MUSCL_FLOW= {yesno(muscl)}",
        "SLOPE_LIMITER_FLOW= VENKATAKRISHNAN",
        "VENKAT_LIMITER_COEFF= 0.01",
        "TIME_DISCRE_FLOW= EULER_IMPLICIT",
        "",
        "% ----------------- TURBULENCE -----------------%",
        "CONV_NUM_METHOD_TURB= SCALAR_UPWIND",
        "MUSCL_TURB= NO",
        "SLOPE_LIMITER_TURB= VENKATAKRISHNAN",
        "TIME_DISCRE_TURB= EULER_IMPLICIT",
        "",
        "% --------------- LINEAR SOLVER ----------------%",
        "% Coklu-uzay (subspace) cozucu 8.5'te uzun kosuda hata verir;",
        "% bu nedenle dogrulanmis secim BCGSTAB.",
        "LINEAR_SOLVER= BCGSTAB",
        "LINEAR_SOLVER_PREC= LU_SGS",
        "LINEAR_SOLVER_ERROR= 1E-4",
        "LINEAR_SOLVER_ITER= 5",
        "",
        "% --------------- CONVERGENCE ------------------%",
        "% Erken durma kapatildi: tam iterasyon kosulur, yakinsama",
        "% ayrica Cd stabilitesi (son 50 iterasyon CV) ile denetlenir.",
        f"CONV_RESIDUAL_MINVAL= {_fmt(stop_res)}",
        "CONV_STARTITER= 10",
        "CONV_CAUCHY_ELEMS= 100",
        f"CONV_CAUCHY_EPS= {_fmt(cauchy)}",
        "",
        "% ---------------- INPUT/OUTPUT ----------------%",
        f"MESH_FILENAME= {mesh_filename}",
        "MESH_FORMAT= SU2",
        "TABULAR_FORMAT= CSV",
        "CONV_FILENAME= history",
        "RESTART_FILENAME= restart",
        "VOLUME_FILENAME= flow",
        "SURFACE_FILENAME= surface",
        "OUTPUT_WRT_FREQ= 500",
        "HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF)",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------- #
#  History (CSV) okuma
# --------------------------------------------------------------------- #
_HISTORY_KEYS = {
    "iter": ("inner_iter", "outer_iter"),
    "rms_p": ("rms[p]",),
    "rms_u": ("rms[u]",),
    "rms_k": ("rms[k]",),
    "rms_w": ("rms[w]",),
    "cd": ("cd",),
}


def _clean_header(name: str) -> str:
    return str(name).strip().strip('"').strip("'").strip()


def _to_float(text: str) -> float | None:
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _parse_history(path) -> dict:
    """SU2 history CSV'sini okur; yarim/bozuk satirlari atlar.

    Donus: `{iter, rms_p, rms_u, rms_k, rms_w, cd}` esit uzunlukta listeler.
    Gecersiz/NaN degerler `None` olur.
    """
    empty = {k: [] for k in _HISTORY_KEYS}
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return empty
    lines = [ln for ln in text.splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    if len(lines) < 2:
        return empty

    header = [_clean_header(h) for h in lines[0].split(",")]
    lower = [h.lower() for h in header]
    indices: dict[str, int | None] = {}
    for key, candidates in _HISTORY_KEYS.items():
        idx = None
        for cand in candidates:
            if cand in lower:
                idx = lower.index(cand)
                break
        indices[key] = idx

    out = {k: [] for k in _HISTORY_KEYS}
    ncols = len(header)
    for raw in lines[1:]:
        cells = raw.split(",")
        if len(cells) != ncols:
            continue                       # yarim/bozuk satir
        vals: dict[str, float | None] = {}
        broken = False
        for key, idx in indices.items():
            if idx is None:
                vals[key] = None
                continue
            txt = cells[idx].strip().strip('"')
            if txt == "":
                broken = True
                break
            v = _to_float(txt)
            if v is None and txt.lower() not in ("nan", "inf", "-inf", "+inf"):
                broken = True             # sayisal olmayan hucre
                break
            vals[key] = v
        if broken:
            continue
        for key in _HISTORY_KEYS:
            out[key].append(vals.get(key))
    return out


def _decimate_indices(n: int, max_points: int) -> list[int]:
    if n <= 0:
        return []
    if n <= max_points:
        return list(range(n))
    idx = np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
    return [int(i) for i in idx]


def history_payload(history: dict | None, max_points: int = 400) -> dict:
    """Grafik icin seyreltilmis, esit uzunlukta history listeleri.

    Erken irakisma grafigi bozmasin diye |CD| > 100 -> None.
    """
    keys = ("iter", "rms_p", "rms_u", "rms_k", "rms_w", "cd")
    if not history:
        return {k: [] for k in keys}
    n = min((len(history.get(k) or []) for k in keys), default=0)
    if n <= 0:
        return {k: [] for k in keys}
    idx = _decimate_indices(n, max(2, int(max_points)))
    out = {k: [] for k in keys}
    for i in idx:
        v = history["iter"][i]
        out["iter"].append(int(v) if v is not None and float(v).is_integer()
                           else (float(v) if v is not None else None))
        for key in ("rms_p", "rms_u", "rms_k", "rms_w"):
            val = history[key][i]
            out[key].append(float(val) if val is not None else None)
        cd = history["cd"][i]
        if cd is None or abs(float(cd)) > 100.0:
            out["cd"].append(None)
        else:
            out["cd"].append(float(cd))
    return out


# --------------------------------------------------------------------- #
#  Surface (VTU) okuma
# --------------------------------------------------------------------- #
_VTU_TYPES = {"Float32": ("f", 4), "Float64": ("d", 8), "Int32": ("i", 4),
              "Int64": ("q", 8), "UInt8": ("B", 1), "UInt64": ("Q", 8)}


def _vtu_arrays(raw: bytes) -> tuple[int, dict[str, tuple[list[float], int]]]:
    """VTU dosyasindan (appended-binary veya ASCII) ham dizileri okur."""
    mark = b"<AppendedData"
    hi = raw.find(mark)
    if hi >= 0:
        head = raw[:hi].decode("ascii", errors="replace")
        us = raw[hi:].find(b"_")
        if us < 0:
            return 0, {}
        blob = raw[hi + us + 1:]
        root = ET.fromstring(head + "</VTKFile>")
        piece = root.find("UnstructuredGrid").find("Piece")
        if piece is None:
            return 0, {}
        npts = int(piece.get("NumberOfPoints"))
        meta = []
        for parent in (piece.find("Points"), piece.find("PointData")):
            if parent is None:
                continue
            for da in parent.findall("DataArray"):
                off = da.get("offset")
                if off is None:
                    continue
                meta.append((da.get("Name") or "Points", da.get("type"),
                             int(da.get("NumberOfComponents", "1")), int(off)))
        blocks: dict[int, bytes] = {}
        for _, _typ, _comps, off in meta:
            if off in blocks:
                continue
            (ln,) = struct.unpack("<Q", blob[off:off + 8])
            blocks[off] = blob[off + 8:off + 8 + ln]
        data: dict[str, tuple[list[float], int]] = {}
        for name, typ, comps, off in meta:
            if typ not in _VTU_TYPES:
                continue
            code, sz = _VTU_TYPES[typ]
            block = blocks.get(off, b"")
            count = len(block) // sz
            vals = list(struct.unpack("<" + code * count, block[:count * sz]))
            data[name] = (vals, comps)
        return npts, data

    # --- ASCII (inline) VTU ---
    try:
        root = ET.fromstring(raw.decode("utf-8", errors="replace"))
    except ET.ParseError:
        return 0, {}
    grid = root.find("UnstructuredGrid")
    piece = grid.find("Piece") if grid is not None else None
    if piece is None:
        return 0, {}
    npts = int(piece.get("NumberOfPoints"))
    data = {}
    for parent in (piece.find("Points"), piece.find("PointData")):
        if parent is None:
            continue
        for da in parent.findall("DataArray"):
            name = da.get("Name") or "Points"
            comps = int(da.get("NumberOfComponents", "1"))
            vals: list[float] = []
            for token in (da.text or "").split():
                v = _to_float(token)
                if v is None:
                    continue
                vals.append(v)
            if vals:
                data[name] = (vals, comps)
    return npts, data


def _find_array(data: dict[str, tuple[list[float], int]], *names: str):
    lower = {k.lower(): k for k in data}
    for name in names:
        key = lower.get(name.lower())
        if key is not None:
            return data[key]
    return None


def _parse_surface_vtu(path) -> dict:
    """SU2 surface.vtu -> `{x_m, r_m, cp, cf, y_plus}` (x'e gore sirali).

    Appended-binary ve ASCII VTU desteklenir. Cf bilesenleri (x/y/z)
    varsa buyukluk (magnitude) alinir. En fazla 400 nokta doner.
    """
    empty = {"x_m": [], "r_m": [], "cp": [], "cf": [], "y_plus": []}
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError:
        return empty
    if not raw:
        return empty
    npts, data = _vtu_arrays(raw)
    if npts <= 0 or "Points" not in data:
        return empty

    pts, pcomps = data["Points"]
    if pcomps < 2:
        return empty
    xs = [float(v) for v in pts[0::pcomps]]
    rs = [float(v) for v in pts[1::pcomps]]
    n = min(npts, len(xs), len(rs))
    xs, rs = xs[:n], rs[:n]

    cp_arr = _find_array(data, "Pressure_Coefficient", "Cp")
    yp_arr = _find_array(data, "Y_Plus", "Yplus")

    cf: list[float | None] = [None] * n
    vec = _find_array(data, "Skin_Friction_Coefficient")
    if vec is not None:
        vals, comps = vec
        if comps <= 1:
            cf = [float(vals[i]) if i < len(vals) else None for i in range(n)]
        else:
            for i in range(min(n, len(vals) // comps)):
                seg = vals[i * comps:(i + 1) * comps]
                mag = math.sqrt(sum(float(v) ** 2 for v in seg))
                cf[i] = float(mag)
    else:
        comp_keys = []
        lower = {k.lower(): k for k in data}
        for suffix in ("_x", "_y", "_z"):
            key = lower.get(f"skin_friction_coefficient{suffix}")
            if key:
                comp_keys.append(data[key][0])
        if comp_keys:
            for i in range(min(n, min(len(c) for c in comp_keys))):
                cf[i] = float(math.sqrt(sum(float(c[i]) ** 2
                                            for c in comp_keys)))

    def _series(arr, i: int) -> float | None:
        if arr is None:
            return None
        vals, comps = arr
        if i >= len(vals):
            return None
        v = float(vals[i])
        return v if math.isfinite(v) else None

    rows = [(xs[i], rs[i], _series(cp_arr, i), cf[i], _series(yp_arr, i))
            for i in range(n)]
    rows.sort(key=lambda row: row[0])
    if len(rows) > _SURFACE_MAX_POINTS:
        idx = _decimate_indices(len(rows), _SURFACE_MAX_POINTS)
        rows = [rows[i] for i in idx]

    out = {k: [] for k in empty}
    for x, r, cp, cfv, yp in rows:
        out["x_m"].append(float(x))
        out["r_m"].append(float(r))
        out["cp"].append(cp)
        out["cf"].append(cfv)
        out["y_plus"].append(yp)
    return out


# --------------------------------------------------------------------- #
#  Is dizini / temizlik
# --------------------------------------------------------------------- #
def job_root() -> Path:
    return Path(tempfile.gettempdir()) / "openhydro_su2"


def _cleanup_old_jobs(days: int = JOB_RETENTION_DAYS) -> None:
    root = job_root()
    if not root.is_dir():
        return
    cutoff = time.time() - days * 86400.0
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    with _LOCK:
        active = _ACTIVE_JOB
    for entry in entries:
        if entry.name == active:
            continue
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _log_tail(path: Path, n: int = 20) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [ln.rstrip() for ln in lines[-n:] if ln.strip()]


def _error_from_log(lines: list[str], fallback: str) -> str:
    hits = [ln.strip() for ln in lines
            if re.search(r"\b(error|fatal|exception)\b", ln, re.IGNORECASE)]
    if hits:
        return hits[-1][:500]
    return fallback


def _empty_history() -> dict:
    return {k: [] for k in _HISTORY_KEYS}


# --------------------------------------------------------------------- #
#  Is parcacigi
# --------------------------------------------------------------------- #
def _run_worker(
    job_id: str,
    job_dir: Path,
    mesh: dict,
    config: str,
    iterations: int,
    conv_residual: float,
    threads: int,
    rho: float,
    u_inf: float,
    area: float,
) -> None:
    global _ACTIVE_JOB
    mesh_path = job_dir / "mesh.su2"
    cfg_path = job_dir / "run.cfg"
    hist_path = job_dir / "history.csv"
    surf_path = job_dir / "surface.vtu"
    log_path = job_dir / "run.log"
    proc: subprocess.Popen | None = None
    t0 = time.perf_counter()

    def _update(**kw) -> None:
        with _LOCK:
            st = _JOBS.get(job_id)
            if st is not None:
                st.update(kw)

    def _cancelled() -> bool:
        with _LOCK:
            st = _JOBS.get(job_id)
            return bool(st and st.get("_cancel_requested"))

    try:
        mesh_path.write_text(to_su2_text(mesh), encoding="utf-8")
        cfg_path.write_text(config, encoding="utf-8")
        _update(status="running", started_at=time.time())

        if _cancelled():
            _update(status="cancelled", progress=0.0, elapsed_s=0.0)
            return

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(int(threads))
        exe = find_su2()
        if exe is None:
            raise RuntimeError("SU2_CFD bulunamadi")

        with open(log_path, "wb") as logf:
            proc = subprocess.Popen(
                [str(exe), "run.cfg"],
                cwd=str(job_dir),
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            with _LOCK:
                st = _JOBS.get(job_id)
                if st is not None:
                    st["_proc"] = proc

            last = _empty_history()
            while True:
                if hist_path.exists():
                    last = _parse_history(hist_path)
                done = _iteration_count(last)
                elapsed = time.perf_counter() - t0
                progress = (100.0 * done / iterations) if iterations > 0 else 0.0
                progress = min(100.0, max(0.0, progress))
                eta = None
                if done > 0 and done < iterations:
                    eta = max(0.0, elapsed / done * (iterations - done))
                _update(
                    iterations_done=int(done),
                    elapsed_s=float(elapsed),
                    eta_s=(float(eta) if eta is not None else None),
                    progress=float(progress),
                    history=history_payload(last, _HISTORY_MAX_POINTS),
                )
                if proc.poll() is not None:
                    break
                time.sleep(_POLL_S)

        rc = int(proc.returncode)
        runtime = time.perf_counter() - t0
        if hist_path.exists():
            last = _parse_history(hist_path)       # nihai tam okuma

        if _cancelled():
            _update(status="cancelled", progress=100.0, elapsed_s=float(runtime),
                    eta_s=None,
                    iterations_done=int(_iteration_count(last)),
                    history=history_payload(last, _HISTORY_MAX_POINTS))
            return

        if rc != 0:
            tail = _log_tail(log_path)
            err = _error_from_log(
                tail,
                f"SU2 koşusu başarısız oldu (çıkış kodu {rc}). "
                "Mesh kalitesini veya CFL/iterasyon ayarlarını kontrol edin.")
            _update(status="failed", error=err, log_tail=tail,
                    elapsed_s=float(runtime), eta_s=None,
                    progress=float(min(100.0, 100.0 * _iteration_count(last)
                                       / max(iterations, 1))),
                    iterations_done=int(_iteration_count(last)),
                    history=history_payload(last, _HISTORY_MAX_POINTS))
            return

        # --- basarili cikis: sonuclari topla ---
        surface = _parse_surface_vtu(surf_path)
        it_done = int(_iteration_count(last))
        cds = [v for v in last["cd"]
               if v is not None and math.isfinite(float(v)) and abs(float(v)) <= 100.0]
        cd_last = float(cds[-1]) if cds else None
        cd_mean = float(sum(cds[-100:]) / len(cds[-100:])) if cds else None
        drag_n = (cd_mean * 0.5 * rho * u_inf * u_inf * area
                  if cd_mean is not None else None)
        rms_p_vals = [v for v in last["rms_p"] if v is not None]
        final_rms_p = float(rms_p_vals[-1]) if rms_p_vals else None
        yp_vals = [v for v in surface["y_plus"] if v is not None]
        y_plus_max = float(max(yp_vals)) if yp_vals else None

        last50 = cds[-50:]
        cv = None
        if len(last50) >= 10:
            mean50 = sum(last50) / len(last50)
            if abs(mean50) > 1e-12:
                var = sum((v - mean50) ** 2 for v in last50) / len(last50)
                cv = math.sqrt(var) / abs(mean50)
        cd_stable = cv is not None and cv < 0.01
        resid_ok = final_rms_p is not None and final_rms_p <= float(conv_residual)
        # Erken durma artik SU2'ye birakilmiyor: tam iterasyon kosulur ve
        # yakinsama hem artik hem Cd stabilitesi ile birlikte degerlendirilir.
        converged = bool(resid_ok and cd_stable)

        with _LOCK:
            warns = list((_JOBS.get(job_id) or {}).get("warnings") or [])
        if not cd_stable:
            cv_txt = f"%{cv * 100:.1f}" if cv is not None else "hesaplanamadi"
            warns.append(
                f"Cd tam oturmadi (son 50 iterasyon CV={cv_txt}); "
                "iterasyon sayisini artirin veya CFL'i dusurun.")
        elif not resid_ok:
            rms_txt = f"{final_rms_p:.2f}" if final_rms_p is not None else "-"
            warns.append(
                f"Artik hedefi saglanmadi (rms[P]={rms_txt}, "
                f"hedef {float(conv_residual):.1f}); iterasyon sayisini artirin.")

        result = {
            "cd": cd_mean,
            "cd_last": cd_last,
            "drag_n": (float(drag_n) if drag_n is not None else None),
            "converged": converged,
            "cd_stable": bool(cd_stable),
            "cd_cv": (float(cv) if cv is not None else None),
            "final_rms_p": final_rms_p,
            "iterations_done": it_done,
            "runtime_s": float(runtime),
            "mesh_cells": int(mesh.get("cells", {}).get("total", 0)),
            "y_plus_max": y_plus_max,
            "cp": {"x_m": surface["x_m"], "r_m": surface["r_m"],
                   "cp": surface["cp"]},
            "cf": {"x_m": surface["x_m"], "cf": surface["cf"]},
            "surface_points": int(len(surface["x_m"])),
        }
        _update(status=("converged" if converged else "completed"),
                progress=100.0, elapsed_s=float(runtime), eta_s=0.0,
                iterations_done=it_done, result=result, error=None,
                warnings=warns,
                history=history_payload(last, _HISTORY_MAX_POINTS),
                log_tail=_log_tail(log_path, 8))
    except Exception as exc:                      # noqa: BLE001 - is parcacigi
        tail = _log_tail(log_path)
        msg = f"SU2 koşusu başarısız oldu: {exc}"
        if _cancelled():
            _update(status="cancelled", error=None)
        else:
            _update(status="failed", error=msg, log_tail=tail,
                    elapsed_s=float(time.perf_counter() - t0), eta_s=None)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        with _LOCK:
            st = _JOBS.get(job_id)
            if st is not None:
                st.pop("_proc", None)
            if _ACTIVE_JOB == job_id:
                _ACTIVE_JOB = None


def _last_iter(history: dict) -> int:
    for v in reversed(history.get("iter") or []):
        if v is not None:
            return int(v)
    return 0


def _iteration_count(history: dict) -> int:
    """Tamamlanan iterasyon sayisi (SU2 Inner_Iter 0'dan baslar)."""
    return sum(1 for v in (history.get("iter") or []) if v is not None)


# --------------------------------------------------------------------- #
#  Genel API
# --------------------------------------------------------------------- #
def _job_snapshot(job_id: str) -> dict:
    st = _JOBS.get(job_id)
    if st is None:
        raise KeyError(job_id)
    with _LOCK:
        return {k: copy.deepcopy(v) for k, v in st.items()
                if not str(k).startswith("_")}


def get_job(job_id: str) -> dict:
    """Is durumunun JSON-guvenli kopyasi (yoksa KeyError)."""
    with _LOCK:
        if job_id not in _JOBS:
            raise KeyError(job_id)
        return _job_snapshot(job_id)


def list_jobs() -> list[dict]:
    """Son islerin kisa ozetleri (yeniden eskiye)."""
    with _LOCK:
        ids = list(_JOBS.keys())
        out = []
        for job_id in ids:
            st = _JOBS.get(job_id) or {}
            result = st.get("result") or {}
            out.append({
                "job_id": job_id,
                "status": st.get("status"),
                "progress": st.get("progress", 0.0),
                "iterations_done": st.get("iterations_done", 0),
                "iterations_target": st.get("iterations_target", 0),
                "elapsed_s": st.get("elapsed_s", 0.0),
                "cd": result.get("cd"),
                "mesh_cells": (st.get("mesh") or {}).get("cells", {}).get("total"),
                "started_at": st.get("started_at"),
            })
    out.sort(key=lambda item: item.get("started_at") or 0.0, reverse=True)
    return out


def cancel_job(job_id: str) -> dict:
    """Calisan isi durdurur; terminal durumdaki ise dokunmaz (KeyError yok)."""
    with _LOCK:
        st = _JOBS.get(job_id)
        if st is None:
            raise KeyError(job_id)
        if st.get("status") not in ("queued", "running"):
            return _job_snapshot(job_id)
        st["_cancel_requested"] = True
        st["status"] = "cancelled"
        st["eta_s"] = None
        proc = st.get("_proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
    return get_job(job_id)


def _new_job_id() -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(2).hex()
    return f"su2_{stamp}_{suffix}"


def start_job(spec, mesh_params: dict | None = None,
              solver_params: dict | None = None) -> dict:
    """Yeni SU2 kosusu baslatir ve ilk durum ozetini dondurur.

    Ayni anda tek aktif is: calisan is varsa `RuntimeError` (API 409).
    `mesh_params`: MeshIn alanlari (u_inf_m_s, local_face_size_m, ...).
    `solver_params`: turbulence_model, iterations, cfl, muscl, cfl_adapt,
    conv_residual, threads.
    """
    global _ACTIVE_JOB
    mp = dict(mesh_params or {})
    spv = dict(_DEFAULT_SOLVER)
    spv.update({k: v for k, v in (solver_params or {}).items()
                if v is not None or k == "threads"})

    ds = _as_spec(spec)
    u_inf = float(mp.get("u_inf_m_s", 1.8))
    iterations = int(spv["iterations"])
    if not (1 <= iterations <= 100000):
        raise ValueError("iterations 1 - 100000 araliginda olmali")
    conv_residual = float(spv["conv_residual"])
    threads = spv.get("threads")
    threads = default_threads() if threads is None else int(threads)
    threads = max(1, min(threads, _cpu_count()))

    _cleanup_old_jobs()

    job_id = _new_job_id()
    with _LOCK:
        if _ACTIVE_JOB is not None:
            active = _JOBS.get(_ACTIVE_JOB)
            if active is not None and active.get("status") in ("queued",
                                                              "running"):
                raise RuntimeError(
                    "Zaten bir SU2 koşusu çalışıyor "
                    f"({_ACTIVE_JOB}). Bitmesini bekleyin veya iptal edin.")
            _ACTIVE_JOB = None
        _ACTIVE_JOB = job_id
        _JOBS[job_id] = {
            "ok": True,
            "job_id": job_id,
            "status": "queued",
            "progress": 0.0,
            "iterations_done": 0,
            "iterations_target": iterations,
            "elapsed_s": 0.0,
            "eta_s": None,
            "history": _empty_history(),
            "result": None,
            "warnings": [],
            "error": None,
            "log_tail": [],
            "config": "",
            "mesh": {},
            "started_at": time.time(),
            "_proc": None,
            "_cancel_requested": False,
        }

    try:
        mesh = build_mesh(
            spec=ds,
            u_inf_m_s=u_inf,
            local_face_size_m=mp.get("local_face_size_m"),
            n_body_cells=mp.get("n_body_cells"),
            n_normal=int(mp.get("n_normal", 70)),
            bl_layers=int(mp.get("bl_layers", 12)),
            bl_growth=float(mp.get("bl_growth", 1.2)),
            first_layer_m=float(mp.get("first_layer_m", 4.0e-5)),
            edge_sharpness=float(mp.get("edge_sharpness", 0.5)),
            farfield_L=float(mp.get("farfield_L", 5.0)),
            preview_max_lines=8,
        )
        config = build_su2_config(
            ds,
            u_inf,
            iterations=iterations,
            cfl=float(spv["cfl"]),
            turbulence_model=str(spv["turbulence_model"]),
            muscl=bool(spv["muscl"]),
            cfl_adapt=bool(spv["cfl_adapt"]),
            conv_residual=conv_residual,
            mesh_filename="mesh.su2",
            stop_residual=-15.0,
            cauchy_eps=1e-10,
        )
    except Exception:
        with _LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB == job_id:
                _ACTIVE_JOB = None
        raise

    mesh_payload = {
        "cells": mesh["cells"],
        "quality": mesh["quality"],
        "y_plus": mesh["y_plus"],
        "warnings": list(mesh["warnings"]),
        "params": mesh["params"],
    }
    area = math.pi * float(ds.D_max) ** 2 / 4.0
    rho = RHO_SEAWATER

    job_dir = job_root() / job_id
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        with _LOCK:
            _JOBS.pop(job_id, None)
            if _ACTIVE_JOB == job_id:
                _ACTIVE_JOB = None
        raise

    with _LOCK:
        st = _JOBS[job_id]
        st["config"] = config
        st["mesh"] = mesh_payload
        st["warnings"] = list(mesh["warnings"])

    thread = threading.Thread(
        target=_run_worker,
        args=(job_id, job_dir, mesh, config, iterations, conv_residual,
              threads, rho, u_inf, area),
        name=f"su2-{job_id}",
        daemon=True,
    )
    thread.start()
    return get_job(job_id)
