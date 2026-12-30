"""Deney karsilastirma: deney CSV ayristirma ve sim-deneysel metrikler.

Deney bicimi docs/experiment_format.md: UTF-8 CSV, ilk gecerli satir baslik.
Zorunlu sutun t_s (s); istege bagli kanallar x_m, z_m, theta_rad (veya
theta_deg), u_mps. '#' ile baslayan satirlar yorum sayilir.

Yontem: simulasyon engine.run_simulation ile yeniden kosulur, seri deney
zaman eksenine dogrusal interpolasyonla aktarilir, ardindan kanal bazinda
NRMSE = RMSE / (max(ref) - min(ref)) ve R2 = 1 - SSres/SStot hesaplanir.
Metriklerin olcekleme ozelligi sayesinde birim secimi (theta rad/deg)
NRMSE ve R2'yi etkilemez; RMSE kanalin SI biriminde raporlanir.
"""
from __future__ import annotations

import math

import numpy as np

from .engine import run_simulation

TIME_COL = "t_s"
THETA_DEG_COL = "theta_deg"
CHANNEL_ALIASES: dict[str, str] = {
    "x_m": "x_m",
    "z_m": "z_m",
    "theta_rad": "theta_rad",
    "theta_deg": "theta_rad",
    "u_mps": "u_mps",
}
KNOWN_COLS = (TIME_COL,) + tuple(CHANNEL_ALIASES.keys())
CHANNEL_UNITS = {"x_m": "m", "z_m": "m", "theta_rad": "rad", "u_mps": "m/s"}


def parse_experiment(csv_text: str) -> dict:
    """Deney CSV metnini {t, channels, columns, n_rows} dict'ine cevirir.

    Hatalar ValueError ile; mesajlarda orijinal dosya satir numarasi gecer.
    Tarama tek gecis: baslik dogrulanir dogrulanmaz veri satirlari ayrica
    tutulmadan satir bazli sayilir (bellek ve GC baskisi icin onemli,
    arama donguleri her degerlendirmede cagirir).
    """
    header: list[str] | None = None
    header_ln = 0
    ncol = 0
    colvals: list[list[float]] = []
    row_lns: list[int] = []
    for ln, raw in enumerate(csv_text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            header = [c.lower() for c in cells]
            header_ln = ln
            ncol = len(header)
            if TIME_COL not in header:
                raise ValueError(
                    f"baslikta '{TIME_COL}' sutunu yok (bulunan: "
                    f"{', '.join(header)}) — satir {header_ln}"
                )
            if len(set(header)) != len(header):
                raise ValueError(
                    f"baslikta tekrarlanan sutun adi var — satir {header_ln}"
                )
            unknown = [h for h in header if h and h not in KNOWN_COLS]
            if unknown:
                raise ValueError(
                    f"bilinmeyen sutun: '{unknown[0]}' — satir {header_ln} "
                    f"(izinli: {', '.join(KNOWN_COLS)})"
                )
            if "theta_rad" in header and THETA_DEG_COL in header:
                raise ValueError(
                    "theta_rad ve theta_deg ayni dosyada birlikte olamaz — "
                    f"satir {header_ln}"
                )
            if not [h for h in header if h in CHANNEL_ALIASES]:
                raise ValueError(
                    "en az bir kanal gerekli: x_m, z_m, theta_rad/theta_deg, "
                    "u_mps"
                )
            colvals = [[] for _ in range(ncol)]
            continue
        if len(cells) != ncol:
            raise ValueError(
                f"satir {ln}: {len(cells)} sutun var, baslikta {ncol} — "
                f"virgul/decimal noktasi kontrol edin"
            )
        row_lns.append(ln)
        for j, cell in enumerate(cells):
            try:
                v = float(cell)
            except ValueError as exc:
                raise ValueError(
                    f"satir {ln}: sayi olmayan deger '{cell}'"
                ) from exc
            if not math.isfinite(v):
                raise ValueError(f"satir {ln}: sinir disi deger '{cell}'")
            colvals[j].append(v)

    if header is None:
        raise ValueError(f"bos deney dosyasi: baslik satiri yok (satir {header_ln})")
    n_rows = len(row_lns)
    if n_rows < 2:
        raise ValueError(f"en az 2 veri satiri gerekli ({n_rows} bulundu)")

    cols = np.array(colvals, dtype=float)
    t = cols[header.index(TIME_COL)]
    bad = np.nonzero(np.diff(t) <= 0.0)[0]
    if bad.size:
        ln = row_lns[int(bad[0]) + 1]
        raise ValueError(f"satir {ln}: '{TIME_COL}' artan olmali")

    channels: dict[str, np.ndarray] = {}
    for key in (h for h in header if h in CHANNEL_ALIASES):
        arr = cols[header.index(key)]
        if key == THETA_DEG_COL:
            channels["theta_rad"] = arr * (np.pi / 180.0)
        else:
            channels[CHANNEL_ALIASES[key]] = arr

    return {
        "t": t,
        "channels": channels,
        "columns": header,
        "n_rows": n_rows,
    }


def _aligned(spec, cfg: dict, csv_text: str) -> dict:
    """Simulasyonu deney zaman ekseniyle hizalar (compare + residual ortagi).

    Cikti: channels (kanal anahtarlari), t_c (kesisen deney zamani),
    exp/sim (hizalanmis kanal dizileri), t0/t1/n, meta.
    """
    exp = parse_experiment(csv_text)
    sim_cfg = {k: v for k, v in cfg.items() if k != "csv"}
    sim_cfg["max_points"] = 5000
    res = run_simulation(spec, sim_cfg, as_lists=False)

    t_s = np.asarray(res["t"], dtype=float)
    eta = np.asarray(res["eta"], dtype=float)
    nu = np.asarray(res["nu"], dtype=float)
    sim_chans = {
        "x_m": eta[:, 0],
        "z_m": eta[:, 2],
        "theta_rad": eta[:, 4],
        "u_mps": nu[:, 0],
    }

    t = exp["t"]
    t0 = float(max(t[0], t_s[0]))
    t1 = float(min(t[-1], t_s[-1]))
    if not t1 > t0:
        raise ValueError(
            f"deney ve simulasyon zaman aralari kesismiyor: "
            f"deney [{t[0]:.3f}, {t[-1]:.3f}] s, sim [{t_s[0]:.3f}, {t_s[-1]:.3f}] s"
        )
    mask = (t >= t0) & (t <= t1)
    n = int(np.count_nonzero(mask))
    if n < 3:
        raise ValueError(
            f"kesisen aralikta en az 3 deney noktasi gerekli ({n} bulundu)"
        )
    t_c = t[mask]
    exp_a = {k: np.asarray(v, dtype=float)[mask] for k, v in exp["channels"].items()}
    sim_a = {k: np.interp(t_c, t_s, sim_chans[k]) for k in exp_a}
    return {
        "channels": list(exp_a),
        "t_c": t_c,
        "exp": exp_a,
        "sim": sim_a,
        "t0": t0,
        "t1": t1,
        "n": n,
        "meta": res["meta"],
    }


def channel_metrics(ref: np.ndarray, pred: np.ndarray) -> dict:
    """Tek kanal metrikleri: rmse, nrmse (araliga normal), r2."""
    err = pred - ref
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rng = float(np.max(ref) - np.min(ref))
    nrmse = rmse / rng if rng > 1e-12 else None
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((ref - float(np.mean(ref))) ** 2))
    if rng > 1e-12 and ss_tot > 0:
        r2 = 1.0 - ss_res / ss_tot
    else:
        r2 = None
    return {"rmse": rmse, "nrmse": nrmse, "r2": r2}


def compare_residual(spec, cfg: dict, csv_text: str) -> tuple[np.ndarray, list[int]]:
    """Kanal normalize hata vektoru + kanal dilim sinirlari (least_squares).

    Her eleman (sim - deney) / kanal_araligi; kanal uzunluklari esit
    oldugundan 0.5*||r||^2, kanal NRMSE'lerinin ornek sayisi agirlikli
    toplamiyla monotondur. r/len ikilisi guncelleme aramasi icin kullanilir.
    """
    a = _aligned(spec, cfg, csv_text)
    parts: list[np.ndarray] = []
    lens: list[int] = []
    for key, e in a["exp"].items():
        d = a["sim"][key] - e
        rng = float(np.max(e) - np.min(e))
        if rng <= 1e-12:
            continue
        parts.append(d / rng)
        lens.append(int(len(d)))
    if not parts:
        raise ValueError('Parametre kestirimi için en az bir değişken referans kanalı gerekir.')
    return np.concatenate(parts), lens


def compare(spec, cfg: dict, csv_text: str, *, series: bool = True) -> dict:
    """Simulasyonu deney CSV'siyle karsilastirir (Faz 2c kabul ciktisi).

    cfg: SimulateIn alanlari ('csv' hariç); interpolasyon hassasiyeti icin
    max_points her kosuda 5000'e zorlanir. series=False: exp/sim serileri
    birakilir (parametre arama donguleri yalnizca metrik ister).
    """
    a = _aligned(spec, cfg, csv_text)
    t_c = a["t_c"]

    exp_out: dict = {"t": [float(v) for v in t_c]} if series else {}
    sim_out: dict = {"t": [float(v) for v in t_c]} if series else {}
    metrics: dict = {}
    for key, e in a["exp"].items():
        s = a["sim"][key]
        if series:
            exp_out[key] = [float(v) for v in e]
            sim_out[key] = [float(v) for v in s]
        metrics[key] = channel_metrics(e, s)

    scores = [m['nrmse'] for m in metrics.values() if m['nrmse'] is not None]
    model_error_pct = 100.0 * float(np.mean(scores)) if scores else None
    return {
        "channels": a["channels"],
        "exp": exp_out,
        "sim": sim_out,
        "metrics": metrics,
        "model_error_pct": model_error_pct,
        "overlap": {"t0": a["t0"], "t1": a["t1"], "n_points": a["n"]},
        "meta": a["meta"],
    }
