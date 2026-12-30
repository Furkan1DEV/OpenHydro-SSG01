"""İkili (binary) STL yazıcı: 3B baskı dışa aktarımı.

Biçim (standart ikili STL):
  80 bayt başlık (ASCII), uint32 üçgen sayısı,
  üçgen başına: float32 normal (3), float32 köşe (9), uint16 alan (0) = 50 bayt.

Üçgenlerin sarmalı mesh.body_mesh sözleşmesine uygundur (dışa doğru);
normaller köşelerden hesaplanır. API yanıtı ve dosya aynı bayt dizisini
kullanır.
"""
from __future__ import annotations

import struct

import numpy as np

_STL_DTYPE = np.dtype([
    ("normal", "<f4", 3),
    ("vertices", "<f4", (3, 3)),
    ("attr", "<u2"),
])


def stl_bytes(
    vertices: np.ndarray,
    triangles: np.ndarray,
    header: str = "OpenHydro binary STL",
) -> bytes:
    """(vertices, triangles) -> ikili STL baytları."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices (N,3) olmali")
    if t.ndim != 2 or t.shape[1] != 3:
        raise ValueError("triangles (M,3) olmali")
    if t.size and (t.min() < 0 or t.max() >= len(v)):
        raise ValueError("ucgen endeksi sinir disi")

    p0 = v[t[:, 0]]
    p1 = v[t[:, 1]]
    p2 = v[t[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norms, out=np.zeros_like(normals),
                        where=norms > 0.0)

    rec = np.zeros(len(t), dtype=_STL_DTYPE)
    rec["normal"] = normals.astype(np.float32)
    rec["vertices"] = np.stack([p0, p1, p2], axis=1).astype(np.float32)

    head = header.encode("ascii", errors="replace")[:80]
    head = head.ljust(80, b"\x00")
    return head + struct.pack("<I", len(t)) + rec.tobytes()


def write_stl(path, vertices, triangles, header: str = "OpenHydro binary STL") -> int:
    """STL dosyasına yazar; yazılan bayt sayısını döndürür."""
    data = stl_bytes(vertices, triangles, header=header)
    with open(path, "wb") as fh:
        fh.write(data)
    return len(data)
