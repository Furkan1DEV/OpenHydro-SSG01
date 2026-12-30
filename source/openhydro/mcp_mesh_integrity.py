"""Fail-closed 2D SU2 finite-volume mesh topology checks.

These are necessary mesh topology checks, not a replacement for solver mesh
quality, discretization-error / y+ review or physical CAD solid validity.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path


def inspect_su2_mesh(path: Path) -> dict:
    """Require a complete, consistently oriented 2D manifold mesh boundary."""
    lines = (line.strip() for line in path.open(encoding="utf-8-sig"))

    def line() -> str:
        for entry in lines:
            entry = entry.split("%", 1)[0].strip()
            if entry:
                return entry
        raise ValueError("Truncated 2D SU2 mesh")

    def read_header(expected: str) -> int:
        content = line()
        key, sep, value = content.partition("=")
        if not sep or key.strip().upper() != expected:
            raise ValueError(f"Expected SU2 {expected} header, got {content[:60]}")
        result = int(value.strip())
        if result < 1:
            raise ValueError(f"Invalid SU2 {expected} count")
        return result

    if read_header("NDIME") != 2:
        raise ValueError("Only 2D SU2 meshes are checked")
    elements = read_header("NELEM")
    if elements > 3_000_000:
        raise ValueError("Excessive mesh size for bounded inspection")
    element_nodes: list[tuple[int, ...]] = []
    edges = Counter()
    directed = Counter()
    for _ in range(elements):
        fields = [int(value) for value in line().split()]
        if not fields or fields[0] not in (5, 9):
            raise ValueError("Only 2D triangular and quadrilateral volume elements supported")
        size = 3 if fields[0] == 5 else 4
        if len(fields) not in (size + 1, size + 2):
            raise ValueError("Malformed SU2 cell record")
        vertices = tuple(fields[1:1 + size])
        if min(vertices) < 0 or len(set(vertices)) != size:
            raise ValueError("Degenerate SU2 cell node indices")
        element_nodes.append(vertices)
        for index in range(size):
            a, b = vertices[index], vertices[(index + 1) % size]
            edges[tuple(sorted((a, b)))] += 1
            directed[(a, b)] += 1

    points = read_header("NPOIN")
    if points > 4_000_000:
        raise ValueError("Excessive SU2 node count")
    coords = []
    for _ in range(points):
        fields = line().split()
        if len(fields) not in (2, 3):
            raise ValueError("Malformed SU2 2D point")
        x, y = float(fields[0]), float(fields[1])
        if not (float("-inf") < x < float("inf") and float("-inf") < y < float("inf")):
            raise ValueError("Nonfinite mesh coordinates")
        coords.append((x, y))
    boundary = Counter()
    markers = {}
    edge_direction_mismatch = 0
    for vertices in element_nodes:
        if max(vertices) >= points:
            raise ValueError("SU2 cell references undefined point")
        twice_area = sum(coords[vertices[i]][0] * coords[vertices[(i+1) % len(vertices)]][1]
                         - coords[vertices[(i+1) % len(vertices)]][0] * coords[vertices[i]][1]
                         for i in range(len(vertices)))
        if twice_area <= 1e-16:
            raise ValueError("Nonpositive, inverted or collapsed 2D cell")
    for key, count in edges.items():
        if count not in (1, 2):
            raise ValueError("Nonmanifold SU2 mesh edge (cell incidence > 2)")
        if count == 2:
            a, b = key
            if directed[(a, b)] != 1 or directed[(b, a)] != 1:
                edge_direction_mismatch += 1
    if edge_direction_mismatch:
        raise ValueError("Inconsistently oriented adjacent SU2 cells")

    for _ in range(read_header("NMARK")):
        tag_text = line()
        key, sep, tag = tag_text.partition("=")
        if key.strip().upper() != "MARKER_TAG" or not sep or not tag.strip():
            raise ValueError("Missing SU2 marker name")
        name = tag.strip()
        if name in markers:
            raise ValueError("Duplicate boundary marker")
        number = read_header("MARKER_ELEMS")
        markers[name] = number
        for _ in range(number):
            fields = [int(value) for value in line().split()]
            if len(fields) not in (3, 4) or fields[0] != 3:
                raise ValueError("Malformed 2D boundary line element")
            a, b = fields[1:3]
            if a == b or min(a, b) < 0 or max(a, b) >= points:
                raise ValueError("Invalid SU2 boundary node")
            boundary[tuple(sorted((a, b)))] += 1
    open_edges = {edge for edge, count in edges.items() if count == 1}
    if any(count != 1 for count in boundary.values()):
        raise ValueError("Duplicate boundary face in SU2 marker")
    if open_edges != set(boundary):
        raise ValueError("Unmarked/open boundary or marker edge not on domain boundary")
    degree = Counter()
    for a, b in open_edges:
        degree[a] += 1
        degree[b] += 1
    if any(deg != 2 for deg in degree.values()):
        raise ValueError("SU2 domain boundary is not a closed 2D loop")
    return {"accepted_topology": True, "dimensions": 2, "cells": elements,
            "points": points, "boundary_edges": len(open_edges), "markers": markers,
            "limitations": "Topology only; turbulence y+, skewness, GCI, and physical solid closure remain separate"}
