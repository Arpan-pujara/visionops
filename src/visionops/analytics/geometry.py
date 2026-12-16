"""Polygon geometry helpers (vectorised ray casting)."""

from __future__ import annotations

import numpy as np


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd rule. points (N,2), polygon (M,2) -> bool (N,). Boundary counts as inside-ish
    (numerically unstable on exact edges, which is fine for pixel data)."""
    if len(points) == 0:
        return np.zeros((0,), dtype=bool)
    x, y = points[:, 0:1], points[:, 1:2]  # (N,1)
    x1, y1 = polygon[:, 0], polygon[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_int = (x2 - x1) * (y - y1) / (y2 - y1) + x1
    inside = crosses & (x < x_int)
    return (inside.sum(axis=1) % 2).astype(bool)


def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    return bool(points_in_polygon(np.array([[x, y]], dtype=np.float64), polygon)[0])
