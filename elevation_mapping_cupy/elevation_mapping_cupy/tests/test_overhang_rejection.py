"""Overhang rejection: points seen under an overhang must not pull the overhang's cells down."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import cupy as cp

from elevation_mapping_cupy import ElevationMap, Parameter

SENSOR_Z = 1.0


def _make_map(enable_overhang_rejection: bool) -> ElevationMap:
    root = Path(__file__).resolve().parents[2]
    p = Parameter(
        use_chainer=False,
        weight_file=str(root / "config" / "core" / "weights.dat"),
        plugin_config_file=str(root / "config" / "core" / "plugin_config.yaml"),
    )
    p.resolution = 0.04
    p.map_length = 4.0
    p.max_ray_length = 4.0
    p.min_valid_distance = 0.25
    p.max_height_range = 2.0
    p.enable_drift_compensation = False
    p.enable_overlap_clearance = False
    p.enable_overhang_rejection = enable_overhang_rejection
    p.overhang_margin = 0.05
    p.overhang_max_age = 1.0
    p.update()
    return ElevationMap(p)


def _grid(xs, ys, z):
    x, y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)


def _beam_frame() -> np.ndarray:
    """World points of an H-beam-like overhang seen from the side by a sensor at (0, 0, SENSOR_Z).

    Flange top z = 0.40 over x in [1.0, 1.4]; the open pocket under it shows a web face at x = 1.2 and a pocket floor
    (z = 0.01) between the near edge and the web, outnumbering the top points as in the simulated camera.
    """
    ys = np.arange(-0.10, 0.101, 0.01)
    floor = _grid(np.arange(0.40, 0.99, 0.02), ys, 0.0)
    top = _grid(np.arange(1.005, 1.40, 0.02), ys, 0.40)
    web = np.concatenate([_grid([1.195], ys, z) for z in np.arange(0.05, 0.36, 0.01)])
    pocket = _grid(np.arange(1.005, 1.19, 0.005), ys, 0.01)
    return np.concatenate([floor, top, web, pocket]).astype(np.float32)


def _input(emap: ElevationMap, world_pts: np.ndarray) -> None:
    sensor_pts = world_pts - np.array([0.0, 0.0, SENSOR_Z], dtype=np.float32)
    R = np.eye(3, dtype=np.float32)
    t = np.array([0.0, 0.0, SENSOR_Z], dtype=np.float32)
    emap.input_pointcloud(sensor_pts, ["x", "y", "z"], R, t, 0.0, 0.0)


def _cell(emap: ElevationMap, x: float, y: float):
    res = emap.resolution
    n = emap.cell_n
    col = int(np.floor((x - float(emap.center[0])) / res + 0.5 * (n - 1) + 0.5))
    row = int(np.floor((y - float(emap.center[1])) / res + 0.5 * (n - 1) + 0.5))
    return float(emap.elevation_map[0, row, col]), float(emap.elevation_map[2, row, col])


def _pocket_heights(emap: ElevationMap):
    # Cells fully under the flange, between the near edge (x = 1.0) and the web (x = 1.2).
    return [_cell(emap, x, 0.0) for x in (1.06, 1.10, 1.14, 1.18)]


def test_legacy_map_lowers_cells_under_an_overhang():
    emap = _make_map(enable_overhang_rejection=False)
    for _ in range(5):
        _input(emap, _beam_frame())
    heights = [h for h, valid in _pocket_heights(emap) if valid > 0.5]
    assert heights, "pocket cells should be mapped"
    assert min(heights) < 0.30, heights


def test_overhang_rejection_keeps_the_overhang_top():
    emap = _make_map(enable_overhang_rejection=True)
    for _ in range(5):
        _input(emap, _beam_frame())
    for h, valid in _pocket_heights(emap):
        assert valid > 0.5
        assert abs(h - 0.40) < 0.02, h
    # Open floor in front of the beam is unaffected.
    h, valid = _cell(emap, 0.70, 0.0)
    assert valid > 0.5 and abs(h) < 0.02


def test_stale_overhang_stops_rejecting_points():
    emap = _make_map(enable_overhang_rejection=True)
    # A box top at z = 0.50 over x in [0.80, 0.88], observed once.
    ys = np.arange(-0.10, 0.101, 0.01)
    _input(emap, _grid(np.arange(0.805, 0.88, 0.01), ys, 0.50).astype(np.float32))
    # Floor behind it: the rays pass about 0.3 m under the box top.
    behind = _grid(np.arange(1.185, 1.22, 0.01), ys, 0.0).astype(np.float32)
    _input(emap, behind)
    assert _cell(emap, 1.20, 0.0)[1] < 0.5, "occluded floor point must be rejected while the box is fresh"
    # The box is not seen again (it moved away): after overhang_max_age the floor is mapped.
    for _ in range(12):
        emap.update_time()
    _input(emap, behind)
    h, valid = _cell(emap, 1.20, 0.0)
    assert valid > 0.5 and abs(h) < 0.02


def test_frame_top_is_reset_each_frame():
    emap = _make_map(enable_overhang_rejection=True)
    _input(emap, _beam_frame())
    assert bool(cp.isinf(emap.frame_top).sum() > 0)
    finite = emap.frame_top[cp.isfinite(emap.frame_top)]
    assert float(-finite.min()) <= 0.40 + 1e-4
