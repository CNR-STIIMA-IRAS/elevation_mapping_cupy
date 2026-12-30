"""Cell-top filter: riser points in a step-edge cell must not pull the upper tread's height down."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from elevation_mapping_cupy import ElevationMap, Parameter

SENSOR_Z = 1.0
STEP_X = 1.02  # riser in the middle of the cell x in [1.00, 1.04]
STEP_H = 0.14


def _make_map(enable_cell_top_filter: bool) -> ElevationMap:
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
    p.enable_cell_top_filter = enable_cell_top_filter
    p.cell_top_margin = 0.05
    p.update()
    return ElevationMap(p)


def _grid(xs, ys, z):
    x, y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)


def _step_frame() -> np.ndarray:
    """A stair step seen from the front by a sensor at (0, 0, SENSOR_Z): lower tread, riser face, upper tread.

    The riser faces the sensor, so its points outnumber the tread points in the cell that straddles the edge.
    """
    ys = np.arange(-0.10, 0.101, 0.01)
    lower = _grid(np.arange(0.60, STEP_X, 0.01), ys, 0.0)
    riser = np.concatenate([_grid([STEP_X], ys, z) for z in np.arange(0.005, STEP_H, 0.005)])
    upper = _grid(np.arange(STEP_X + 0.005, 1.40, 0.01), ys, STEP_H)
    return np.concatenate([lower, riser, upper]).astype(np.float32)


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


def test_legacy_map_smears_the_step_edge():
    emap = _make_map(enable_cell_top_filter=False)
    for _ in range(5):
        _input(emap, _step_frame())
    h, valid = _cell(emap, STEP_X, 0.0)
    assert valid > 0.5
    assert h < STEP_H - 0.02, h


def test_cell_top_filter_keeps_the_upper_tread_at_the_edge():
    emap = _make_map(enable_cell_top_filter=True)
    for _ in range(5):
        _input(emap, _step_frame())
    h, valid = _cell(emap, STEP_X, 0.0)
    assert valid > 0.5 and abs(h - STEP_H) < 0.01, h
    # Treads on both sides are unaffected.
    for x, z in ((0.90, 0.0), (0.98, 0.0), (1.06, STEP_H), (1.20, STEP_H)):
        h, valid = _cell(emap, x, 0.0)
        assert valid > 0.5 and abs(h - z) < 0.01, (x, h)


def test_cell_top_filter_leaves_a_noisy_flat_floor_unchanged():
    rng = np.random.default_rng(0)
    ys = np.arange(-0.20, 0.201, 0.01)
    floor = _grid(np.arange(0.60, 1.40, 0.01), ys, 0.0)
    filtered, legacy = _make_map(True), _make_map(False)
    for _ in range(5):
        noisy = floor + np.c_[np.zeros((len(floor), 2)), rng.normal(0.0, 0.01, len(floor))]
        _input(filtered, noisy.astype(np.float32))
        _input(legacy, noisy.astype(np.float32))
    for x in np.arange(0.70, 1.31, 0.08):
        for y in (-0.12, 0.0, 0.12):
            h, valid = _cell(filtered, x, y)
            h0, _ = _cell(legacy, x, y)
            assert valid > 0.5 and abs(h) < 0.02 and abs(h - h0) < 0.015, (x, y, h, h0)
