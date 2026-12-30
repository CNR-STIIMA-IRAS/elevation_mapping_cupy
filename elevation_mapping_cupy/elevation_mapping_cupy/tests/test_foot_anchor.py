"""anchor_to_points: the map moves toward stance soles that lie below (or above) it, gated and rate-limited."""
from __future__ import annotations

import numpy as np

from .test_cell_top_filter import _cell, _grid, _input, _make_map


def _flat_map():
    emap = _make_map(enable_cell_top_filter=False)
    for _ in range(5):
        _input(emap, _grid(np.arange(0.4, 1.6, 0.01), np.arange(-0.4, 0.41, 0.01), 0.0).astype(np.float32))
    return emap


SOLES = np.array([[0.8, -0.15, -0.02], [0.8, 0.15, -0.02], [1.2, -0.15, -0.02], [1.2, 0.15, -0.02]])


def test_map_converges_to_the_stance_soles():
    emap = _flat_map()
    delta, median, used = emap.anchor_to_points(SOLES, gain=0.5, max_step=0.005, max_residual=0.1, min_points=2)
    assert used == 4 and abs(median + 0.02) < 1e-3 and abs(delta + 0.005) < 1e-6  # rate-limited first step
    for _ in range(40):
        emap.anchor_to_points(SOLES, gain=0.5, max_step=0.005, max_residual=0.1, min_points=2)
    h, valid = _cell(emap, 1.0, 0.0)
    assert valid > 0.5 and abs(h + 0.02) < 1e-3, h


def test_outliers_and_too_few_points_change_nothing():
    emap = _flat_map()
    far = SOLES.copy()
    far[:, 2] = 0.5  # foot far above its cell (e.g. on an obstacle the map does not have): ignored
    assert emap.anchor_to_points(far, 0.5, 0.005, 0.1, 2)[0] == 0.0
    assert emap.anchor_to_points(SOLES[:1], 0.5, 0.005, 0.1, 2)[0] == 0.0  # below min_points
    off_map = SOLES + np.array([10.0, 0.0, 0.0])
    assert emap.anchor_to_points(off_map, 0.5, 0.005, 0.1, 2)[0] == 0.0
    h, _ = _cell(emap, 1.0, 0.0)
    assert abs(h) < 1e-3, h


def test_flatness_gate_ignores_soles_at_step_edges():
    """A sole next to a riser reads the other step; with max_local_range it is not used, so the map does not climb."""
    emap = _make_map(enable_cell_top_filter=False)
    xs, ys = np.arange(0.4, 1.6, 0.01), np.arange(-0.4, 0.41, 0.01)
    for _ in range(5):
        pts = _grid(xs, ys, 0.0).astype(np.float32)
        pts[pts[:, 0] >= 1.0, 2] = 0.14  # step up at x = 1.0
        _input(emap, pts)
    # Two soles on the upper tread right at the nosing (their cells may read the lower step), two on the lower floor.
    soles = np.array([[1.01, -0.15, 0.14], [1.01, 0.15, 0.14], [0.6, -0.15, 0.0], [0.6, 0.15, 0.0]])
    h0, _ = _cell(emap, 1.3, 0.0)
    for _ in range(40):
        emap.anchor_to_points(soles, 0.5, 0.005, 0.1, 2, max_local_range=0.02, local_radius=0.06)
    h1, _ = _cell(emap, 1.3, 0.0)
    assert abs(h1 - h0) < 2e-3, (h0, h1)
    # The flat soles alone still anchor the map.
    low = soles[2:].copy()
    low[:, 2] = -0.02
    for _ in range(40):
        emap.anchor_to_points(low, 0.5, 0.005, 0.1, 2, max_local_range=0.02, local_radius=0.06)
    h2, _ = _cell(emap, 0.6, 0.0)
    assert abs(h2 + 0.02) < 2e-3, h2
