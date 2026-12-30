"""initialize_map: the patch lands where the points are (x on columns, y on rows, as the point-cloud kernels write)."""
from __future__ import annotations

import numpy as np

from .test_cell_top_filter import _cell, _make_map


def test_initialize_map_is_not_transposed():
    emap = _make_map(enable_cell_top_filter=False)
    emap.param.dilation_size_initialize = 0
    # A 0.8 m (x) by 0.4 m (y) patch ahead of the map centre, at z = 0.3.
    pts = np.array([[x, y, 0.3] for x in (0.6, 1.4) for y in (-0.2, 0.2)], dtype=np.float32)
    emap.initialize_map(pts, "linear")
    for x, y in ((0.7, 0.0), (1.0, 0.1), (1.3, -0.1)):
        h, valid = _cell(emap, x, y)
        assert valid > 0.5 and abs(h - 0.3) < 1e-3, (x, y, h, valid)
    for x, y in ((0.0, 1.0), (0.0, 0.0), (1.0, 0.5), (0.3, 0.0)):
        assert _cell(emap, x, y)[1] < 0.5, (x, y)
