"""Tracks: map_server maps become walls that cover exactly the occupied cells; built-in tracks load."""
import math

import numpy as np
import pytest
import yaml
from PIL import Image

from ur_mujoco.world import Track, build_mjcf, builtin
from ur_mujoco.world.track import occupied_rectangles


def test_rectangles_cover_grid_exactly():
    rng = np.random.default_rng(0)
    occ = rng.random((60, 80)) < 0.3
    occ[10:30, 5:9] = True
    cover = np.zeros(occ.shape, int)
    for r0, c0, r1, c1 in occupied_rectangles(occ):
        cover[r0:r1, c0:c1] += 1
    assert np.array_equal(cover, occ.astype(int))            # every occupied cell once, nothing else


def test_map_yaml_cell_position(tmp_path):
    img = np.full((20, 30), 254, np.uint8)                   # free
    img[2, 7] = 0                                            # one occupied cell: row 2 from the TOP, column 7
    Image.fromarray(img).save(tmp_path / "m.png")
    (tmp_path / "m.yaml").write_text(yaml.safe_dump({"image": "m.png", "resolution": 0.1, "origin": [-1.0, 2.0, 0.0],
                                                       "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.196}))
    t = Track.from_map_yaml(str(tmp_path / "m.yaml"))
    assert len(t.boxes) == 1
    cx, cy, hx, hy, yaw = t.boxes[0]
    assert cx == pytest.approx(-1.0 + 7.5 * 0.1)
    assert cy == pytest.approx(2.0 + (20 - 2 - 0.5) * 0.1)  # row 2 from the top = row 17 from the bottom
    assert (hx, hy, yaw) == pytest.approx((0.05, 0.05, 0.0))


@pytest.mark.parametrize("name", ["f", "hall_oval_v1"])
def test_builtin_tracks(name):
    import mujoco
    t = builtin(name)
    assert t.centerline is not None and len(t.centerline) > 50
    m = mujoco.MjModel.from_xml_string(build_mjcf(t, 2))
    tubes = 2 * len(t.duct_runs or [])                       # a tube and its hoops per duct run (looks only)
    assert m.ngeom == 1 + len(t.boxes) + len(t.capsules) + 2 * 2 + tubes     # per car: car box + detection box


def test_centerline_is_clear_of_walls():
    t = builtin("f")
    occ, res, (ox, oy, _) = t.occupancy, t.resolution, t.origin
    c = ((t.centerline[:, 0] - ox) / res).astype(int)
    r = ((t.centerline[:, 1] - oy) / res).astype(int)
    assert not occ[r, c].any()


def test_duct_track_lane_width():
    t = builtin("hall_oval_v1")
    # start on the centre line of the right straight: ducts 0.9 m + radius away on both sides
    x, y, yaw = t.start_pose
    assert (x, y, yaw) == pytest.approx((4.5, 0.0, math.pi / 2))
    d = np.abs(t.capsules[:, 0] - x)[np.abs(t.capsules[:, 1] - y) < 0.5]
    assert np.sort(d)[:2] == pytest.approx([1.1, 1.1], abs=1e-6)


@pytest.mark.parametrize("clockwise", [False, True])
def test_duct_tube_faces_outwards_and_bulges_a_little(clockwise):
    from ur_mujoco.world.duct_visual import hoops, tube
    pts = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
    if clockwise:
        pts = pts[::-1]
    v, f, uv = tube(pts, True, 0.4)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    c = tri.mean(axis=1)
    # on the straight y = 0 (x in 1..4), the outward direction is away from the axis (y, z - 0.2)
    sel = (c[:, 0] > 1) & (c[:, 0] < 4) & (np.abs(c[:, 1]) < 0.3)
    out = np.stack([np.zeros(sel.sum()), c[sel, 1], c[sel, 2] - 0.2], -1)
    assert np.all(np.sum(n[sel] * out, axis=1) > 0)
    r = np.hypot(v[:, 1], v[:, 2] - 0.2)[(v[:, 0] > 1) & (v[:, 0] < 4) & (np.abs(v[:, 1]) < 0.3)]
    assert r.min() == pytest.approx(0.2, abs=1e-6) and r.max() == pytest.approx(0.208, abs=1e-3)
    assert uv.shape == (len(v), 2)
    hv, hf = hoops(pts, True, 0.4)
    assert hf.max() < len(hv)
    ht = hv[hf]; hn = np.cross(ht[:, 1] - ht[:, 0], ht[:, 2] - ht[:, 0]); hc = ht.mean(axis=1)
    hs = (hc[:, 0] > 1) & (hc[:, 0] < 4) & (np.abs(hc[:, 1]) < 0.3)
    assert np.all(hn[hs, 1] * hc[hs, 1] + hn[hs, 2] * (hc[hs, 2] - 0.2) > 0)
