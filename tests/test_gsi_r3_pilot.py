import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from canopy_cpu_inference import infer_scene, new_model, predict_patch
from gsi_r3_pilot import SITES, aoi_pixels, bilinear_rgb, covering_tiles, scene_bounds, write_tif
from m1_4_bounded_overfit import fingerprint


def test_official_satlas_unlabeled_forward_and_class_axis():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        model = new_model()
        final = model.head.layers[-1]
        with torch.no_grad():
            final.weight.zero_()
            final.bias.copy_(torch.tensor([0., 1.]))
        before = fingerprint(model.state_dict())
        rgb = np.full((224, 224, 3), [0, 128, 255], dtype=np.uint8)
        seen = []
        handle = model.register_forward_pre_hook(lambda _module, inputs: seen.append(inputs[0]))
        try:
            probability = predict_patch(model, rgb, check_logits=True)
        finally:
            handle.remove()
        np.testing.assert_array_equal(seen[0][0, :, 0, 0], np.float32([0, 128/255, 1]))
        np.testing.assert_allclose(probability[:, 0, 0], torch.tensor([0., 1.]).softmax(0))
        assert fingerprint(model.state_dict()) == before
    finally:
        torch.set_num_threads(previous)


def test_fixed_windows_weight_tie_and_nodata():
    rgb = np.zeros((672, 672, 3), np.uint8)
    rgb[..., 0] = np.arange(672) // 112
    valid = np.ones((672, 672), bool)
    valid[0, 0] = False

    def ramp(patch):
        p = np.float32(patch[0, 0, 0] / 4)
        return np.broadcast_to(np.float32([1-p, p])[:, None, None], (2, 224, 224))

    p, m, support, count, spread, windows = infer_scene(rgb, valid, ramp)
    assert [(r['row'],r['col']) for r in windows] == [(y,x) for y in range(0,449,112) for x in range(0,449,112)]
    assert windows[0]['status'] == 'INVALID_INPUT'
    assert (p[0, 0], m[0, 0], support[0, 0], count[0, 0]) == (-9999, 255, False, 0)
    assert count[114, 200] == 4 and spread[114, 200] == 0.25
    # Absolute col 256 is sampled by windows beginning at 112 and 224.
    assert abs(p[114, 200] - (80*.25 + 33*.5)/113) < 1e-7
    tie = np.full((2, 224, 224), .5, np.float32)
    p, m, support, _, spread, _ = infer_scene(rgb, np.ones_like(valid), lambda _: tie)
    assert support.all() and np.all(p == .5) and not m.any() and np.all(spread[spread >= 0] == 0)


def test_bilinear_requires_contributing_neighbors_and_preserves_valid_black():
    rgb = np.array([[[0]*3, [60]*3], [[120]*3, [240]*3]], np.uint8)
    valid = np.array([[True, True], [True, False]])
    cols, rows = np.meshgrid([0., .25, 1., 1.1], [0., .5])
    warped, supported = bilinear_rgb(rgb, valid, rows, cols)
    np.testing.assert_array_equal(supported, [[True, True, True, False], [True, False, False, False]])
    np.testing.assert_array_equal(warped[..., 0], [[0, 15, 60, 0], [60, 0, 0, 0]])


def test_spatial_grid_and_internal_gdal_mask(tmp_path):
    for city, ends, indexes in [('komae', ((232712,103261),(232715,103264)), (160,400)),
                                ('kunitachi', ((232618,103212),(232621,103214)), (184,376))]:
        aoi = SITES[city]
        west, _, _, north = scene_bounds(aoi)
        tiles = covering_tiles(scene_bounds(aoi))
        assert (tiles[0], tiles[-1]) == ends
        transform = Affine(.5, 0, west+28, 0, -.5, north-28)
        assert aoi_pixels(aoi, transform) == np.s_[indexes[0]:indexes[1], indexes[0]:indexes[1]]
        path = tmp_path/f'{city}.tif'
        values = np.array([[0, 255], [1, 0]], np.uint8)
        valid = values != 255
        write_tif(path, values, transform, valid, nodata=255)
        with rasterio.open(path) as source:
            assert source.transform == transform and source.nodata == 255
            assert source.xy(1, 0) == (west+28.25, north-28.75)
            np.testing.assert_array_equal(source.dataset_mask() == 255, valid)
        assert not path.with_suffix('.tif.msk').exists()
