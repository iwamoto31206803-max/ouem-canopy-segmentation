"""Private spatial driver for the two fixed OUEM R3 GSI scenes in Issue #132."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
import requests

from m1_2c_gsi_audit import Z, grid

SITES = {
    'komae': (-22612, -39932, -22492, -39812),
    'kunitachi': (-34329, -33717, -34233, -33621),
}
URL = 'https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto'
SPEC_URL = 'https://maps.gsi.go.jp/xyz/seamlessphoto_spec'
CATALOGUE = 'https://maps.gsi.go.jp/development/ichiran.html#seamlessphoto'
TERMS = 'https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html'
CREDIT = '国土地理院の地理院タイルを加工して作成'
SOURCE = '電子国土基本図（オルソ画像）'
DATE_RANGE = '2019年6月～11月'
CRS = 'EPSG:6677'
WEB_CRS = 'EPSG:3857'
SIDE = 672
GIB = 1024**3
CANDIDATES = {
    'd7-2472': ('d7-a2-main6592-01', 2472),
    'd7-3296': ('d7-a2-main6592-01', 3296),
    'd6-0700': ('d6-a5-main700-01', 700),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, record):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scene_bounds(aoi):
    x0, y0, x1, y1 = aoi
    x, y = (x0+x1)//2, (y0+y1)//2
    return x-168, y-168, x+168, y+168


def covering_tiles(bounds):
    x0, y0, x1, y1 = transform_bounds(CRS, WEB_CRS, *bounds, densify_pts=21)
    res, left, top = grid(0, 0)
    width = res * 256
    cols = range(math.floor((x0-res-left)/width), math.ceil((x1+res-left)/width))
    rows = range(math.floor((top-y1-res)/width), math.ceil((top-y0+res)/width))
    return [(x, y) for y in rows for x in cols]


def source_grid(tiles):
    left, top = tiles[0]
    right, bottom = tiles[-1]
    res, x0, y1 = grid(left, top)
    return Affine(res, 0, x0, 0, -res, y1), ((bottom-top+1)*256, (right-left+1)*256)


def tile_filename(x, y):
    return f'{Z}_{x}_{y}.jpg'


def source_metadata(folder, tiles):
    # GSI's official layer definition uses z11 as maxNativeZoom. The two
    # approved areas each lie within one rectangular source/date polygon.
    cells = {(x//128, y//128) for x, y in tiles}
    require(len(cells) == 1, 'Shooting-period coverage crosses metadata tiles')
    x, y = cells.pop()
    path = folder / f'{x}-{y}.geojson'
    features = read_json(path)['features']
    require(len(features) == 1 and features[0]['geometry']['type'] == 'Polygon',
            'Expected one reviewed shooting-period polygon')
    feature = features[0]
    rings = feature['geometry']['coordinates']
    require(len(rings) == 1 and len(rings[0]) == 5 and rings[0][0] == rings[0][-1],
            'Expected a closed rectangular shooting-period footprint')
    xs, ys = zip(*rings[0])
    limits = min(xs), min(ys), max(xs), max(ys)
    require(set(zip(xs, ys)) == {(xx, yy) for xx in limits[::2] for yy in limits[1::2]},
            'Shooting-period polygon is not an axis-aligned rectangle')
    transform, (height, width) = source_grid(tiles)
    bbox = transform_bounds(WEB_CRS, 'EPSG:4326', transform.c, transform.f+transform.e*height,
                            transform.c+transform.a*width, transform.f)
    require(limits[0] <= bbox[0] and limits[1] <= bbox[1]
            and limits[2] >= bbox[2] and limits[3] >= bbox[3], 'Shooting-period source coverage gap')
    info = feature['properties']
    require(info['データソース'] == SOURCE and info['撮影年月'] == DATE_RANGE,
            'Source or shooting-period evidence changed; review terms before acquisition')
    return dict(url=f'{SPEC_URL}/11/{x}/{y}.geojson', sha256=digest(path),
                provider='Geospatial Information Authority of Japan', source=SOURCE,
                shooting_period=DATE_RANGE, polygon_bounds_4326=list(limits))


def decode_jpeg(raw):
    with Image.open(io.BytesIO(raw)) as image:
        require(image.format == 'JPEG' and image.size == (256, 256) and image.mode == 'RGB',
                'Unexpected XYZ image format, dimensions or bands')
        rgb = np.asarray(image)
    require(np.any(rgb != rgb[0, 0]), 'Uniform tile is an ambiguous placeholder')
    return rgb


def acquire_site(client, folder, city, metadata):
    folder.mkdir()
    tiles = covering_tiles(scene_bounds(SITES[city]))
    require(len(tiles) == {'komae': 16, 'kunitachi': 12}[city], 'Covering XYZ set changed')
    record = dict(site=city, layer='seamlessphoto', zoom=Z, source=CATALOGUE, terms=TERMS,
                  credit=CREDIT, status='HOLD', tiles=[], requested=[])
    try:
        record['shooting_period'] = source_metadata(metadata, tiles)
        for x, y in tiles:
            url = f'{URL}/{Z}/{x}/{y}.jpg'
            record['requested'].append([x, y])
            with client.get(url, stream=True, timeout=(10, 20), allow_redirects=False) as response:
                require(response.status_code == 200
                        and response.headers.get('Content-Type', '').split(';')[0] == 'image/jpeg',
                        f'Unexpected tile HTTP status or media type ({response.status_code})')
                raw = bytearray()
                for chunk in response.iter_content(65536):
                    raw.extend(chunk)
                    require(len(raw) <= 1024**2, 'Tile exceeds 1 MiB')
            decode_jpeg(raw)
            (folder / tile_filename(x, y)).write_bytes(raw)
            record['tiles'].append(dict(x=x, y=y, url=url, size=len(raw), width=256, height=256,
                                        sha256=hashlib.sha256(raw).hexdigest(),
                                        retrieved=datetime.now(timezone.utc).isoformat()))
        record['status'] = 'ACQUIRED'
    except (requests.RequestException, ValueError, OSError, KeyError) as error:
        record['failure'] = str(error)
    finally:
        write_json(folder / 'source.json', record)
    return record['status'] == 'ACQUIRED'


def acquire(output, metadata):
    output.mkdir()
    with requests.Session() as client:
        results = [acquire_site(client, output/city, city, metadata) for city in SITES]
    return 0 if all(results) else 1


def bilinear_rgb(rgb, valid, rows, cols):
    """Sample normalized source pixel coordinates, where integers are centers."""
    height, width = valid.shape
    row = np.floor(rows).astype(np.int32)
    col = np.floor(cols).astype(np.int32)
    dy, dx = rows - row, cols - col
    result = np.zeros((*rows.shape, 3), np.float64)
    supported = np.ones(rows.shape, bool)
    for oy, wy in ((0, 1-dy), (1, dy)):
        for ox, wx in ((0, 1-dx), (1, dx)):
            rr, cc = row+oy, col+ox
            in_bounds = (0 <= rr) & (rr < height) & (0 <= cc) & (cc < width)
            rr, cc = rr.clip(0, height-1), cc.clip(0, width-1)
            weight = wy * wx
            supported &= (weight == 0) | (in_bounds & valid[rr, cc])
            result += rgb[rr, cc] * weight[..., None]
    result[~supported] = 0
    return np.floor(result.clip(0, 255)+0.5).astype(np.uint8), supported


def write_tif(path, data, transform, valid, *, nodata=None, rgb=False):
    require(not path.exists(), 'GeoTIFF destination already exists')
    bands = data.transpose(2, 0, 1) if rgb else data[None]
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, 'w', driver='GTiff', width=valid.shape[1], height=valid.shape[0],
                           count=bands.shape[0], dtype=bands.dtype, crs=CRS, transform=transform,
                           compress='deflate', nodata=nodata) as dst:
            dst.write(bands)
            dst.write_mask(valid.astype(np.uint8)*255)
            if rgb:
                dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            dst.update_tags(source=CATALOGUE, credit=CREDIT)


def aoi_pixels(aoi, transform):
    x0, y0, x1, y1 = aoi
    c0, r0 = (~transform) @ (x0, y1)
    c1, r1 = (~transform) @ (x1, y0)
    require(all(float(v).is_integer() for v in (r0, r1, c0, c1)), 'R3 AOI not on pixel edges')
    return np.s_[int(r0):int(r1), int(c0):int(c1)]


def prepare_site(source, output, config, metadata, city):
    started = time.perf_counter()
    aoi = SITES[city]
    require(read_json(config)['bounds_6677'] == list(aoi), 'OUEM R3 config bounds changed')
    bounds = scene_bounds(aoi)
    tiles = covering_tiles(bounds)
    receipt = read_json(source/'source.json')
    require(receipt['status'] == 'ACQUIRED' and receipt['site'] == city
            and [(t['x'], t['y']) for t in receipt['tiles']] == tiles
            and receipt['shooting_period'] == source_metadata(metadata, tiles),
            'Acquisition receipt, source dates or coverage mismatch')
    transform, shape = source_grid(tiles)
    mosaic = np.zeros((*shape, 3), np.uint8)
    coverage = np.zeros(shape, bool)
    x0, y0 = tiles[0]
    for item in receipt['tiles']:
        x, y = item['x'], item['y']
        raw = (source/tile_filename(x, y)).read_bytes()
        require(len(raw) == item['size'] and hashlib.sha256(raw).hexdigest() == item['sha256'],
                'Source tile identity mismatch')
        col, row = (x-x0)*256, (y-y0)*256
        mosaic[row:row+256, col:col+256] = decode_jpeg(raw)
        coverage[row:row+256, col:col+256] = True
    dest = Affine(0.5, 0, bounds[0], 0, -0.5, bounds[3])
    rows, cols = np.indices((SIDE, SIDE), dtype=np.float64)
    projector = Transformer.from_crs(CRS, WEB_CRS, always_xy=True)
    x, y = projector.transform(*(dest @ (cols+0.5, rows+0.5)), errcheck=True)
    src_cols, src_rows = (~transform) @ (x, y)
    rgb, valid = bilinear_rgb(mosaic, coverage, src_rows-0.5, src_cols-0.5)
    require(valid[aoi_pixels(aoi, dest)].all(), 'Source support missing inside R3 AOI')
    output.mkdir()
    write_tif(output/'input_rgb.tif', rgb, dest, valid, rgb=True)
    trim = np.s_[56:-56, 56:-56]
    cropped = dest @ Affine.translation(56, 56)
    write_tif(output/'rgb.tif', rgb[trim], cropped, valid[trim], rgb=True)
    west, south, east, north = aoi
    ring = [(west, south), (east, south), (east, north), (west, north), (west, south)]
    to_lonlat = Transformer.from_crs(CRS, 'EPSG:4326', always_xy=True)
    write_json(output/'r3_aoi.geojson', dict(type='FeatureCollection', features=[
        dict(type='Feature', properties={'site': city, 'bounds_6677': aoi},
             geometry=dict(type='Polygon', coordinates=[[to_lonlat.transform(*pt) for pt in ring]]))]))
    write_json(output/'scene.json', dict(site=city, aoi=aoi, bounds=bounds, crs=CRS, width=SIDE, height=SIDE,
                                       transform=list(dest)[:6], cropped_transform=list(cropped)[:6],
                                       native_crs=WEB_CRS, native_transform=list(transform)[:6],
                                       native_shape=shape, operation=projector.get_last_used_operation().definition,
                                       resampling='bilinear on source centers; all contributing neighbors valid',
                                       valid_pixels=int(valid.sum()), source_receipt=digest(source/'source.json'),
                                       r3_config=digest(config), shooting_period=receipt['shooting_period'],
                                       seconds=time.perf_counter()-started,
                                       files={p.name: digest(p) for p in output.iterdir()}))


def run_sites(action, output, *arguments):
    output.mkdir()
    found = {}
    for city in SITES:
        try:
            found[city] = action(city, output/city, *arguments)
        except (ValueError, OSError, KeyError) as error:
            found[city] = dict(status='HOLD', reason=str(error))
    write_json(output/'status.json', found)
    return 0 if all(row['status'] == 'PASS' for row in found.values()) else 1


def prepare(city, output, source, r3, metadata):
    prepare_site(source/city, output, r3/f'{city}.json', metadata, city)
    return {'status': 'PASS'}


def read_input(folder, city):
    manifest = read_json(folder/'scene.json')
    transform = Affine(*manifest['transform'])
    bounds = scene_bounds(SITES[city])
    expected = Affine(0.5, 0, bounds[0], 0, -0.5, bounds[3])
    require(manifest['site'] == city and transform == expected
            and manifest['aoi'] == list(SITES[city]), 'Unexpected scene identity')
    file = folder/'input_rgb.tif'
    require(digest(file) == manifest['files'][file.name], 'RGB GeoTIFF hash mismatch')
    with rasterio.open(file) as src:
        require(src.crs.to_string() == CRS and src.transform == transform and src.shape == (SIDE, SIDE)
                and src.nodata is None and src.dtypes == ('uint8',)*3
                and src.colorinterp == (ColorInterp.red, ColorInterp.green, ColorInterp.blue),
                'RGB GeoTIFF spatial or band contract mismatch')
        return src.read().transpose(1, 2, 0), src.dataset_mask() == 255, transform


def require_candidate_checkpoint(candidate, pin):
    run_id, step = CANDIDATES[candidate]
    require(isinstance(pin, dict) and pin.get('run_id') == run_id
            and type(pin.get('step')) is int and pin['step'] == step,
            f'Checkpoint identity mismatch for {candidate}: expected {run_id} step {step}')


def read_candidate_run(root, candidate):
    record = read_json(root/'run.json')
    require(record['candidate'] == candidate, f'Run record candidate label mismatch for {candidate}')
    require_candidate_checkpoint(candidate, record['checkpoint'])
    return record


def run_candidate(prepared, output, pins, candidate):
    from importlib.metadata import version

    from canopy_cpu_inference import checkpoint_model, infer_scene, predict_patch
    import torch

    from m1_3b_resource_audit import memory
    from m1_4_bounded_overfit import fingerprint
    from research_checkpoint_audit import available_memory

    output.mkdir()
    started = time.perf_counter()
    result = dict(candidate=candidate, status='HOLD', sites={}, first_window=None, threads=4,
                  platform=platform.platform(), python=platform.python_version(),
                  versions={p: version(p) for p in ('torch', 'torchvision', 'satlaspretrain-models', 'numpy',
                                                     'rasterio', 'pyproj', 'Pillow')},
                  code=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    try:
        private = read_json(pins)[candidate]
        require_candidate_checkpoint(candidate, private)
        require(torch.version.cuda is None, 'Expected the recorded CPU-only Torch environment')
        require(available_memory() >= 4*GIB and shutil.disk_usage(output).free >= GIB,
                'Less than 4 GiB available RAM or 1 GiB output space')
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        pin = {key: value for key, value in private.items() if key != 'folder'}
        result['checkpoint'] = pin
        start_load = time.perf_counter()
        model, model_pin = checkpoint_model(Path(private['folder']), pin)
        result.update(load_seconds=time.perf_counter()-start_load, model_sha256=model_pin)

        def check_resources(window, counters):
            elapsed = time.perf_counter()-started
            ram = available_memory()
            if result['first_window'] is None:
                result['first_window'] = dict(**window, memory=counters, available_ram_bytes=ram,
                                              projected_49_seconds=49*window['seconds'])
                write_json(output/'first_window.json', result['first_window'])
                require(elapsed + 49*window['seconds'] < 900, 'Projected candidate time exceeds 15 minutes')
            require(elapsed < 900 and ram >= 2*GIB and counters['peak_working_set_bytes'] < 6*GIB,
                    'CPU run resource limit reached')

        for city in SITES:
            if not (prepared/city/'scene.json').is_file():
                result['sites'][city] = dict(status='HOLD', reason='Prepared scene unavailable')
                continue
            rgb, valid, transform = read_input(prepared/city, city)
            start_site = time.perf_counter()
            probability, mask, supported, count, spread, windows = infer_scene(
                rgb, valid, lambda patch: predict_patch(model, patch), check_resources)
            require(fingerprint(model.state_dict()) == model_pin, 'Inference mutated model state')
            cropped = transform @ Affine.translation(56, 56)
            aoi = aoi_pixels(SITES[city], cropped)
            if not supported[aoi].all():
                result['sites'][city] = dict(status='HOLD', reason='Incomplete R3 inference coverage',
                                             windows=windows)
                continue
            folder = output/city
            folder.mkdir()
            values = (
                ('probability', probability, supported, -9999.0),
                ('mask', mask, supported, 255),
                ('validity', supported.astype(np.uint8), np.ones_like(supported), None),
                ('coverage', count, np.ones_like(supported), None),
                ('overlap_range', spread, spread != -9999, -9999.0),
            )
            for name, data, support, nodata in values:
                write_tif(folder/f'{name}.tif', data, cropped, support, nodata=nodata)
            result['sites'][city] = dict(status='PASS', windows=windows,
                                         seconds=time.perf_counter()-start_site, peak_memory=memory(),
                                         scene_sha256=digest(prepared/city/'scene.json'),
                                         files={p.name: digest(p) for p in folder.iterdir()})
        if all(site['status'] == 'PASS' for site in result['sites'].values()):
            result['status'] = 'PASS'
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        result['failure'] = str(error)
    finally:
        result.update(seconds=time.perf_counter()-started, peak_memory=memory())
        write_json(output/'run.json', result)
    return 0 if result['status'] == 'PASS' else 1


def check_raster(path, transform, dtype, nodata):
    with rasterio.open(path) as src:
        require(src.crs.to_string() == CRS and src.transform == transform and src.shape == (560, 560)
                and all(value == dtype for value in src.dtypes) and src.nodata == nodata
                and src.xy(0, 0) == transform @ (0.5, 0.5)
                and tuple(src.bounds) == (*(transform @ (0, 560)), *(transform @ (560, 0))),
                f'Unexpected output grid, type or NoData in {path.name}')
        return src.read(), src.dataset_mask() == 255


def readback_site(city, prepared, predictions):
    scene = prepared/city
    manifest = read_json(scene/'scene.json')
    input_rgb, valid_input, original = read_input(scene, city)
    transform = original @ Affine.translation(56, 56)
    require(Affine(*manifest['cropped_transform']) == transform, 'Cropped affine binding mismatch')
    aoi = aoi_pixels(SITES[city], transform)
    rgb_bands, rgb_valid = check_raster(scene/'rgb.tif', transform, 'uint8', None)
    require(np.array_equal(rgb_bands, input_rgb[56:-56, 56:-56].transpose(2, 0, 1))
            and np.array_equal(rgb_valid, valid_input[56:-56, 56:-56]),
            'Cropped RGB or its validity differs from the inference input')
    for file in ('rgb.tif', 'r3_aoi.geojson'):
        require(digest(scene/file) == manifest['files'][file], f'Prepared {file} hash mismatch')
    geometry = read_json(scene/'r3_aoi.geojson')['features'][0]['geometry']
    to_grid = Transformer.from_crs('EPSG:4326', CRS, always_xy=True)
    xy = np.array([to_grid.transform(*point) for point in geometry['coordinates'][0]])
    west, south, east, north = SITES[city]
    require(np.allclose(xy, [(west,south),(east,south),(east,north),(west,north),(west,south)],
                        atol=0.00001, rtol=0), 'R3 polygon disagrees with the configured bounds')
    rgb = rgb_bands.transpose(1, 2, 0)
    panels = {'RGB': rgb}
    observed = {}
    common_support = None
    for candidate in CANDIDATES:
        root = predictions/candidate
        if not (root/city).is_dir():
            require(candidate == 'd6-0700', f'Required D7 result missing for {city}')
            continue
        info = read_candidate_run(root, candidate)['sites'][city]
        require(info['status'] == 'PASS' and info['scene_sha256'] == digest(scene/'scene.json'),
                'Candidate scene identity mismatch')
        paths = root/city
        for file, sha in info['files'].items():
            require(digest(paths/file) == sha, f'{candidate} output digest mismatch')
        p, vp = check_raster(paths/'probability.tif', transform, 'float32', -9999.0)
        m, vm = check_raster(paths/'mask.tif', transform, 'uint8', 255)
        v, vv = check_raster(paths/'validity.tif', transform, 'uint8', None)
        c, vc = check_raster(paths/'coverage.tif', transform, 'uint8', None)
        s, vs = check_raster(paths/'overlap_range.tif', transform, 'float32', -9999.0)
        require(all(value.shape == (1, 560, 560) for value in (p, m, v, c, s)),
                'Prediction rasters must be single-band')
        p, m, v, c, s = (value[0] for value in (p, m, v, c, s))
        require(vv.all() and vc.all() and np.array_equal(vp, vm)
                and np.array_equal(v, vp) and np.array_equal(vp, rgb_valid & (c > 0))
                and c.max() <= 4 and vp[aoi].all() and np.array_equal(vs, vp & (c > 1))
                and np.all(p[~vp] == -9999) and np.all(m[~vp] == 255) and np.all(s[~vs] == -9999)
                and np.all((0 <= p[vp]) & (p[vp] <= 1))
                and np.all((0 <= s[vs]) & (s[vs] <= 1))
                and np.array_equal(m[vp], p[vp] > 0.5), 'Output validity, score, tie or AOI mismatch')
        if common_support is None:
            common_support = (vp, c)
        require(np.array_equal(vp, common_support[0]) and np.array_equal(c, common_support[1]),
                'Coverage differs across candidates')
        overlay = rgb.copy()
        overlay[~vp] = (75, 75, 75)
        positive = m == 1
        overlay[positive] = np.rint(0.55*rgb[positive] + 0.45*np.array([50, 250, 100])).astype(np.uint8)
        panels[candidate] = overlay
        observed[candidate] = dict(valid_pixels=int(vp.sum()), aoi_pixels=int(vp[aoi].sum()),
                                   positive_pixels=int(positive.sum()), aoi_positive_pixels=int(positive[aoi].sum()),
                                   count_histogram=np.bincount(c.ravel(), minlength=5).tolist(),
                                   overlap_range_p95=float(np.quantile(s[vs], 0.95)) if vs.any() else None)
    report = dict(status='PASS', site=city, transform=list(transform)[:6],
                  aoi_rows_columns=[[r.start,r.stop] for r in aoi], models=observed)
    return report, panels, aoi


def compare_site(city, folder, prepared, predictions):
    report, panels, aoi = readback_site(city, prepared, predictions)
    folder.mkdir()
    for name, crop, scale in [('overview', np.s_[:, :], 1), ('aoi', aoi, 2)]:
        height, width = (value*scale for value in panels['RGB'][crop].shape[:2])
        sheet = Image.new('RGB', (width*len(panels), height+43), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, (label, image) in enumerate(panels.items()):
            panel = Image.fromarray(image[crop])
            if name == 'overview':
                ImageDraw.Draw(panel).rectangle((aoi[1].start, aoi[0].start, aoi[1].stop-1, aoi[0].stop-1),
                                               outline='#ffd34f', width=2)
            sheet.paste(panel.resize((width,height), Image.Resampling.NEAREST), (width*i, 23))
            draw.text((width*i+6, 6), label, fill='black')
        draw.text((6, height+27), f'{city}  |  GSI seamlessphoto (processed)  |  EPSG:6677  |  0.50 m source grid',
                  fill='black')
        sheet.save(folder/f'{name}.png')
    return dict(**report, contact_sheets={p.name: digest(p) for p in folder.iterdir()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('acquire', 'prepare', 'infer', 'compare'):
        parser = commands.add_parser(name)
        parser.add_argument('output', type=Path)
        if name in ('acquire', 'prepare'):
            parser.add_argument('--metadata', type=Path, required=True)
        if name == 'prepare':
            parser.add_argument('--source', type=Path, required=True)
            parser.add_argument('--r3', type=Path, required=True)
        if name in ('infer', 'compare'):
            parser.add_argument('--prepared', type=Path, required=True)
        if name == 'infer':
            parser.add_argument('--pins', type=Path, required=True)
            parser.add_argument('--candidate', choices=CANDIDATES, required=True)
        if name == 'compare':
            parser.add_argument('--predictions', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'acquire':
        return acquire(args.output, args.metadata)
    if args.command == 'prepare':
        return run_sites(prepare, args.output, args.source, args.r3, args.metadata)
    if args.command == 'infer':
        return run_candidate(args.prepared, args.output, args.pins, args.candidate)
    return run_sites(compare_site, args.output, args.prepared, args.predictions)


if __name__ == '__main__':
    raise SystemExit(main())
