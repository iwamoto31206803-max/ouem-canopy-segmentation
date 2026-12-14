"""Run one internal OUEM canopy patch in the standalone segmentation CPU environment."""
import argparse
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import time

import numpy as np
import torch

from canopy_cpu_inference import PATCH, checkpoint_model, predict_patch
from d6a3_produce import need
from m1_4_bounded_overfit import fingerprint

CONTRACT = 'ouem-canopy-patch-v1'
REPO = Path(__file__).resolve().parents[1]
PATCH_SHAPE = (PATCH, PATCH)
PINS = {'run_id', 'step', 'receipt_sha256', 'sha256', 'size', 'binding_sha256'}


def read_model(payload):
    spec = json.loads(payload)
    need(isinstance(spec, dict) and set(spec) == {'contract', 'model_version', 'checkpoint', 'model_fingerprint'}
         and spec['contract'] == CONTRACT and isinstance(spec['model_version'], str)
         and bool(spec['model_version']), 'Unsupported model manifest')
    pin = spec['checkpoint']
    need(isinstance(pin, dict) and set(pin) == PINS and isinstance(pin['run_id'], str)
         and bool(pin['run_id']) and type(pin['step']) is int and pin['step'] > 0
         and type(pin['size']) is int and pin['size'] > 0, 'Invalid checkpoint identity')
    for value in (pin['receipt_sha256'], pin['sha256'], pin['binding_sha256'], spec['model_fingerprint']):
        need(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), 'Invalid checkpoint digest')
    return spec


def read_patch(payload):
    arrays = np.load(io.BytesIO(payload), allow_pickle=False)
    need(isinstance(arrays, np.lib.npyio.NpzFile), 'Expected an NPZ patch')
    with arrays:
        need(sorted(arrays.files) == ['rgb', 'valid'], 'Patch NPZ requires rgb and valid arrays')
        rgb, valid = arrays['rgb'], arrays['valid']
    need(rgb.shape == (*PATCH_SHAPE, 3) and rgb.dtype == np.uint8, 'Expected uint8 RGB[224,224,3]')
    need(valid.shape == PATCH_SHAPE and valid.dtype == bool, 'Expected bool valid[224,224]')
    need(valid.all(), 'Patch contains invalid support; omit this window without filling background')
    return rgb, valid


def synthetic_patch():
    """Deterministic shape/color fixture with no imagery or reference labels."""
    row, col = np.indices(PATCH_SHAPE)
    road = abs(col-row-15) < 10
    crown = (row-70)**2+(col-156)**2 < 25**2
    texture = (3*row+5*col) % 23
    rgb = np.stack((np.where(crown, 43, np.where(road, 144, 104)),
                    np.where(crown, 119, np.where(road, 140, 91)),
                    np.where(crown, 55, np.where(road, 133, 77))), axis=-1)
    payload = io.BytesIO()
    np.savez(payload, rgb=(rgb+texture[..., None]).astype(np.uint8), valid=np.ones(PATCH_SHAPE, bool))
    return payload.getvalue()


def verify_golden(reference, probability, mask):
    for probe in reference['canopy_samples']:
        row, col = probe['row'], probe['col']
        need(abs(float(probability[1, row, col])-probe['score']) <= reference['probability_atol'],
             f'Golden probability differs at row {row}, column {col}')
    need(hashlib.sha256(mask.tobytes()).hexdigest() == reference['mask_sha256'],
         'Golden binary mask differs from the reference')


def run_patch(model_path, archive, output, payload, reference=None):
    started = time.perf_counter()
    need(not output.exists(), 'Use a fresh output directory')
    raw_spec = model_path.read_bytes()
    spec = read_model(raw_spec)
    rgb, valid = read_patch(payload)
    rgb_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
    spec_sha = hashlib.sha256(raw_spec).hexdigest()
    if reference is not None:
        need(reference['model_manifest_sha256'] == spec_sha and reference['rgb_sha256'] == rgb_sha,
             'Golden model manifest or RGB differs from the reference')
    need(torch.version.cuda is None, 'Use the Windows segmentation CPU environment')
    torch.set_num_threads(4)
    code = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    start_load = time.perf_counter()
    model, model_pin = checkpoint_model(archive, spec['checkpoint'])
    need(model_pin == spec['model_fingerprint'], 'Model fingerprint differs from the selected manifest')

    start_forward = time.perf_counter()
    probability = predict_patch(model, rgb)
    forward_seconds = time.perf_counter()-start_forward
    need(fingerprint(model.state_dict()) == model_pin, 'Patch inference mutated the model state')
    mask = (probability[1] > 0.5).astype(np.uint8)
    if reference is not None:
        verify_golden(reference, probability, mask)

    encoded = io.BytesIO()
    np.savez(encoded, probability=probability, mask=mask, valid=valid)
    result = encoded.getvalue()
    output.mkdir()
    with (output/'prediction.npz').open('xb') as stream:
        stream.write(result)
    record = dict(status='PASS', contract=CONTRACT, code_commit=code, model=spec, model_manifest_sha256=spec_sha,
                  input_sha256=hashlib.sha256(payload).hexdigest(), rgb_sha256=rgb_sha,
                  output_sha256=hashlib.sha256(result).hexdigest(), golden_checked=reference is not None,
                  python=platform.python_version(), threads=torch.get_num_threads(),
                  versions={p: version(p) for p in ('numpy', 'torch', 'torchvision', 'satlaspretrain-models')},
                  load_seconds=start_forward-start_load, forward_seconds=forward_seconds,
                  wall_seconds=time.perf_counter()-started)
    with (output/'run.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Reviewed model manifest')
    parser.add_argument('--checkpoint-dir', required=True, type=Path, help='Private sealed checkpoint directory')
    parser.add_argument('--output', required=True, type=Path, help='Fresh private output directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path, help='One fully valid 224px RGB patch NPZ')
    source.add_argument('--golden', type=Path, help='Verify the built-in synthetic patch with this reference JSON')
    args = parser.parse_args()
    try:
        payload = args.input.read_bytes() if args.input else synthetic_patch()
        reference = json.loads(args.golden.read_bytes()) if args.golden else None
        run_patch(args.model, args.checkpoint_dir, args.output, payload, reference=reference)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
