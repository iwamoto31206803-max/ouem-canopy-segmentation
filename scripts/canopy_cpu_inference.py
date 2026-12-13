"""Model-only CPU inference for the archived D6/D7 two-class Satlas checkpoints."""
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
import torch

import d6b_relay
from d6a3_produce import identifier, need, pinned
from d6b_train import D7_KIND, KIND, next_item
from m1_3b_resource_audit import memory
from m1_4_bounded_overfit import finite_parameters, fingerprint
from r1_dataset import safe_path
from research_val18_recovery import verified_load

PATCH = 224


def new_model():
    need(version('satlaspretrain-models') == '0.3.1', 'Expected SatlasPretrain 0.3.1')
    import satlaspretrain_models as satlas

    return satlas.Model(num_channels=3, multi_image=False, backbone=satlas.Backbone.SWINB,
                        fpn=True, head=satlas.Head.SEGMENT, num_categories=2, weights=None).eval()


def checkpoint_model(folder, pin):
    folder = Path(folder)
    receipt = pinned(safe_path(folder, 'receipt.json'), pin['receipt_sha256'])
    details = receipt['details']
    member = receipt['files']['checkpoint.pth']
    need(receipt['schema'] == d6b_relay.SCHEMA and details['kind'] == 'checkpoint'
         and details['run_id'] == pin['run_id'] and details['completed'] == pin['step']
         and details['binding_sha256'] == pin['binding_sha256']
         and member == {'sha256': pin['sha256'], 'size': pin['size']}, 'Unexpected checkpoint receipt')
    state = verified_load(safe_path(folder, 'checkpoint.pth'), pin['sha256'], pin['size'], torch)
    binding = state['binding']
    schedule = state['schedule']
    kind = D7_KIND if pin['run_id'] == 'd7-a2-main6592-01' else KIND
    need(state['kind'] == binding['kind'] == kind and identifier(binding) == pin['binding_sha256']
         and binding['run_id'] == pin['run_id'] and state['completed'] == pin['step']
         and binding['schedule_sha256'] == identifier(schedule)
         and state['next_item'] == next_item(schedule, pin['step'])
         and all(state[key] == details[key] for key in ('session', 'parent', 'environment')),
         'Checkpoint binding, step or lineage mismatch')
    model_state = state['model']
    model_pin = state['fingerprints']['model']
    del state
    need(fingerprint(model_state) == model_pin, 'Checkpoint model fingerprint mismatch')
    model = new_model()
    model.load_state_dict(model_state, strict=True)
    del model_state
    model.eval().requires_grad_(False)
    finite_parameters(model)
    need(fingerprint(model.state_dict()) == model_pin, 'Loaded model fingerprint mismatch')
    return model, model_pin


def predict_patch(model, rgb, *, check_logits=False):
    need(rgb.shape == (PATCH, PATCH, 3) and rgb.dtype == np.uint8, 'Expected RGB uint8 224 x 224')
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0) / 255
    captured = []
    with torch.inference_mode():
        hook = model.head.layers.register_forward_hook(
            lambda _module, _inputs, output: captured.append(output)) if check_logits else None
        try:
            probability, loss = model(x)
        finally:
            if hook is not None:
                hook.remove()
        need(loss is None and probability.shape == (1, 2, PATCH, PATCH)
             and probability.dtype == torch.float32 and probability.device.type == 'cpu'
             and torch.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all()
             and torch.allclose(probability.sum(1), torch.ones_like(probability[:, 0]),
                                atol=1e-6, rtol=0), 'Invalid unlabeled SEGMENT probability')
        if check_logits:
            need(len(captured) == 1 and captured[0].shape == probability.shape
                 and captured[0].dtype == torch.float32 and torch.isfinite(captured[0]).all()
                 and torch.equal(probability, captured[0].softmax(1)), 'SEGMENT logits or class axis mismatch')
    return probability[0].numpy()


def infer_scene(rgb, valid, predict, after_patch=lambda *_: None):
    """Blend fixed windows on the supplied input grid, then return the cropped products."""
    need(rgb.shape == (672, 672, 3) and rgb.dtype == np.uint8
         and valid.shape == (672, 672) and valid.dtype == bool, 'Expected the pilot RGB and validity grid')
    index = np.arange(PATCH)
    ramp = np.minimum(index + 1, PATCH - index)
    weight = np.outer(ramp, ramp)
    class_sum = np.zeros((2, *valid.shape), np.float64)
    count = np.zeros(valid.shape, np.uint8)
    minimum = np.ones(valid.shape, np.float32)
    maximum = np.zeros(valid.shape, np.float32)
    windows = []
    for row in range(0, 449, 112):
        for col in range(0, 449, 112):
            area = np.s_[row:row+PATCH, col:col+PATCH]
            record = {'row': row, 'col': col, 'status': 'INVALID_INPUT'}
            windows.append(record)
            if not valid[area].all():
                continue
            started = time.perf_counter()
            scores = predict(rgb[area])
            record.update(status='PREDICTED', seconds=time.perf_counter() - started)
            after_patch(record, memory())
            class_sum[:, area[0], area[1]] += scores * weight
            count[area] += 1
            minimum[area] = np.minimum(minimum[area], scores[1])
            maximum[area] = np.maximum(maximum[area], scores[1])

    trim = np.s_[56:-56, 56:-56]
    supported = valid[trim] & (count[trim] != 0)
    probability = np.full(supported.shape, -9999, np.float32)
    # Both classes share the same weights. Normalize by their total to cancel rounding in patch softmax.
    tree = class_sum[1][trim][supported]
    probability[supported] = tree / (tree + class_sum[0][trim][supported])
    mask = np.full(supported.shape, 255, np.uint8)
    mask[supported] = probability[supported] > 0.5
    disagreement = np.full(supported.shape, -9999, np.float32)
    overlap = supported & (count[trim] > 1)
    disagreement[overlap] = maximum[trim][overlap] - minimum[trim][overlap]
    return probability, mask, supported, count[trim].copy(), disagreement, windows
