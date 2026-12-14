import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/'scripts'))

import ouem_canopy_patch as patch
from d6a3_produce import identifier

MANIFEST = REPO/'config/ouem_canopy_poc_v0.1.json'


def test_model_manifest_pins_poc_v01():
    spec = patch.read_model(MANIFEST.read_bytes())
    assert spec['model_version'] == 'poc-v0.1'
    assert (spec['checkpoint']['run_id'], spec['checkpoint']['step']) == ('d7-a2-main6592-01', 2472)
    spec['contract'] = 'changed'
    with pytest.raises(ValueError, match='Unsupported model manifest'):
        patch.read_model(json.dumps(spec))


def test_invalid_support_stops_before_checkpoint_load(tmp_path, monkeypatch):
    rgb, valid = patch.read_patch(patch.synthetic_patch())
    valid[223, 223] = False
    stream = io.BytesIO()
    np.savez(stream, rgb=rgb, valid=valid)
    monkeypatch.setattr(patch, 'checkpoint_model', lambda *_: pytest.fail('Unexpected checkpoint load'))
    output = tmp_path/'output'
    with pytest.raises(ValueError, match='invalid support'):
        patch.run_patch(MANIFEST, tmp_path, output, stream.getvalue())
    assert not output.exists()


def test_wrong_archive_identity_stops_before_forward(tmp_path, monkeypatch):
    receipt = tmp_path/'receipt.json'
    receipt.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(patch.torch, 'set_num_threads', lambda _: None)
    monkeypatch.setattr(patch, 'predict_patch', lambda *_: pytest.fail('Unexpected forward'))
    output = tmp_path/'output'
    with pytest.raises(ValueError, match='INPUT_PIN_MISMATCH'):
        patch.run_patch(MANIFEST, tmp_path, output, patch.synthetic_patch())
    assert not output.exists()


def test_valid_file_exchange_mask_and_provenance(tmp_path, monkeypatch):
    spec = patch.read_model(MANIFEST.read_bytes())
    model_pin = spec['model_fingerprint']
    class TestModel:
        def state_dict(self):
            return {}

    model = TestModel()
    rgb, _ = patch.read_patch(patch.synthetic_patch())
    probability = np.full((2, 224, 224), .5, dtype=np.float32)
    probability[:, 0, 1] = [.3, .7]

    def load(archive, pin):
        assert archive == tmp_path and pin == spec['checkpoint']
        return model, model_pin

    def predict(loaded_model, image):
        assert loaded_model is model
        np.testing.assert_array_equal(image, rgb)
        return probability

    monkeypatch.setattr(patch.torch, 'set_num_threads', lambda _: None)
    monkeypatch.setattr(patch, 'checkpoint_model', load)
    monkeypatch.setattr(patch, 'fingerprint', lambda _: model_pin)
    monkeypatch.setattr(patch, 'predict_patch', predict)
    output = tmp_path/'output'
    payload = patch.synthetic_patch()
    record = patch.run_patch(MANIFEST, tmp_path, output, payload)
    with np.load(output/'prediction.npz', allow_pickle=False) as result:
        assert result['mask'][0, 0] == 0 and result['mask'][0, 1] == 1
        assert result['mask'].dtype == np.uint8 and result['valid'].all()
        np.testing.assert_array_equal(result['probability'], probability)
    assert record == json.loads((output/'run.json').read_text(encoding='utf-8'))
    assert record['input_sha256'] == hashlib.sha256(payload).hexdigest()
    assert record['output_sha256'] == hashlib.sha256((output/'prediction.npz').read_bytes()).hexdigest()
    assert record['model'] == spec
    assert record['model_manifest_sha256'] == identifier(spec)


def test_golden_fixture_pins_and_tolerance():
    ref = json.loads((MANIFEST.parent/'ouem_canopy_poc_v0.1_golden.json').read_bytes())
    spec = patch.read_model(MANIFEST.read_bytes())
    assert ref['model_manifest_sha256'] == identifier(spec)
    assert ref['model_manifest_sha256'] == identifier(patch.read_model(json.dumps(spec, indent=4)))
    rgb, _ = patch.read_patch(patch.synthetic_patch())
    assert ref['rgb_sha256'] == hashlib.sha256(rgb.tobytes()).hexdigest()
    mask = np.zeros((224, 224), dtype=np.uint8)
    probability = np.zeros((2, 224, 224), dtype=np.float32)
    for probe in ref['canopy_samples']:
        probability[1, probe['row'], probe['col']] = probe['score'] + ref['probability_atol']/2
    patch.verify_golden(ref, probability, mask)
    mask[0, 0] = 1
    with pytest.raises(ValueError, match='Golden binary mask'):
        patch.verify_golden(ref, probability, mask)
    probability[1, 0, 0] += ref['probability_atol']
    with pytest.raises(ValueError, match='Golden probability'):
        patch.verify_golden(ref, probability, mask)
