import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/OUEM_D8C_Synthetic_T4_Smoke.ipynb'


@pytest.fixture
def cells():
    return [cell for cell in json.loads(NOTEBOOK.read_bytes())['cells'] if cell['cell_type'] == 'code']


@pytest.fixture
def ops(cells):
    helper_cell = next(''.join(c['source']) for c in cells if 'def api_readback' in ''.join(c['source']))
    binding = {}
    exec(compile(helper_cell, 'd8c-helpers', 'exec'), binding)
    return binding


def test_notebook_compiles_and_only_calls_smoke_entrypoints(cells):
    for cell in cells:
        assert cell['execution_count'] is None and not cell['outputs']
        compile(''.join(cell['source']), 'd8c-cell', 'exec')
    text = '\n'.join(''.join(c['source']) for c in cells)
    assert "OWNER_READY = False" in text
    calls = [node for node in ast.walk(ast.parse(text))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
             and node.func.id == 'train_attempt']
    modes = [node.args[1].value for node in sorted(calls, key=lambda node: node.lineno)]
    assert modes == ['smoke-step-zero', 'smoke-segment']
    assert '--approved-real-inputs' not in text and '--seed-checkpoint' not in text


def test_quota_requires_actual_available_bytes(ops):
    def api(quota):
        return SimpleNamespace(about=lambda: SimpleNamespace(
            get=lambda **kw: SimpleNamespace(execute=lambda: {'storageQuota': quota})))
    assert ops['quota'](api({'limit': '15000000000', 'usage': '12000000000'}), 3_000_000_000)['free'] == 3_000_000_000
    with pytest.raises(RuntimeError, match='needs at least'):
        ops['quota'](api({'limit': '15000000000', 'usage': '12000000001'}), 3_000_000_000)
    with pytest.raises(RuntimeError, match='Cannot verify'):
        ops['quota'](api({'usage': '12000000000'}), 3_000_000_000)


@pytest.mark.parametrize('output', ['560.28.03, NVIDIA L4\n', '550.12.01, Tesla T4\n', ''])
def test_allocation_stops_before_setup_without_supported_t4(ops, monkeypatch, output):
    monkeypatch.setitem(ops, 'subprocess', SimpleNamespace(STDOUT=-2, check_output=lambda *a, **kw: output))
    with pytest.raises(RuntimeError, match='T4|GPU'):
        ops['allocated_t4']()
    monkeypatch.setitem(ops, 'subprocess', SimpleNamespace(
        STDOUT=-2, check_output=lambda *a, **kw: '560.28.03, Tesla T4\n'))
    assert ops['allocated_t4']() == {'driver': '560.28.03', 'name': 'Tesla T4'}


def test_failure_displays_bounded_outer_and_inner_logs(ops, tmp_path, capsys):
    outer, inner = tmp_path/'outer', tmp_path/'inner'
    outer.mkdir()
    inner.mkdir()
    (outer/'child.log').write_bytes(b'outer exit')
    (inner/'child.log').write_bytes(b'OMIT_ME' + b'x'*4200 + b'inner traceback')
    ops['show_child_failure'](outer, inner)
    visible = capsys.readouterr().out
    assert 'outer exit' in visible and 'inner traceback' in visible and 'OMIT_ME' not in visible
    assert (inner/'child.log').read_bytes().startswith(b'OMIT_ME')


def test_launcher_uses_driver_environment_only_for_gpu_commands(cells, ops, tmp_path):
    source = '\n'.join(''.join(c['source']) for c in cells)
    logged = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == 'logged')
    calls = []
    driver_env = {'LD_LIBRARY_PATH': '/content/ouem-d8c-nvidia-driver'}
    ops.update(EVIDENCE=tmp_path, ENV=['env', '-u', 'LD_LIBRARY_PATH'], DRIVER_ENV=driver_env,
               run_logged=lambda command, attempt, label, **kw: calls.append((command, label, kw['env'])) or 0)
    exec(compile(ast.Module(body=[logged], type_ignores=[]), 'd8c-logged', 'exec'), ops)
    ops['logged']('install', ['python', '-m', 'pip'])
    ops['logged']('probe-launcher', ['python', 'runtime.py', 'probe'], driver=True)
    ops['logged']('segment-launcher', ['python', 'runtime.py', 'trainer-attempt'], driver=True)
    assert calls == [
        (['env', '-u', 'LD_LIBRARY_PATH', 'python', '-m', 'pip'], 'install', None),
        (['python', 'runtime.py', 'probe'], 'probe-launcher', driver_env),
        (['python', 'runtime.py', 'trainer-attempt'], 'segment-launcher', driver_env),
    ]


@pytest.mark.parametrize('corrupt', [False, True])
def test_api_readback_uses_retained_pin_and_file_ids(ops, tmp_path, corrupt):
    payload = b'synthetic'
    receipt = json.dumps({'files': {'sub/log.txt': {'size': len(payload),
                                                   'sha256': hashlib.sha256(payload).hexdigest()}}}).encode()
    pin = hashlib.sha256(receipt).hexdigest()
    objects = {
        ('root', 'receipt.json'): {'id': 'receipt-id', 'size': len(receipt)},
        ('root', 'sub'): {'id': 'sub-id', 'mimeType': ops['FOLDER_MIME']},
        ('sub-id', 'log.txt'): {'id': 'member-id', 'size': len(payload)},
    }
    bodies = {'receipt-id': receipt, 'member-id': b'synthetiX' if corrupt else payload}
    downloads = []
    ops['remote_item'] = lambda _, parent, name: objects[(parent, name)]

    def download(_, item, path, size):
        downloads.append(item['id'])
        data = bodies[item['id']]
        assert len(data) == size
        path.write_bytes(data)

    ops['download_member'] = download
    output = tmp_path / 'readback'
    if corrupt:
        with pytest.raises(RuntimeError, match='member SHA mismatch'):
            ops['api_readback'](None, 'root', output, pin)
    else:
        result = ops['api_readback'](None, 'root', output, pin)
        assert result['status'] == 'REMOTE_READBACK_PASS'
        assert result['bytes'] == len(receipt) + len(payload)
    assert downloads == ['receipt-id', 'member-id']
    with pytest.raises(RuntimeError, match='receipt SHA mismatch'):
        ops['api_readback'](None, 'root', tmp_path/'wrong-pin', '0'*64)
    assert downloads[-1] == 'receipt-id'


@pytest.mark.parametrize('step', [1, 2])
def test_verify_synthetic_boundary_checks_next_item_and_single_update(ops, tmp_path, step):
    binding = {'run_id': 'smoke-B'}
    schedule = {'train': [{'step': 1, 'image_id': 'synthetic-a'}, {'step': 2, 'image_id': 'synthetic-b'}]}
    pair = {'schedule': schedule, 'arms': {'B': binding}}
    lr, next_lr = (3e-5, 3e-6) if step == 1 else (3e-6, None)
    parent = None if step == 1 else {'completed': 1}
    boundary = dict(binding=binding, completed=step, last_lr=lr, next_lr=next_lr,
                    next_item=schedule['train'][1] if step == 1 else None, step0_sha256='0'*64, runtime_id='runtime')
    log = tmp_path/'updates.jsonl'
    row = dict(schedule['train'][step-1], lr=lr, loss=0.42, memory={'max_reserved_bytes': 1024})
    log.write_text(json.dumps(row)+'\n')
    (tmp_path/'boundary.json').write_text(json.dumps(boundary))
    driver = {'search_path': '/content/ouem-d8c-nvidia-driver'}
    (tmp_path/'receipt.json').write_text(json.dumps({'details': dict(run_id='smoke-B', completed=step, parent=parent,
                                      environment={'software': {'provider_driver': driver}})}))
    (tmp_path/'mapped-libraries.json').write_text('{}')
    (tmp_path/'driver-libraries.json').write_text(json.dumps({'identity': driver}))
    assert ops['verify_segment'](pair, tmp_path, step, '0'*64, 'runtime', parent) == (row, boundary)
    with log.open('a') as f:
        f.write(json.dumps(row)+'\n')
    with pytest.raises(RuntimeError, match='Unexpected smoke update'):
        ops['verify_segment'](pair, tmp_path, step, '0'*64, 'runtime', parent)
