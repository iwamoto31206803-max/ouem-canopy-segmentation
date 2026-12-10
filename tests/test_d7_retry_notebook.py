import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import d6b_relay


NOTEBOOK = (Path(__file__).resolve().parents[1] / 'notebooks'
            / 'OUEM_D7_Session_E_Retry.ipynb')


@pytest.fixture
def notebook():
    return json.loads(NOTEBOOK.read_bytes())


def code(notebook, first_line):
    return next(''.join(c['source']) for c in notebook['cells']
                if ''.join(c['source']).startswith(first_line))


@pytest.fixture
def ops(notebook):
    namespace = {}
    for start in ('from pathlib import Path', 'def require(', 'from importlib import metadata', 'PROBE ='):
        exec(code(notebook, start), namespace)
    return namespace


@pytest.mark.parametrize('installed,missing,approve,error', [
    ('0.3.1', None, True, None),
    (None, None, True, None),
    (None, None, False, 'absent'),
    (None, 'requests', True, 'requests'),
    (None, 'torch', True, 'torch'),
    ('0.4.0', None, True, 'differs'),
])
def test_satlas_bootstrap_only_installs_missing_approved_wheel(ops, installed, missing, approve, error):
    packages = {'torch': '2.14.1+cu130', 'torchvision': '0.29.1+cu130',
                'requests': '2.34.0', 'matplotlib': '3.10.3', ops['SATLAS_NAME']: installed}
    ops['expected_software'] = {'packages': {key: packages[key] for key in ('torch', 'torchvision')}}
    if missing:
        packages[missing] = '2.13.0' if missing == 'torch' else None
    ops['installed_version'] = packages.get
    calls = []

    def command(*args):
        calls.append(args)
        if args[:2] == ('-m', 'pip'):
            packages[ops['SATLAS_NAME']] = '0.3.1'

    ops['command'] = command
    if error:
        with pytest.raises(RuntimeError, match=error):
            ops['prepare_satlas'](approve)
        assert not calls
        return
    ops['prepare_satlas'](approve)
    assert 'import satlaspretrain_models' in calls[-1][1]
    if installed:
        assert len(calls) == 1
    else:
        assert len(calls) == 3 and 'import torch' in calls[0][1]
        assert '--no-deps' in calls[1] and '--no-index' in calls[1]
        assert 'satlaspretrain_models-0.3.1-py3-none-any.whl#sha256=' in calls[1][-1]


def test_private_template_compiles_and_execution_is_opt_in(notebook, ops):
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'cell {i}', 'exec')
            assert cell['execution_count'] is None and not cell['outputs']
    compile(ops['PROBE'], 'fresh process', 'exec')
    assert ops['COMMIT'] == 'd51981d11338e6315c7372373c730bcf18a83b89'
    with pytest.raises(RuntimeError, match='Owner training approval'):
        exec(code(notebook, '# Set True in the private copy'), ops)


def runtime(cudnn=92800, pillow='11.3.0'):
    packages = dict.fromkeys(('torch', 'torchvision', 'numpy', 'rasterio', 'pyproj'), 'example')
    packages['Pillow'] = pillow
    return {'runtime': {'software': {'cudnn': cudnn, 'packages': packages}},
            'imports': {key: {'imported': value} for key, value in packages.items()}}


@pytest.mark.parametrize('cudnn,pillow,match', [
    (92800, '11.3.0', True),
    (92801, '11.3.0', False),
    (92800, '13.0.0', False),
    (92801, '13.0.0', False),
])
def test_preflight_blocks_before_smoke_and_staging(notebook, ops, cudnn, pillow, match, capsys):
    calls = []
    ops['expected_software'] = runtime()['runtime']['software']
    ops['SATLAS_READY'] = True

    def probe(mode):
        calls.append(mode)
        return runtime(cudnn, pillow), ''

    ops['probe'] = probe
    preflight = code(notebook, '# A mismatch or failed smoke')
    if match:
        exec(preflight, ops)
        assert calls == ['inspect', 'smoke'] and ops['PROBE_PASSED']
    else:
        with pytest.raises(RuntimeError, match='identical recorded software'):
            exec(preflight, ops)
        assert calls == ['inspect'] and not ops['PROBE_PASSED']
        if cudnn != 92800:
            assert 'software.cudnn: expected 92800, actual 92801' in capsys.readouterr().out
        with pytest.raises(RuntimeError, match='successful preflight'):
            exec(code(notebook, "require(PROBE_PASSED, 'Run successful preflight first')"), ops)


def test_preflight_requires_satlas_and_rejects_cudnn_overlap(notebook, ops):
    preflight = code(notebook, '# A mismatch or failed smoke')
    with pytest.raises(RuntimeError, match='section 2b'):
        exec(preflight, ops)
    observed = dict(runtime(), cudnn_overlap=['libcudnn.so.9'])
    ops.update(SATLAS_READY=True, expected_software=runtime()['runtime']['software'])

    def probe(mode):
        assert mode == 'inspect'
        return observed, ''

    ops['probe'] = probe
    with pytest.raises(RuntimeError, match='identical recorded software'):
        exec(preflight, ops)
    assert not ops['PROBE_PASSED']


def test_imported_pillow_and_parent_boundary(ops):
    expected, result = runtime(), runtime()
    result['imports']['Pillow']['imported'] = '13.0.0'
    ops['expected_software'] = expected['runtime']['software']
    assert ops['check_software'](result) == ["imported Pillow: expected '11.3.0', actual '13.0.0'"]
    details = dict(kind='checkpoint', run_id=ops['RUN_ID'], completed=3296, session='session-d',
                   binding_sha256=ops['PLAN_SHA'])
    receipt = dict(schema='ouem-d6-evidence-v1', details=details,
                   files={'checkpoint.pth': dict(size=1066829711, sha256=ops['PARENT_PAYLOAD'])})
    assert ops['parent_details'](receipt) == details
    details['completed'] = 3296.0
    with pytest.raises(RuntimeError, match='Unexpected parent'):
        ops['parent_details'](receipt)


def test_retry_destinations_and_lineage(ops, tmp_path):
    ops['RELAY_RUN'] = tmp_path
    ops['SCRATCH'] = tmp_path / 'scratch'
    paths = ops['attempt_paths']()
    assert [p.name for p in paths[1:]] == [ops['SESSION']] * 3
    assert len(set(paths)) == 4
    ops['require_unused'](paths)
    ops['require_parent_is_tip']()
    paths[3].mkdir(parents=True)
    with pytest.raises(RuntimeError, match='already exists'):
        ops['require_unused'](paths)
    ops['SESSION'] = 'session-e-retry2'
    ops['require_unused'](ops['attempt_paths']())
    with pytest.raises(RuntimeError, match='Unresolved prior attempt session-e-retry1'):
        ops['require_parent_is_tip']()
    paths[1].mkdir()
    with pytest.raises(RuntimeError, match='Another E training destination'):
        ops['require_parent_is_tip']()


@pytest.mark.parametrize('result_change', [{}, {'trainer_exit': None}, {'drive_training_output': True}])
def test_prior_claim_requires_independently_pinned_no_output_result(ops, tmp_path, result_change):
    ops['RELAY_RUN'] = tmp_path
    label = 'session-e-retry1'
    ops['SESSION'] = 'session-e-retry2'
    claim = tmp_path / 'attempt-evidence' / label
    result = claim / 'result'
    result.mkdir(parents=True)
    binding = dict(run_id=ops['RUN_ID'], session=label, runtime_receipt_sha256='1' * 64,
                   parent_receipt_sha256=ops['PARENT_PIN'])
    ops['write_json'](claim / 'start.json', binding)
    ops['write_json'](result / 'result.json', dict(dict(binding, trainer_exit=1,
        scratch_training_output=False, drive_training_output=False, local_receipt_pins={}), **result_change))
    pin = d6b_relay.seal(result, dict(kind='trainer-attempt', run_id=ops['RUN_ID'], session=label))
    for pins in ({}, {label: '0' * 64}):
        ops['REVIEWED_NO_OUTPUT_RECEIPTS'] = pins
        with pytest.raises(RuntimeError, match='Unresolved prior attempt'):
            ops['require_parent_is_tip']()
    ops['REVIEWED_NO_OUTPUT_RECEIPTS'] = {label: pin}
    if result_change:
        with pytest.raises(RuntimeError, match='Unresolved prior attempt'):
            ops['require_parent_is_tip']()
    else:
        ops['require_parent_is_tip']()
        (result / 'result.json').write_text('{}')
        with pytest.raises(RuntimeError, match='Unresolved prior attempt'):
            ops['require_parent_is_tip']()


def test_failed_runtime_readback_clears_training_gate(notebook, ops, tmp_path):
    ops.update(SCRATCH=tmp_path, runtime_pin='pin', VERIFIED_RUNTIME_PIN=(ops['SESSION'], 'pin'))

    def readback(*args):
        raise ValueError('Receipt mismatch')

    ops['remote_verify'] = readback
    with pytest.raises(ValueError, match='Receipt mismatch'):
        exec(code(notebook, 'RUNTIME_REMOTE_ID ='), ops)
    assert ops['VERIFIED_RUNTIME_PIN'] is None
    ops['PROBE_PASSED'] = True
    launch = code(notebook, '# Set True in the private copy')
    with pytest.raises(RuntimeError, match='Independently read back'):
        exec(launch.replace('EXECUTE_APPROVED_SEGMENT = False', 'EXECUTE_APPROVED_SEGMENT = True'), ops)


def test_remote_readback_authenticates_receipt_before_members(notebook, ops, tmp_path):
    exec(code(notebook, 'def remote_children('), ops)
    source = tmp_path / 'relay'
    source.mkdir()
    (source / 'preflight-runtime.json').write_text('{}')
    pin = d6b_relay.seal(source, {'kind': 'runtime-preflight'})
    reads = []

    def fetch(item, dest):
        reads.append(item['name'])
        with dest.open('xb') as out:
            out.write((source / item['name']).read_bytes())

    ops['from_drive'] = fetch
    ops['remote_children'] = lambda folder: {
        p.name: {'name': p.name, 'size': p.stat().st_size} for p in source.iterdir()}
    ops['command'] = lambda script, dest, flag, sha: d6b_relay.verify(dest, sha)
    with pytest.raises(RuntimeError, match='Remote receipt SHA mismatch'):
        ops['remote_verify']('mock', tmp_path / 'bad', '0' * 64)
    assert reads == ['receipt.json']
    ops['remote_verify']('mock', tmp_path / 'good', pin)
    assert reads == ['receipt.json', 'receipt.json', 'preflight-runtime.json']


def test_child_nonzero_and_tail_traceback_are_preserved(ops, tmp_path):
    ops['CODE'] = tmp_path
    log = tmp_path / 'trainer.log'
    command = [sys.executable, '-u', '-c', "print('start'); print('x'*1024); raise RuntimeError('child error')"]
    assert ops['run_logged'](command, log, limit=160) == 1
    assert log.stat().st_size < 360
    assert log.read_bytes().startswith(b'start')
    assert b'intermediate output omitted' in log.read_bytes()
    assert b'RuntimeError: child error' in log.read_bytes()
    with pytest.raises(FileExistsError):
        ops['run_logged'](command, log, limit=160)


def test_launch_records_pre_output_failure_and_refuses_replay(notebook, ops, tmp_path):
    ops.update(SCRATCH=tmp_path/'scratch', RELAY_RUN=tmp_path/'relay',
               runtime_pin='pin', VERIFIED_RUNTIME_PIN=(ops['SESSION'], 'pin'),
               PROBE_PASSED=True, expected_software=runtime()['runtime']['software'],
               origin_data={'runtime_marker': 'new-marker'}, smoked=runtime(),
               git=lambda verb, *args: ops['COMMIT'] if verb == 'rev-parse' else '',
               drive_free=lambda: 4_000_000_000, probe=lambda mode: (runtime(), ''),
               shutil=SimpleNamespace(disk_usage=lambda path: SimpleNamespace(free=8 * 1024**3)),
               seal=lambda *args: 'attempt-pin', copy=lambda *args: None)
    ops['SCRATCH'].mkdir()
    ops['RELAY_RUN'].mkdir()
    calls = []

    def fail(args, path):
        calls.append(args)
        path.write_text('child traceback')
        return 1

    ops['run_logged'] = fail
    launch = code(notebook, '# Set True in the private copy').replace(
        'EXECUTE_APPROVED_SEGMENT = False', 'EXECUTE_APPROVED_SEGMENT = True')
    with pytest.raises(subprocess.CalledProcessError) as error:
        exec(launch, ops)
    assert error.value.returncode == 1
    assert ops['attempt_pin'] == 'attempt-pin'
    result = json.loads((ops['SCRATCH'] / 'attempt-result/result.json').read_bytes())
    assert result['trainer_exit'] == 1
    assert not result['scratch_training_output'] and not result['drive_training_output']
    assert not result['local_receipt_pins']
    with pytest.raises(RuntimeError, match='already exists'):
        exec(launch, ops)
    assert len(calls) == 1
