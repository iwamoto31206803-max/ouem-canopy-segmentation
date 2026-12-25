import ast
import hashlib
import json
import sys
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
        service = SimpleNamespace(about=lambda: SimpleNamespace(
            get=lambda **kw: SimpleNamespace(execute=lambda **args: {'storageQuota': quota})))
        return ops['DriveReader'](lambda: service)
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


@pytest.mark.parametrize('error,retried', [
    (TimeoutError('timeout'), True),
    (UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'bad metadata'), True),
    (KeyboardInterrupt(), False),
    (ValueError('integrity failure'), False),
])
def test_drive_reader_reconnects_only_for_bounded_read_errors(ops, tmp_path, error, retried):
    connections = []
    calls = []

    def connect():
        connections.append(object())
        return connections[-1]

    def read(api):
        calls.append(api)
        raise error

    drive = ops['DriveReader'](connect)
    drive.evidence = tmp_path
    with pytest.raises(type(error)):
        drive.run('test read', read)
    assert len(calls) == len(connections) == (2 if retried else 1)
    assert calls == connections
    records = [json.loads(p.read_bytes()) for p in (tmp_path/'drive-read-failures').glob('*.json')]
    expected = ['RETRY', 'HOLD'] if retried else (['HOLD'] if isinstance(error, KeyboardInterrupt) else [])
    assert [r['status'] for r in sorted(records, key=lambda r: r['attempt'])] == expected


def test_member_retry_leaves_partial_and_starts_new_transfer(ops, tmp_path, monkeypatch):
    class Transfer:
        def __init__(self, output, connection, **kw):
            self.output, self.connection = output, connection

        def next_chunk(self, **kw):
            assert kw == {'num_retries': 0}
            if self.connection == 'broken':
                self.output.write(b'earlier partial')
                raise TimeoutError('read timeout')
            self.output.write(b'abc')
            return None, True

    monkeypatch.setitem(sys.modules, 'googleapiclient.http', SimpleNamespace(MediaIoBaseDownload=Transfer))
    names = iter(('broken', 'fresh'))

    def connect():
        name = next(names)
        return SimpleNamespace(files=lambda: SimpleNamespace(get_media=lambda **kw: name))

    reader = ops['DriveReader'](connect)
    reader.evidence = tmp_path
    reader.partials = tmp_path/'partials'
    reader.partials.mkdir()
    dest = tmp_path/'readback.bin'
    ops['download_member'](reader, {'id': 'drive-file', 'size': 3}, dest, 3)
    assert dest.read_bytes() == b'abc'
    partial, = reader.partials.iterdir()
    assert partial.read_bytes() == b'earlier partial'
    with pytest.raises(RuntimeError, match='destination already exists'):
        ops['download_member'](reader, {'id': 'drive-file', 'size': 3}, dest, 3)


def test_interrupted_final_readback_retains_original_index_and_failure_sidecar(cells, ops, tmp_path):
    remote, rundir = tmp_path/'remote', tmp_path/'scratch'
    evidence = rundir/'evidence'
    remote.mkdir()
    evidence.mkdir(parents=True)
    (evidence/'attempt.log').write_text('original evidence')

    def interrupt(*args):
        raise KeyboardInterrupt('owner stopped the network read')

    ops.update(REMOTE=remote, EVIDENCE=evidence, RUNDIR=rundir, API=None, SESSION='B', DRIVE_NAME='synthetic',
               remote_folder=lambda *args: 'folder', api_readback=interrupt)
    final_cell = next(''.join(c['source']) for c in cells if 'prior_diagnostics =' in ''.join(c['source']))
    with pytest.raises(KeyboardInterrupt, match='owner stopped'):
        exec(compile(final_cell, 'd8c-preservation', 'exec'), ops)
    index = remote/'evidence/index.json'
    assert index.read_bytes() == (rundir/'evidence-index.json').read_bytes()
    assert set(ops['read_json'](index)['files']) == {'attempt.log'}
    report = ops['read_json'](remote/'evidence-readback-diagnostics.json')
    assert report['evidence_sha256'] == ops['sha'](index) and 'KeyboardInterrupt' in report['error']
    assert not (remote/'evidence-readback.json').exists()


@pytest.fixture
def recovered_a(ops, tmp_path):
    def write(folder, name, content):
        ops['write_json'](folder/name, content)

    evidence, recovery, zero, one = [tmp_path/name for name in ('evidence', 'recovery', 'zero', 'one')]
    for folder in (evidence, recovery, zero, one, recovery/'state-1', evidence/'probe'):
        folder.mkdir()
    runtime, boot, commit, bundle, lock = 'a'*32, 'synthetic-a-boot', 'a'*40, 'b'*64, 'c'*64
    fingerprints = dict(model='d'*64, optimizer='e'*64, rng='f'*64)
    wheels = {'nvidia-wheel': {'path': '/wheel/lib', 'sha256': '1'*64}}
    driver = dict(identity={'sha256': {'/driver/lib': '2'*64}}, mapped_paths=['/driver/lib'])
    profile = dict(runtime_id=runtime, boot_id=boot, software=dict(
        wheel_lock_sha256=lock, mapped_libraries={'nvidia-wheel': '1'*64}, provider_driver=driver['identity']),
        mapped_libraries=wheels, mapped_driver_libraries=driver['mapped_paths'], application_imports=['trainer'])
    write(evidence/'probe', 'profile.json', profile)
    profile_pin = ops['sha'](evidence/'probe/profile.json')
    write(evidence, 'origin.json', dict(stage='A', runtime_id=runtime, boot_id=boot, expected_commit=commit,
                                       code_bundle_sha256=bundle))
    write(evidence, 'code-checkout.json', dict(status='PASS', result=dict(
        code_sha=commit, code_bundle_sha256=bundle, wheel_lock_sha256=lock)))
    write(evidence, 'trainer-preflight.json', dict(status='PASS', result={'profile_sha256': profile_pin}))
    schedule = dict(train=[{'step': 1, 'image_id': 'fixture-a'}, {'step': 2, 'image_id': 'fixture-b'}])
    binding = dict(run_id='smoke-B', commit=commit, schedule_sha256=ops['frozen_id'](schedule),
                   seed={'model_fingerprint': fingerprints['model']})
    pair = dict(arms={'B': binding}, schedule=schedule)
    (evidence/'pair.json').write_bytes((json.dumps(pair, sort_keys=True, separators=(',', ':'))+'\n').encode())
    plan = ops['sha'](evidence/'pair.json')
    claim = dict(binding_sha256=ops['frozen_id'](binding), session='a-'+runtime[:12], start=0,
                 parent_receipt_sha256=None)
    write(zero, 'receipt.json', dict(details=dict(kind='d8-step-zero', pair_sha256=plan,
                                                environment=profile, fingerprints=fingerprints), files={}))
    step0 = ops['sha'](zero/'receipt.json')
    (one/'checkpoint.pth').write_bytes(b'synthetic checkpoint')
    write(one, 'receipt.json', dict(details=dict(kind='checkpoint', run_id='smoke-B', completed=1,
               session=claim['session'], binding_sha256=claim['binding_sha256'], parent=None,
               environment=profile), files={'checkpoint.pth': {'size': 20}}))
    step1 = ops['sha'](one/'receipt.json')

    def prior_readback(folder, pin, sizes):
        return dict(status='REMOTE_READBACK_PASS', receipt_sha256=pin, members=len(sizes),
                    bytes=(folder/'receipt.json').stat().st_size+sum(sizes))

    write(evidence, 'step0-readback.json', prior_readback(zero, step0, []))
    write(recovery, 'step1-recovery-22222222-readback.json', prior_readback(one, step1, [20]))
    for folder in (zero, one):
        write(folder, 'mapped-libraries.json', wheels)
        write(folder, 'driver-libraries.json', driver)
    boundary = dict(completed=1, binding=binding, last_lr=3e-5, next_lr=3e-6,
                    next_item=schedule['train'][1], step0_sha256=step0, runtime_id=runtime)
    write(one, 'boundary.json', boundary)
    row = dict(schedule['train'][0], lr=3e-5, loss=0.5, memory={'max_reserved_bytes': 1024})
    (one/'updates.jsonl').write_text(json.dumps(row)+'\n')
    local_result = dict(name='checkpoint-0001', status='SEGMENT_COMPLETE', relay_status='COMPLETE',
                        completed=1, session=claim['session'], parent=None, receipt_sha256=step1)
    write(evidence, 'segment-result.json', local_result)
    handoff = dict(plan=plan, step0=step0, step1=step1, profile=profile_pin, evidence='4'*64, runtime=runtime)
    summary = dict(handoff, status='A_RECOVERED_FOR_REVIEW', original_evidence=handoff['evidence'],
                   fingerprints=fingerprints, lr=3e-5, next_lr=3e-6, loss=0.5, next_item=boundary['next_item'],
                   peak_reserved_bytes=1024, checkpoint_bytes=20)
    write(recovery, 'recovery-summary.json', summary)
    write(recovery/'state-1', 'result.json', {'status': 'PASS'})
    write(recovery/'state-1', 'child.log', dict(step=1, fingerprints=fingerprints))
    write(recovery, 'index.json', {'files': {'recovery-summary.json': {'sha256': '5'*64, 'size': 20}}})
    pins = dict(folder='recovery-11111111', index=ops['sha'](recovery/'index.json'), fingerprints=fingerprints)
    return SimpleNamespace(**locals())


@pytest.mark.parametrize('variant', ['recovered', 'ordinary', 'invalid-folder', 'same-index', 'wrong-original',
                                    'wrong-next-item', 'wrong-fingerprints', 'wrong-claim', 'wrong-checkout',
                                    'missing-normal', 'ambiguous', 'bad-readback'])
def test_a_handoff_binds_the_verifiable_path(ops, recovered_a, variant):
    a = recovered_a
    if variant in ('ordinary', 'ambiguous'):
        a.write(a.evidence, 'smoke-summary.json', dict(a.summary, status='A_READY_FOR_REVIEW',
                 checkpoint=a.handoff['step1'], stage='A', step=1))
    if variant in ('ordinary', 'missing-normal'):
        a.recovery, a.pins = None, {}
    if variant == 'invalid-folder':
        a.pins['folder'] = '../evidence'
    if variant == 'same-index':
        a.pins['index'] = a.handoff['evidence']
    if variant == 'wrong-claim':
        a.claim['start'] = 1
    if variant == 'wrong-checkout':
        a.commit = '8'*40
    if variant == 'bad-readback':
        path = next(a.recovery.glob('*-readback.json'))
        path.write_text(json.dumps(dict(ops['read_json'](path), bytes=99)))

    def verify():
        ops['validate_a_handoff'](a.handoff, a.pins)
        previous = ops['verify_a_origin'](a.evidence, a.handoff, a.commit, a.bundle, a.lock)
        row, boundary = ops['verify_a_provenance'](a.evidence, a.handoff, previous, a.pair,
                                                    a.zero, a.one, a.claim, a.local_result)
        summary = ops['a_handoff_summary'](a.evidence, a.recovery, a.handoff)
        if variant == 'wrong-original':
            summary['original_evidence'] = '0'*64
        if variant == 'wrong-next-item':
            summary['next_item'] = None
        fingerprints = a.fingerprints if variant != 'wrong-fingerprints' else dict(a.fingerprints, rng='0'*64)
        ops['verify_a_summary'](summary, a.recovery, a.handoff, a.pins, a.one, row, boundary, fingerprints)

    if variant in ('recovered', 'ordinary'):
        verify()
    else:
        with pytest.raises(RuntimeError):
            verify()
