import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/OUEM_D8D_Matched_Colab.ipynb'
SMOKE = ROOT / 'notebooks/OUEM_D8C_Synthetic_T4_Smoke.ipynb'


def code_cells(path):
    return [''.join(c['source']) for c in json.loads(path.read_bytes())['cells'] if c['cell_type'] == 'code']


@pytest.fixture
def ops():
    module = {}
    smoke = next(cell for cell in code_cells(SMOKE) if 'def api_readback' in cell)
    exec(compile(smoke, 'd8c_helpers', 'exec'), module)
    code = next(cell for cell in code_cells(NOTEBOOK) if 'def authorize' in cell)
    exec(compile(code, 'd8d_guards', 'exec'), module)
    return module


@pytest.fixture
def settings():
    return dict(action='step-zero', owner_approved=True, campaign='d8-private', plan='1'*64, order='2'*64,
                archive='3'*64, control='4'*64, seed='5'*64, seed_source=[],
                arm='', target=0, step0={}, parent={}, reset_note='')


def select_segment(settings, target=824):
    settings.update(action='segment', arm='B', target=target, step0=dict(
        receipt='6'*64, reviewed='6'*64, record='step-zero', evidence='7'*64,
        attempt='attempt-shared-0', profile='8'*64))
    if target == 1648:
        settings.update(parent=dict(receipt='9'*64, record='b-0824'), reset_note='Owner deleted the prior runtime.')


def test_notebook_keeps_preflight_update_and_readback_separate():
    cells = code_cells(NOTEBOOK)
    for cell in cells:
        compile(cell, 'd8d_cell', 'exec')
    data = json.loads(NOTEBOOK.read_bytes())
    assert all(not c['outputs'] and c['execution_count'] is None for c in data['cells'] if c['cell_type']=='code')
    assert 'owner_approved=False' in cells[0]
    assert '7f886396d45cb57e27b6bf741103b1991996b74d' in cells[0]
    assert hashlib.sha256(SMOKE.read_bytes().replace(b'\r\n',b'\n')).hexdigest() in cells[0]
    assert next(i for i,c in enumerate(cells) if "phase('preflight'" in c) < next(
        i for i,c in enumerate(cells) if "phase('staging'" in c) < next(
        i for i,c in enumerate(cells) if "phase('trainer'" in c)
    readback = next(c for c in cells if 'RUN_READBACK = False' in c)
    assert "'trainer-attempt'" not in readback and "OWNER_APPROVED_RELAY_RECOVERY = False" in readback


@pytest.mark.parametrize('change', [
    {'owner_approved': False}, {'arm': 'A'}, {'parent': {'receipt': '1'*64}},
    {'campaign': '../another-campaign'}, {'order': ''}, {'seed_source': ['..', 'seed']},
])
def test_step_zero_rejects_unapproved_or_mixed_settings(ops, settings, change):
    assert ops['authorize'](settings) == 'step-zero'
    settings.update(change)
    with pytest.raises(RuntimeError):
        ops['authorize'](settings)


@pytest.mark.parametrize('target', [824, 1648])
def test_segment_requires_reviewed_step_zero_and_seed_or_parent(ops, settings, target, tmp_path):
    select_segment(settings, target)
    assert ops['authorize'](settings) == f'b-{target:04d}'
    seed = tmp_path/'seed' if target == 824 else None
    parent = tmp_path/'parent' if target == 1648 else None
    args = ops['train_arguments'](settings, ['--approved-gpu'], seed, tmp_path/'zero', parent, 's-one', 4_000_000_000)
    assert ('--resume' in args) == (target == 1648)
    assert ('--seed-checkpoint' in args) == (target == 824)
    assert args[args.index('--reviewed-step-zero-sha256')+1] == settings['step0']['receipt']
    with pytest.raises(RuntimeError, match='capacity'):
        ops['train_arguments'](settings, [], seed, tmp_path/'zero', parent, 's-one', 3_999_999_999)
    settings['step0']['reviewed'] = '9'*64
    with pytest.raises(RuntimeError, match='reviewed shared Step 0'):
        ops['authorize'](settings)


def test_step_zero_and_readback_cannot_launch_a_segment(ops, settings, tmp_path):
    seed = tmp_path/'seed'
    args = ops['train_arguments'](settings, [], seed, None, None, '', 9_000_000_000)
    assert args[0] == 'step-zero' and '--arm' not in args and '--resume' not in args
    with pytest.raises(RuntimeError, match='capacity'):
        ops['train_arguments'](settings, [], seed, None, None, '', 8_999_999_999)
    settings.update(action='readback', arm='B', target=1648)
    assert ops['authorize'](settings) == 'b-1648'
    with pytest.raises(RuntimeError, match='unavailable'):
        ops['train_arguments'](settings, [], seed, None, None, '', 99_000_000_000)


def test_recovered_824_requires_its_own_evidence_and_the_original_claim(ops, settings):
    select_segment(settings, 1648)
    handoff = settings['parent']
    handoff['record'] = 'b-0824-recovery-0123456789ab'
    with pytest.raises(RuntimeError, match='recovery proof'):
        ops['authorize'](settings)
    handoff['recovery'] = dict(attempt='attempt-recovery', evidence='a'*64)
    assert ops['authorize'](settings) == 'b-1648'
    detail = dict(binding_sha256='b'*64, session='first')
    claim = dict(binding_sha256='b'*64, session='first', start=0, parent_receipt_sha256=None)
    proof = dict(status='RELAY_RECOVERED', slot='b-0824', record=handoff['record'],
                 receipt=handoff['receipt'], session='first')
    ops['check_parent_claim'](claim, detail, None, proof, handoff, 'b-0824')
    with pytest.raises(RuntimeError, match='Recovery proof'):
        ops['check_parent_claim'](claim, detail, None, dict(proof, receipt='0'*64), handoff, 'b-0824')
    with pytest.raises(RuntimeError, match='claim'):
        ops['check_parent_claim'](dict(claim, start=824), detail, None, proof, handoff, 'b-0824')


def test_checked_plan_binds_exact_order_and_execution_commit(ops, settings, tmp_path):
    schedule = dict(train=list(range(1648)), val=list(range(25)), historical_val=list(range(18)))
    def encode(value):
        return (json.dumps(value,sort_keys=True,separators=(',', ':'))+'\n').encode()
    order = hashlib.sha256(encode(schedule)).hexdigest()
    commit = 'a'*40
    pair = dict(schema='ouem-d8-pair-v1',schedule=schedule,arms={
        arm:dict(arm=arm,run_id='d8-'+arm.lower(),commit=commit,schedule_sha256=order,
                 bundle_sha256=settings['control'],seed={'receipt_sha256':settings['seed']},
                 config={'total':1648,'save_every':824,'eval_every':824}) for arm in ('A','B')
    })
    path = tmp_path/'pair.json'
    path.write_bytes(encode(pair))
    settings.update(plan=hashlib.sha256(path.read_bytes()).hexdigest(),order=order)
    assert ops['checked_plan'](path,settings,commit)==pair
    with pytest.raises(RuntimeError, match='binding'):
        ops['checked_plan'](path,settings,'b'*40)
    with pytest.raises(RuntimeError, match='schedule'):
        ops['checked_plan'](path,dict(settings,order='f'*64),commit)


@pytest.mark.parametrize('variant', ['same-boot', 'changed-profile', 'wrong-lr', 'wrong-sample', 'valid'])
def test_parent_guard(ops, tmp_path, variant):
    binding = {'run_id':'d8-b'}
    schedule = {'train':list(range(1648))}
    previous = dict(runtime_id='old', boot_id='old-boot', software={'driver':'same'})
    current = dict(runtime_id='new', boot_id='new-boot', software={'driver':'same'})
    boundary = dict(binding=binding, completed=824, step0_sha256='1'*64, last_lr=3e-5,
                    next_lr=2e-5, next_item=824, runtime_id='old')
    if variant == 'same-boot':
        current['boot_id']='old-boot'
    if variant == 'changed-profile':
        current['software']={'driver':'other'}
    if variant == 'wrong-lr':
        boundary['next_lr']=3e-5
    if variant == 'wrong-sample':
        boundary['next_item']=825
    ops['write_json'](tmp_path/'boundary.json',boundary)
    ops['write_json'](tmp_path/'receipt.json',{'details':dict(completed=824,kind='checkpoint',
                                run_id='d8-b',parent=None,environment=previous)})
    pin=ops['sha'](tmp_path/'receipt.json')
    pair=dict(arms={'B':binding},schedule=schedule)
    if variant == 'valid':
        ops['check_parent'](tmp_path,pair,'B',pin,'1'*64,current,(3e-5,2e-5))
    else:
        with pytest.raises(RuntimeError,match='Parent boundary'):
            ops['check_parent'](tmp_path,pair,'B',pin,'1'*64,current,(3e-5,2e-5))


@pytest.mark.parametrize('kind, expected', [('rate403',2),('rate429',2),('persistent',2),
                                            ('permission',1),('interrupt',1),('integrity',1)])
def test_drive_read_retry_is_bounded_and_only_for_read_failures(ops, monkeypatch, kind, expected):
    class HttpError(Exception):
        def __init__(self, code, reason):
            self.resp=SimpleNamespace(status=code)
            self.content=json.dumps({'error':{'errors':[{'reason':reason}]}}).encode()

    delays, connections, calls = [], [], []
    monkeypatch.setattr(ops['time'],'sleep',delays.append)
    def connect():
        value = object()
        connections.append(value)
        return value

    def action(service):
        calls.append(service)
        if len(calls)==1 or kind=='persistent':
            if kind in ('rate403','persistent'):
                raise HttpError(403,'rateLimitExceeded')
            if kind=='rate429':
                raise HttpError(429,'tooManyRequests')
            if kind=='permission':
                raise HttpError(403,'insufficientPermissions')
            if kind=='interrupt':
                raise KeyboardInterrupt()
            raise ValueError('integrity mismatch')
        return 'complete'

    reader=ops['make_reader'](ops['DriveReader'],connect,HttpError,())
    if kind in ('rate403','rate429'):
        assert reader.run('mock read only',action)=='complete'
    else:
        with pytest.raises((HttpError,KeyboardInterrupt,ValueError,ConnectionError)):
            reader.run('mock read only',action)
    assert calls==connections and len(connections)==expected
    assert delays==([90] if expected==2 else [])


def test_drive_http_pacing_waits_between_requests(ops, monkeypatch):
    clock, sleeps, sent = [10.], [], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setitem(ops, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    paced = ops['paced_request'](lambda name: sent.append(name) or name)
    assert paced('metadata') == 'metadata'
    clock[0] += .5
    assert paced('media chunk') == 'media chunk'
    assert sent == ['metadata', 'media chunk'] and sleeps == [1.]


@pytest.fixture
def preservation(ops, settings, tmp_path):
    run = tmp_path/'runtime'
    evidence = run/'evidence'
    attempt = 'attempt-synthetic'
    remote = tmp_path/'drive'/'attempts'/attempt
    evidence.mkdir(parents=True)
    remote.mkdir(parents=True)
    ops.update(S=settings, RUNDIR=run, EVIDENCE=evidence, REMOTE=remote, ATTEMPT=attempt,
               API=object(), shutil=shutil)
    source = next(c for c in code_cells(NOTEBOOK) if 'def preserve_attempt' in c)
    return SimpleNamespace(ops=ops, run=run, evidence=evidence, remote=remote, attempt=attempt,
                           execute=lambda: exec(compile(source, 'd8d_section7', 'exec'), ops))


def install_test_readback(fixture, interruption=None, retry=False):
    ops = fixture.ops
    target = fixture.remote/'evidence'

    def remote_folder(api, campaign, *parts):
        assert api is ops['API'] and campaign == ops['S']['campaign']
        assert parts == ('attempts', fixture.attempt, 'evidence')
        return target

    def item(api, folder, name):
        path = folder/name
        if path.is_dir():
            return {'id': path, 'mimeType': ops['FOLDER_MIME']}
        return {'id': path, 'size': path.stat().st_size}

    def download(api, item, path, size):
        assert api is ops['API']
        if retry and path.name == 'index.json':
            diagnostic = fixture.evidence/'drive-read-failures'/'new.json'
            diagnostic.parent.mkdir(exist_ok=True)
            ops['write_json'](diagnostic, {'status': 'RETRY', 'attempt': 1})
        if interruption is not None:
            raise interruption
        data = item['id'].read_bytes()
        assert len(data) == size
        with path.open('xb') as output:
            output.write(data)

    ops.update(remote_folder=remote_folder, remote_item=item, download_member=download)


@pytest.mark.parametrize('phase', ['setup', 'preflight', 'plan', 'staging'])
def test_section7_preserves_failed_phase_without_downstream_cells(preservation, phase):
    p = preservation
    # These are the state and files available at the point the operator skips to Section 7.
    select_segment(p.ops['S'])
    p.ops['write_json'](p.evidence/(phase+'.json'), {'status': 'FAILED', 'phase': phase})
    expected = {phase+'.json'}
    if phase == 'staging':
        campaign = p.run/'campaign'
        claim = campaign/'claims'/'arm-b'/'from-0000'
        claim.mkdir(parents=True)
        p.ops['write_json'](claim/'claim.json', {'start': 0})
        p.ops.update(PAIR={'arms': {'B': {'run_id': 'arm-b'}}}, CAMPAIGN=campaign)
        expected.add('claim.json')
    assert not {'OUT', 'PROFILE', 'read_sealed', 'PY'} & p.ops.keys()
    install_test_readback(p)
    p.execute()
    index = p.remote/'evidence/index.json'
    manifest = p.ops['read_json'](index)
    assert set(manifest['files']) == expected
    proof = p.ops['read_json'](p.remote/'evidence-readback.json')
    assert proof['status'] == 'REMOTE_READBACK_PASS' and proof['receipt_sha256'] == p.ops['sha'](index)
    assert proof['members'] == len(expected)
    assert proof['bytes'] == index.stat().st_size + sum(m['size'] for m in manifest['files'].values())
    assert proof['seconds'] >= 0 and (p.run/'evidence-readback.json').is_file()
    assert not (p.remote/'evidence/evidence-readback.json').exists()


@pytest.mark.parametrize('interruption', [None, RuntimeError('integrity mismatch'), KeyboardInterrupt()])
def test_section7_post_index_diagnostics_keep_sealed_index(preservation, interruption):
    p = preservation
    prior = p.evidence/'drive-read-failures'/'prior.json'
    prior.parent.mkdir()
    p.ops['write_json'](prior, {'status': 'HOLD', 'attempt': 2})
    install_test_readback(p, interruption=interruption, retry=True)
    if interruption is None:
        p.execute()
    else:
        with pytest.raises(type(interruption)):
            p.execute()
    index = p.remote/'evidence/index.json'
    assert set(p.ops['read_json'](index)['files']) == {'drive-read-failures/prior.json'}
    sidecar = p.ops['read_json'](p.remote/'evidence-readback-diagnostics.json')
    assert sidecar['index_sha'] == p.ops['sha'](index)
    assert sidecar['entries'] == [{'status': 'RETRY', 'attempt': 1}]
    assert (p.run/'evidence-readback-diagnostics.json').read_bytes() == (
        p.remote/'evidence-readback-diagnostics.json').read_bytes()
    assert (p.remote/'evidence-readback.json').is_file() == (interruption is None)
    if interruption is not None:
        assert type(interruption).__name__ in sidecar['error']
    else:
        assert sidecar['error'] is None


@pytest.mark.parametrize('prepare', ['unmounted', 'attempt-not-created'])
def test_section7_guides_local_preservation_if_drive_unavailable(preservation, prepare, capsys):
    p = preservation
    original = p.evidence/'setup.json'
    p.ops['write_json'](original, {'status': 'FAILED'})
    if prepare == 'unmounted':
        del p.ops['REMOTE']
    else:
        p.ops['REMOTE'] = p.remote.with_name('missing-attempt')
    p.execute()
    assert original.is_file() and str(p.evidence) in capsys.readouterr().out
    assert not (p.remote/'evidence').exists()
