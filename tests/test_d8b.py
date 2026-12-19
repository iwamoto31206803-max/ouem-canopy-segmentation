import copy
import math
import random
import shutil
import sys
from itertools import chain, repeat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import d8b_eval as assessment
import d8b_train as d8
import d6b_relay as relay
from d6a3_produce import identifier
from d6a_research_qa import sha, strict_json
from m1_7_g3a_eval import count_metrics
from research_val18_recovery import verified_load
from test_d6b import StochasticToy


def synthetic_data(train=4, fresh=2, groups=2):
    rgb = torch.full((1, 3, 224, 224), .25)
    empty = torch.zeros((1, 224, 224), dtype=torch.long)
    tree = torch.ones_like(empty)

    def patch(row, split):
        return rgb, tree if row['image_id'] % 2 else empty, {}

    samples = {i: dict(split='train' if i <= train else 'val', oam_id=str(i % groups),
                       grid={'shape': [226, 226]}) for i in range(1, train + fresh + 1)}
    return SimpleNamespace(identity={'dataset_id': d8.D7_ID}, samples=samples,
                           crop_positions={i: [(1, 1)] for i in samples}, patch=patch)


def historical(data):
    return SimpleNamespace(identity={'fixture': 'historical'},
                           entries=[dict(image_id=i, oam_id=str(i), crop_xywh=[1, 1, 224, 224])
                                    for i in d8.training.VAL], patch=data.patch)


def toy_seed(folder, data, val):
    binding, schedule = d8.legacy.make_binding(dict(commit='1'*40, initializer_sha256=d8.training.INITIALIZER),
                         '2'*64, data, val, run_id='synthetic-d7', total=4, save_every=2, eval_every=2)
    binding.update(schema=d8.legacy.D7_PLAN, kind=d8.legacy.D7_KIND)
    model = StochasticToy()
    model.register_buffer('test_buffer', torch.tensor(1.75))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x, y, _ = data.patch(schedule['train'][0], 'train')
    d8.training.update(model, optimizer, x, y)
    assert optimizer.state
    folder.mkdir()
    state = d8.legacy.snapshot(model, optimizer, 'cpu', binding, schedule, 'd7-parent',
                               {'software': {'different': 'D7'}}, None, 2)
    checkpoint = folder / 'checkpoint.pth'
    d8._checkpoint(checkpoint, state)
    details = dict(kind='checkpoint', run_id=binding['run_id'], completed=2,
                   binding_sha256=identifier(binding), session=state['session'],
                   parent=state['parent'], environment=state['environment'])
    pin = relay.seal(folder, details)
    return dict(run_id=binding['run_id'], step=2, binding_sha256=identifier(binding),
                receipt_sha256=pin, sha256=sha(checkpoint), size=checkpoint.stat().st_size,
                model_fingerprint=state['fingerprints']['model'], architecture=d8.ARCHITECTURE,
                initializer_sha256=d8.training.INITIALIZER), state


def toy_factory():
    model = StochasticToy()
    model.register_buffer('test_buffer', torch.tensor(0.))
    return model


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def campaign(tmp_path):
    data = synthetic_data()
    val = historical(data)
    source = tmp_path/'seed'
    seed, d7_state = toy_seed(source, data, val)
    pair = d8.pair_plan('2'*64, data, val, '3'*40, {'A': 'arm-a', 'B': 'arm-b'}, seed, total=4, cadence=2)
    env = {'software': {'torch': str(torch.__version__)}, 'runtime_id': 'start'}
    for root in ('ledger', 'reference-ledger'):
        (tmp_path/root).mkdir()
    # Independent readback away from the training scratch and its relay copy.
    pin0 = d8.step_zero(data, val, pair, d8.load_seed(source, seed, toy_factory), 'cpu', env,
                       tmp_path/'start', tmp_path/'backup-start')
    start0 = tmp_path/'step0-readback'
    relay.copy(tmp_path/'backup-start/step-zero', pin0, start0)

    def segment(name, arm='B', resume=None, receipt=None, **kwargs):
        model = toy_factory() if resume else d8.load_seed(source, seed, toy_factory)
        return d8.run_segment(data, val, kwargs.pop('pair', pair), arm, model, 'cpu',
                              kwargs.pop('environment', dict(env, runtime_id=name)), name,
                              tmp_path/f'output-{name}', tmp_path/f'backup-{name}',
                              ledger=tmp_path/'ledger', step0=start0, step0_sha=pin0,
                              resume=resume, receipt_sha=receipt, **kwargs)

    return SimpleNamespace(data=data, val=val, source=source, seed=seed, d7_state=d7_state,
                           pair=pair, step0=start0, pin0=pin0, env=env, segment=segment)


def checkpoint(tmp_path, label, result):
    source = tmp_path / f'backup-{label}' / result['name']
    pin = result['receipt_sha256']
    folder = tmp_path / f'readback-{label}'
    relay.copy(source, pin, folder)
    return folder, pin


def read_state(folder, pin):
    member = relay.verify(folder, pin)['files']['checkpoint.pth']
    return verified_load(folder/'checkpoint.pth', member['sha256'], member['size'], torch)


def records(folder):
    return [strict_json(line) for line in (folder/'updates.jsonl').read_bytes().splitlines()]


def test_full_plan_and_cosine_indexes():
    data = synthetic_data(1648, 25, 227)
    spec = dict(schema=d8.D7_SCHEMA, initializer_sha256=d8.training.INITIALIZER)
    pair = d8.make_pair(spec, '2'*64, data, historical(data), '3'*40, {'A': 'fixed', 'B': 'cosine'})
    a, b = (pair['arms'][arm] for arm in ('A', 'B'))
    assert a['schedule_sha256'] == b['schedule_sha256'] == identifier(pair['schedule'])
    assert 'lr' not in pair['schedule']['config']
    assert a['policy'] != b['policy'] and a['run_id'] != b['run_id']
    assert a['seed'] == b['seed'] == d8.seed_pin()
    assert a['config']['adamw'] == b['config']['adamw'] == dict(lr=3e-5, weight_decay=.01,
                                                              betas=[.9, .999], eps=1e-8)
    assert a['config']['total'] == 1648 and a['config']['save_every'] == a['config']['eval_every'] == 824
    expected = list(range(1, 1649))
    random.Random(0).shuffle(expected)
    assert [row['image_id'] for row in pair['schedule']['train']] == expected
    rates = [d8.learning_rate(b, u) for u in range(1, 1649)]
    assert rates[0] == 3e-5 and rates[-1] == 3e-6
    assert rates[823] > (3e-5 + 3e-6) / 2 > rates[824]
    assert all(x > y for x, y in zip(rates, rates[1:]))
    assert {d8.learning_rate(a, u) for u in range(1, 1649)} == {3e-5}
    assert d8.next_rate(b, 824) == rates[824] and d8.next_rate(b, 1648) is None
    for bad_step in (0, 1649, True):
        with pytest.raises(ValueError, match='out of range'):
            d8.learning_rate(b, bad_step)
    with pytest.raises(ValueError, match='run IDs'):
        d8.make_pair(spec, '2'*64, data, historical(data), '3'*40, {'A': 'Same', 'B': 'same'})


def test_warm_start_only_both_arms(campaign):
    st = campaign.d7_state
    start = d8.read_start(campaign.step0, campaign.pin0, campaign.pair, campaign.env['software'])
    assert st['fingerprints']['model'] == start['model']
    assert st['fingerprints']['optimizer'] != start['optimizer'] and st['fingerprints']['rng'] != start['rng']
    for arm in ('A', 'B'):
        model = d8.load_seed(campaign.source, campaign.seed, toy_factory)
        assert model.test_buffer.item() == 1.75
        optimizer = d8.fresh_state(model, campaign.pair['arms'][arm], 'cpu')
        assert not optimizer.state and all(p.requires_grad for p in model.parameters())
        assert d8.start_pins(model, optimizer, 'cpu') == start
    for field, value, reason in [
        ('receipt_sha256', '0'*64, 'PIN'),
        ('step', 3, 'receipt binding'),
        ('binding_sha256', '0'*64, 'receipt binding'),
        ('initializer_sha256', '0'*64, 'initializer'),
        ('architecture', 'unsupported', 'lineage'),
        ('model_fingerprint', '0'*64, 'fingerprint'),
    ]:
        with pytest.raises(ValueError, match=reason):
            d8.load_seed(campaign.source, dict(campaign.seed, **{field: value}), toy_factory)


def test_cold_resume_equals_uninterrupted(campaign, tmp_path):
    c = campaign
    first = c.segment('first')
    parent, pin = checkpoint(tmp_path, 'first', first)
    old = read_state(parent, pin)
    assert old['fingerprints']['optimizer'] != c.d7_state['fingerprints']['optimizer']
    assert old['next_item'] == c.pair['schedule']['train'][2]
    boundary = strict_json((parent/'boundary.json').read_bytes())
    assert boundary['last_lr'] == d8.learning_rate(c.pair['arms']['B'], 2)
    assert boundary['next_lr'] == d8.learning_rate(c.pair['arms']['B'], 3)
    shutil.rmtree(tmp_path/'output-first')
    second = c.segment('second', resume=parent, receipt=pin)
    final, final_pin = checkpoint(tmp_path, 'second', second)
    resumed = read_state(final, final_pin)

    # Same policy and updates in one uninterrupted CPU sequence.
    arm = c.pair['arms']['B']
    model = d8.load_seed(c.source, c.seed, toy_factory)
    opt = d8.fresh_state(model, arm, 'cpu')
    losses = []
    for item in c.pair['schedule']['train']:
        opt.param_groups[0]['lr'] = d8.learning_rate(arm, item['step'])
        x, y, _ = c.data.patch(item, 'train')
        losses.append(d8.training.update(model, opt, x, y))
    assert resumed['fingerprints'] == d8.start_pins(model, opt, 'cpu')
    tracked = records(parent) + records(final)
    assert [row['step'] for row in tracked] == [1, 2, 3, 4]
    for row, item in zip(tracked, c.pair['schedule']['train'], strict=True):
        assert {key: row[key] for key in item} == item
    assert [row['lr'] for row in tracked] == [d8.learning_rate(arm, u) for u in (1, 2, 3, 4)]
    assert [row['loss'] for row in tracked] == losses
    assert second['parent']['receipt_sha256'] == pin and resumed['next_item'] is None
    single = assessment.compare(c.pair, c.step0, c.pin0, {'B': (final, final_pin)})
    assert single['triage']['status'] == single['disposition'] == 'INCOMPLETE'
    assert single['pair_sha256'] == identifier(c.pair) and single['step0_receipt_sha256'] == c.pin0
    assert single['arms'] == {'B': {'run_id': 'arm-b', 'receipt_sha256': final_pin}}
    with pytest.raises(ValueError, match='boundary or profile mismatch'):
        assessment.compare(c.pair, c.step0, c.pin0, {'A': (final, final_pin)})

    a1 = c.segment('a-first', arm='A')
    a_parent, a_pin = checkpoint(tmp_path, 'a-first', a1)
    interim = assessment.compare(c.pair, c.step0, c.pin0, {'A': (a_parent, a_pin), 'B': (parent, pin)})
    assert interim['disposition'] == 'INTERMEDIATE' and interim['triage']['status'] == 'INCOMPLETE'
    assert interim['arms']['A']['receipt_sha256'] == a_pin
    a2 = c.segment('a-second', arm='A', resume=a_parent, receipt=a_pin)
    a_final, a_final_pin = checkpoint(tmp_path, 'a-second', a2)
    combined = assessment.compare(c.pair, c.step0, c.pin0,
                                  {'A': (a_final, a_final_pin), 'B': (final, final_pin)})
    assert combined['step'] == 4 and combined['disposition'] == 'FINAL'
    assert combined['pair_sha256'] == identifier(c.pair) and combined['step0_receipt_sha256'] == c.pin0
    assert combined['arms'] == {'A': {'run_id': 'arm-a', 'receipt_sha256': a_final_pin},
                                'B': {'run_id': 'arm-b', 'receipt_sha256': final_pin}}
    assert combined['triage']['status'] != 'INCOMPLETE'
    assert set(combined['deltas']['fresh_val25']) == {'A_minus_step0', 'B_minus_step0', 'B_minus_A'}
    with pytest.raises(ValueError, match='matched update counts'):
        assessment.compare(c.pair, c.step0, c.pin0, {'A': (a_parent, a_pin), 'B': (final, final_pin)})


def test_wrong_parent_schedule_profile_and_duplicates(campaign, tmp_path):
    c = campaign
    first = c.segment('first')
    folder, pin = checkpoint(tmp_path, 'first', first)
    for kwargs, reason in [
        (dict(arm='A'), 'receipt binding'),
        (dict(environment={'software': {'torch': 'different'}}), 'profile mismatch'),
        (dict(environment=dict(c.env, runtime_id='first')), 'boundary or LR'),
        (dict(pair={**c.pair, 'schedule': {**c.pair['schedule'], 'val': []}}), 'schedule|binding'),
    ]:
        with pytest.raises(ValueError, match=reason):
            c.segment('invalid', resume=folder, receipt=pin, **kwargs)
    with pytest.raises(ValueError, match='receipt binding'):
        c.segment('seed-as-parent', resume=c.source, receipt=c.seed['receipt_sha256'])
    with pytest.raises(ValueError, match='PIN'):
        c.segment('wrong-pin', resume=folder, receipt='0'*64)
    with pytest.raises(FileExistsError):
        c.segment('duplicate-start')
    with pytest.raises(ValueError, match='New session'):
        c.segment('first')
    c.segment('resume', resume=folder, receipt=pin)
    with pytest.raises(FileExistsError):
        c.segment('duplicate-resume', resume=folder, receipt=pin)
    (folder/'checkpoint.pth').write_bytes(b'corruption')
    with pytest.raises(ValueError, match='SHA'):
        c.segment('corrupt', resume=folder, receipt=pin)


def test_wrong_run_and_resealed_off_cadence_parent(campaign, tmp_path):
    c = campaign
    first = c.segment('first')
    folder, pin = checkpoint(tmp_path, 'first', first)
    foreign = copy.deepcopy(c.pair)
    foreign['arms']['B']['run_id'] = 'other-B'
    with pytest.raises(ValueError, match='shared start'):
        c.segment('wrong-run', pair=foreign, resume=folder, receipt=pin)
    state = read_state(folder, pin)
    receipt = relay.verify(folder, pin)
    wrong = tmp_path/'off-cadence'
    wrong.mkdir()
    state.update(completed=1, next_item=c.pair['schedule']['train'][1])
    d8._checkpoint(wrong/'checkpoint.pth', state)
    d8.legacy.json_new(wrong/'boundary.json', {'completed': 1})
    wrong_pin = relay.seal(wrong, dict(receipt['details'], completed=1))
    with pytest.raises(ValueError, match='boundary or LR'):
        c.segment('wrong-step', resume=wrong, receipt=wrong_pin)


def test_failure_retains_partial_and_claim(campaign, tmp_path, monkeypatch):
    update = d8.training.update
    completed = 0

    def fail_second(*args):
        nonlocal completed
        if completed == 1:
            raise RuntimeError('interrupted synthetic update')
        completed += 1
        return update(*args)

    monkeypatch.setattr(d8.training, 'update', fail_second)
    with pytest.raises(RuntimeError, match='interrupted synthetic'):
        campaign.segment('failed')
    output = tmp_path/'output-failed'
    assert records(output/'pending')[0]['step'] == 1
    assert strict_json((output/'error.json').read_bytes())['completed_in_attempt'] == 1
    assert not list((tmp_path/'backup-failed').rglob('receipt.json'))
    assert (tmp_path/'ledger/arm-b/from-0000/claim.json').is_file()


def test_relay_receipt_last_and_time_reserve(campaign, tmp_path, monkeypatch):
    original = relay.check_files

    def incomplete(folder, receipt):
        if folder == tmp_path/'backup-failed-relay/checkpoint-0002':
            assert not (folder/'receipt.json').exists()
            raise OSError('copy verification failure')
        original(folder, receipt)

    monkeypatch.setattr(relay, 'check_files', incomplete)
    with pytest.raises(OSError, match='verification failure'):
        campaign.segment('failed-relay')
    assert (tmp_path/'output-failed-relay/checkpoint-0002/receipt.json').is_file()
    assert not (tmp_path/'backup-failed-relay/checkpoint-0002/receipt.json').exists()
    failure = strict_json((tmp_path/'output-failed-relay/error.json').read_bytes())
    local = failure['local_receipt']
    assert failure['phase'] == 'relay' and failure['elapsed_seconds'] >= failure['relay_seconds'] >= 0
    assert relay.verify(tmp_path/'output-failed-relay'/local['name'], local['receipt_sha256'])
    times = chain((0,), repeat(1500))
    with pytest.raises(ValueError, match='time reserve'):
        campaign.segment('expired', arm='A', clock=lambda: next(times))
    assert not list((tmp_path/'backup-expired').rglob('receipt.json'))


@pytest.mark.parametrize('phase, finished', [('evaluation', 1800), ('snapshot', 1801),
                                              ('checkpoint', 1810), ('relay', 1825), ('reserve', 1550)])
def test_segment_phase_caps_keep_valid_local_checkpoint(campaign, tmp_path, monkeypatch, phase, finished):
    now = 0
    invoked = []
    evaluate, snapshot, save, copy_receipt = d8.evaluate, d8.legacy.snapshot, d8._checkpoint, relay.copy

    def timed(name, action):
        def call(*args, **kwargs):
            nonlocal now
            invoked.append(name)
            result = action(*args, **kwargs)
            if name == phase or (phase == 'reserve' and name == 'evaluation'):
                now = finished
            return result
        return call

    monkeypatch.setattr(d8, 'evaluate', timed('evaluation', evaluate))
    monkeypatch.setattr(d8.legacy, 'snapshot', timed('snapshot', snapshot))
    monkeypatch.setattr(d8, '_checkpoint', timed('checkpoint', save))
    monkeypatch.setattr(relay, 'copy', timed('relay', copy_receipt))
    output, backup = tmp_path/'output-timed', tmp_path/'backup-timed'
    if phase in ('evaluation', 'snapshot'):
        with pytest.raises(ValueError, match='time cap before checkpoint'):
            campaign.segment('timed', clock=lambda: now)
        failure = strict_json((output/'error.json').read_bytes())
        assert failure['phase'] == 'checkpoint' and failure['local_receipt'] is None
        assert failure['elapsed_seconds'] == finished and failure['overrun_seconds'] == finished - 1800
        assert failure['time_cap_reached'] and (output/'pending/updates.jsonl').is_file()
        assert invoked == (['evaluation'] if phase == 'evaluation' else ['evaluation', 'snapshot'])
        assert not list(backup.rglob('receipt.json'))
        return

    result = campaign.segment('timed', clock=lambda: now)
    assert result['elapsed_seconds'] == finished
    assert result['overrun_seconds'] == max(0, finished - 1800)
    assert result['time_cap_reached'] == (finished >= 1800)
    assert relay.verify(output/result['name'], result['receipt_sha256'])
    if phase == 'checkpoint':
        assert result['status'] == 'LOCAL_CHECKPOINT_ONLY' and result['relay_status'] == 'SKIPPED_TIME_CAP'
        assert result['relay_seconds'] is None and 'relay' not in invoked
        assert not list(backup.rglob('receipt.json'))
    else:
        assert result['status'] == 'SEGMENT_COMPLETE' and result['relay_status'] == 'COMPLETE'
        assert result['relay_seconds'] == (finished if phase == 'relay' else 0)
        assert relay.verify(backup/result['name'], result['receipt_sha256'])


def test_compare_cli_keeps_sealed_inputs_read_only(campaign, tmp_path, monkeypatch):
    root = tmp_path/'campaign'
    root.mkdir()
    plan = root/'pair.json'
    d8.legacy.json_new(plan, campaign.pair)
    argv = ['d8b_train', 'compare', '--campaign', str(root), '--plan-sha256', sha(plan),
            '--step-zero', str(campaign.step0), '--step-zero-sha256', campaign.pin0, '--output']
    unsafe = campaign.step0/'would-mutate-receipt.json'
    monkeypatch.setattr(sys, 'argv', [*argv, str(unsafe)])
    with pytest.raises(ValueError, match='output overlaps'):
        d8.main()
    assert not unsafe.exists()
    output = tmp_path/'comparison.json'
    monkeypatch.setattr(sys, 'argv', [*argv, str(output)])
    d8.main()
    evidence = strict_json(output.read_bytes())
    assert evidence['triage']['status'] == evidence['disposition'] == 'INCOMPLETE'
    assert evidence['pair_sha256'] == sha(plan) and evidence['arms'] == {}


def test_plan_cli_rejects_wrong_bundle_before_reader(tmp_path, monkeypatch):
    bundle = tmp_path/'bundle'
    bundle.mkdir()
    control = bundle/'bundle.json'
    d8.legacy.json_new(control, {'schema': 'ouem-d6-input-v1'})
    monkeypatch.setattr(d8.legacy, 'git', lambda *args: '3'*40 if args[0] == 'rev-parse' else '')
    monkeypatch.setattr(d8, 'read_bundle', lambda *_: pytest.fail('D6 bundle was opened'))
    monkeypatch.setattr(sys, 'argv', ['d8b_train', 'plan', '--approved-real-inputs',
                        '--bundle', str(bundle), '--bundle-sha256', sha(control),
                        '--campaign', str(tmp_path/'campaign'), '--run-a', 'arm-a', '--run-b', 'arm-b'])
    with pytest.raises(ValueError, match='requires the frozen D7 bundle'):
        d8.main()


def test_actual_lr_logs_for_full_matched_schedule(tmp_path, monkeypatch):
    data = synthetic_data(1648, 25, 227)
    val = historical(data)
    model = toy_factory()
    seed = dict(run_id='synthetic', model_fingerprint=d8.fingerprint(model.state_dict()))
    pair = d8.pair_plan('5'*64, data, val, '3'*40, {'A': 'arm-a', 'B': 'arm-b'}, seed, total=1648, cadence=824)
    env = dict(software={'torch': str(torch.__version__)})
    seen = []

    def record(_, optimizer, x, y):
        seen.append(optimizer.param_groups[0]['lr'])
        if not optimizer.state:
            for param in optimizer.param_groups[0]['params']:
                param.grad = torch.zeros_like(param)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return 0.0

    monkeypatch.setattr(d8.training, 'update', record)
    def fixture_metrics(model, data, val, schedule, device, folder, resource, panels=False):
        d8.legacy.json_new(folder/'synthetic-metrics.json', {'fixture': True})

    monkeypatch.setattr(d8, 'evaluate', fixture_metrics)
    # The relay still verifies real receipt payloads, and every logged step and LR is read back.
    ledger = tmp_path/'ledger'
    ledger.mkdir()
    pin0 = d8.step_zero(data, val, pair, model, 'cpu', env, tmp_path/'start', tmp_path/'backup-start')
    for arm in ('A', 'B'):
        parent, parent_pin = None, None
        for end in (824, 1648):
            label = f'{arm}-{end}'
            result = d8.run_segment(data, val, pair, arm, copy.deepcopy(model), 'cpu', env, label,
                         tmp_path/f'output-{label}', tmp_path/f'backup-{label}', ledger=ledger,
                         step0=tmp_path/'start', step0_sha=pin0, resume=parent, receipt_sha=parent_pin)
            parent, parent_pin = checkpoint(tmp_path, label, result)
            rows = records(parent)
            expected = [d8.learning_rate(pair['arms'][arm], u) for u in range(end-823, end+1)]
            assert [r['step'] for r in rows] == list(range(end-823, end+1))
            assert [r['lr'] for r in rows] == expected == seen[-824:]
    assert len(seen) == 3296 and all(math.isfinite(lr) for lr in seen)


def test_metrics_exact_margins_undefined_and_pooled_cancellation():
    def result(tp, fp, fn, tn):
        return dict(micro=count_metrics(tp, fp, fn, tn))

    other = result(70, 40, 30, 860)
    # Exactly two points recall and one point absolute area error improvement.
    # The qualifying cohort still needs the precision/IoU constraint.
    good_a = result(40, 40, 60, 860)
    good_b = result(42, 48, 58, 852)
    base = result(42, 48, 58, 852)
    summaries = dict(fresh_val25=dict(A=good_a, B=good_b, step0=base),
                     historical_val18=dict(A=other, B=other, step0=other))
    # 40/80 vs 42/90 loses more than 2 pp precision. Retain this as a negative case.
    assert assessment.advancement(summaries, True)['status'] == 'MARGINS_NOT_MET'
    stable_a, stable_b = result(40, 70, 60, 830), result(42, 58, 58, 842)
    summaries['fresh_val25'] = dict(A=stable_a, B=stable_b, step0=stable_b)
    good = assessment.advancement(summaries, True)
    assert good['status'] == 'REVIEW_PAIRED_WINDOWS'
    assert good['margins']['fresh_val25']['recall_gain_pp'] == 2
    assert good['margins']['fresh_val25']['absolute_pooled_area_error_reduction_pp'] == 1
    assert assessment.advancement(summaries, False)['status'] == 'INCOMPLETE'
    summaries['fresh_val25']['step0'] = result(43, 57, 57, 843)
    assert assessment.advancement(summaries, True)['status'] == 'MARGINS_NOT_MET'
    summaries['historical_val18']['B'] = result(0, 0, 100, 900)
    assert assessment.advancement(summaries, True)['status'] == 'UNDEFINED_METRIC'

    windows = [dict(count_metrics(4, 20, 0, 76), ce=.2), dict(count_metrics(4, 0, 20, 76), ce=.3),
               dict(count_metrics(0, 0, 0, 100), ce=.1)]
    values = assessment.summarize(windows)
    assert values['micro']['absolute_area_error'] == 0
    assert values['macro']['metrics']['absolute_area_error'] == pytest.approx(.4/3)
    assert values['macro']['valid_image_counts']['tree_iou'] == 2
    assert values['diagnostics']['background_windows'] == 1
