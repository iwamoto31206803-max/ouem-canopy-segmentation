import errno
import json

import pytest

from test_d6a_research_qa import fixture  # noqa: F401
import d7a1_train_qa as d7
import d6a_research_qa as qa
from d6a3_produce import canonical


def contract(monkeypatch, fixture, tmp_path, definitions):
    add, candidates, _, run, root, evidence, policy = fixture
    for row in definitions:
        add(**row)
    v1 = run()
    legacy = json.loads(policy.read_bytes())
    monkeypatch.setattr(d7, 'CATALOG_PINS', legacy['catalog_sha256'])
    monkeypatch.setattr(d7, 'SCOPE', {
        'train': (sum(1 <= row.get('fold', 1) <= 4 for row in definitions),
                  len({row.get('group', f"source-{row['i']}") for row in definitions
                       if 1 <= row.get('fold', 1) <= 4})),
        'val': (sum(row.get('fold', 1) == 0 for row in definitions),
                sum(row.get('fold', 1) == 0 for row in definitions)),
        'holdout': (1, 1),
    })
    cfg = tmp_path/'inputs.json'
    cfg.write_bytes(canonical(dict(cache=str(root), catalog_sha256=d7.CATALOG_PINS,
                                   a1_reports=[], protected={'path': str(tmp_path/'protected.json')})))
    (tmp_path/'protected.json').write_bytes(b'{"sources":[]}')
    cfg_value = json.loads(cfg.read_bytes())
    cfg_value['protected']['sha256'] = qa.sha(tmp_path/'protected.json')
    cfg.write_bytes(canonical(cfg_value))
    monkeypatch.setattr(d7, 'previous_assets', lambda c, r: ([], {}, {}))
    _, _, rows, groups, _, _ = d7.paths_and_catalog(cfg_value)
    by_group = {oid: {'oam_id': oid, 'region': [0, 0], 'tiles': [], 'stac_sha256': None}
                for oid in groups}
    original = {c['image_id']: c for c in candidates}
    for i, row in rows.items():
        doc = by_group[row['oam_id']]
        doc['tiles'].append({'image_id': i})
        if i in original:
            doc['stac_sha256'] = original[i]['stac_sha256']
    ledger = tmp_path/'inventory.jsonl'
    ledger.write_bytes(b''.join(canonical(r) for r in by_group.values()))
    args = (d7.ref(cfg, qa.sha(cfg)), d7.ref(ledger, qa.sha(ledger)), evidence, 118, 1, 'test')
    return v1, args, policy


def test_v7_sibling_tiles_and_tile_local_hold(monkeypatch, fixture, tmp_path):
    v1, args, _ = contract(monkeypatch, fixture, tmp_path, [
        dict(i=1, group='same'),
        dict(i=2, group='same', rgb='blocked'),
        dict(i=3, group='same'),
        dict(i=40, fold=0),
    ])
    assert [r['final_decision']['status'] for r in v1['results'][:3]] == [qa.EXCLUDE]*3
    plan = d7.freeze(*args)
    assert [t['candidate']['image_id'] for t in plan['tiles']] == [1, 2, 3]
    results = [d7.inspect_batch(plan, n)[0] for n in (1, 2, 3)]
    assert [r['final_decision']['status'] for r in results] == [qa.ELIGIBLE, qa.HOLD, qa.ELIGIBLE]
    assert results[1]['decision_scope'] == 'tile'
    assert all(r['source_hash_verification'] == 'SOURCE_AUTHENTICITY_NOT_EXTERNALLY_VERIFIED'
               for r in results)
    assert results[0]['crop_xywh'] != results[2]['crop_xywh']
    with pytest.raises(ValueError, match='ACCOUNTING'):
        d7.partition_result(plan, 'pin', 2, [results[0]], {})


@pytest.mark.parametrize(('cross_role', 'reason'), [
    (False, 'AMBIGUOUS_SOURCE_ALIAS'), (True, 'CROSS_SPLIT_SOURCE_IDENTITY'),
])
def test_alias_is_catalog_wide_before_pixels(monkeypatch, fixture, tmp_path, cross_role, reason):
    _, args, _ = contract(monkeypatch, fixture, tmp_path, [
        dict(i=1), dict(i=2, fold=0 if cross_role else 1), dict(i=40, fold=0),
    ])
    config, _, evidence, *_ = args
    root, paths, rows, groups, objects, _ = d7.paths_and_catalog(d7.read_ref(config))
    # Freeze a second catalog with the same alias shared by different groups.
    train = qa.json_lines(paths['train'])
    train[1]['meta'] = train[0]['meta']
    paths['train'].write_bytes(b''.join(map(canonical, train)))
    rows, groups, objects = qa.load_catalog(paths)
    candidate = dict(image_id=1, oam_id=rows[1]['oam_id'], validation_fold=1,
                     stac_sha256=qa.sha(evidence/'source-1-stac.json'))
    with pytest.raises(qa.Decision) as caught:
        d7.documentary(rows[1], candidate, groups, objects, d7.alias_groups(groups), [], evidence)
    assert caught.value.result['reason'] == reason
    paths['train'].write_bytes(b''.join(map(canonical, train+[train[0]])))
    with pytest.raises(ValueError, match='Duplicate image_id'):
        qa.load_catalog(paths)


def test_history_and_protected_metadata_block_without_pixel_decode(monkeypatch, fixture, tmp_path):
    v1, args, _ = contract(monkeypatch, fixture, tmp_path, [dict(i=1), dict(i=40, fold=0)])
    old = dict(v1['results'][0], final_decision=d7.decision(qa.HOLD, 'NO_CLEAN_224_WINDOW'))
    monkeypatch.setattr(d7, 'histories', lambda *a: {1: [('old-pin', old)]})
    monkeypatch.setattr(qa, 'decode', lambda *a: pytest.fail('blocked tile was opened'))
    plan = d7.freeze(*args)
    result, = d7.inspect_batch(plan, 1)
    assert result['final_decision'] == old['final_decision']
    assert result['decision_scope'] == 'historical'
    row = {'split': 'val', 'validation_fold': 0}
    with pytest.raises(qa.Decision, match='D7_TRAIN_FOLDS_ONLY'):
        d7.documentary(row, None, None, None, None, None, None)


def test_resume_receipts_and_final_accounting(monkeypatch, fixture, tmp_path):
    _, args, _ = contract(monkeypatch, fixture, tmp_path, [dict(i=1), dict(i=2), dict(i=40, fold=0)])
    plan = d7.freeze(*args)
    plan_path = tmp_path/'plan.json'
    plan_path.write_bytes(canonical(plan))
    pin = qa.sha(plan_path)
    dst = tmp_path/'run'
    calls = []
    monkeypatch.setattr(d7, 'offline_worker', lambda: None)
    monkeypatch.setattr(d7.WindowsJob, 'require_current', lambda *_: None)
    monkeypatch.setattr(d7, 'require_local_fixed', lambda *_: None)
    runtime = qa.environment()

    def guard(action, request, output, publish, *, limit):
        number = request['batch']
        calls.append(number)
        stage = tmp_path/f'stage-{number}'
        stage.mkdir()
        payload, output_file = stage/'request.json', stage/'worker.json'
        payload.write_bytes(canonical(request))
        d7.worker(action, payload, output_file)
        publish(stage, output_file, json.loads(output_file.read_bytes()),
                dict(elapsed_seconds=1, peak_rss_bytes=2, peak_commit_bytes=3))

    monkeypatch.setattr(d7, 'guarded', guard)
    first = d7.run_batches(plan_path, plan, pin, dst, 1)
    assert first['state'] == 'INCOMPLETE' and first['counts']['NOT_PROCESSED'] == 1
    batch1 = dst/'batch-001.json'
    original = batch1.read_bytes()
    environment = json.loads(original)['report']['environment']
    assert all(environment[name] == runtime[name] for name in
               ('python', 'os', 'dependencies', 'gdal', 'script_sha256_raw'))
    assert environment['plan_git_commit'] == plan['commit']
    assert environment['worker_script_sha256_raw'] == qa.sha(d7.Path(d7.__file__))
    last = d7.run_batches(plan_path, plan, pin, dst, None)
    assert calls == [1, 2] and batch1.read_bytes() == original
    assert last['state'] == 'COMPLETE' and last['counts'] == {qa.ELIGIBLE: 2}
    assert last['eligible_groups'] == 2 and last['elapsed_seconds'] == 2
    broken = json.loads(original)
    broken['report']['environment']['python'] = 'changed'
    batch1.write_bytes(canonical(broken))
    with pytest.raises(ValueError, match='RECEIPT_MISMATCH'):
        d7.run_batches(plan_path, plan, pin, dst, None)


def test_reuse_rechecks_bytes_and_keeps_frozen_crop(monkeypatch, fixture, tmp_path):
    old, args, _ = contract(monkeypatch, fixture, tmp_path, [dict(i=1), dict(i=2), dict(i=40, fold=0)])
    approved = {r['image_id']: r for r in old['results'][:2]}
    monkeypatch.setattr(d7, 'previous_assets', lambda *a: ([], approved, {}))
    monkeypatch.setattr(d7, 'histories', lambda *a: {i: [('old-pin', r)] for i, r in approved.items()})
    monkeypatch.setattr(qa, 'decode', lambda *a: pytest.fail('frozen tile was decoded again'))
    plan = d7.freeze(*args)
    plan['batch_size'] = 2
    result, sibling = d7.inspect_batch(plan, 1)
    assert result['disposition'] == 'REUSED_A5'
    assert result['crop_xywh'] == approved[1]['crop_xywh']
    assert result['source_hash_verification'] == 'MATCHED_EXTERNAL_EXPECTED_SHA256'
    candidate = plan['tiles'][0]['candidate']
    expected = candidate.pop('source_hashes')
    observed, _ = d7.inspect_batch(plan, 1)
    assert observed['source_hash_verification'] == 'SOURCE_AUTHENTICITY_NOT_EXTERNALLY_VERIFIED'
    assert 'expected_source_hashes' not in observed
    candidate['source_hashes'] = dict(expected, rgb='a'*64)
    mismatch, other = d7.inspect_batch(plan, 1)
    assert other == sibling and mismatch['final_decision']['status'] == qa.FAIL
    assert mismatch['final_decision']['reason'] == 'A5_REUSE_EXTERNAL_EXPECTED_SHA256_MISMATCH'
    assert mismatch['source_hashes'] == expected
    assert mismatch['expected_source_hashes'] == candidate['source_hashes']
    assert 'crop_xywh' not in mismatch
    candidate['source_hashes'] = expected

    root = d7.Path(d7.read_ref(args[0])['cache'])
    rgb = d7.source_files(root, candidate)['rgb']
    real_sha = qa.sha
    read_errno = errno.EIO

    def fail_hash(path):
        if path == rgb:
            raise OSError(read_errno, 'injected read error')
        return real_sha(path)

    with monkeypatch.context() as patch:
        patch.setattr(qa, 'sha', fail_hash)
        unreadable, other = d7.inspect_batch(plan, 1)
        assert other == sibling and unreadable['final_decision']['status'] == qa.FAIL
        assert unreadable['final_decision']['reason'] == 'A5_REUSE_SOURCE_READ_ERROR'
        assert unreadable['source_hash_verification'] == 'NOT_CHECKED'
        assert 'source_hashes' not in unreadable
        read_errno = errno.ENOMEM
        with pytest.raises(OSError) as exhausted:
            d7.inspect_batch(plan, 1)
        assert exhausted.value.errno == errno.ENOMEM

    rgb.write_bytes(b'changed')
    result, _ = d7.inspect_batch(plan, 1)
    assert result['final_decision']['reason'] == 'A5_REUSE_SOURCE_BYTES_MISMATCH'
    assert 'crop_xywh' not in result
