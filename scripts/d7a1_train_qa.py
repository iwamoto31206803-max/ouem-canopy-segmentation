"""D7-A1 offline, tile-level research QA over the fixed Zenodo Train catalog."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import d6a_research_qa as qa
from d6a3_guard import require_local_fixed, watch
from d6a3_produce import canonical, identifier, need, offline_worker, output_scope, plain, write_new
from d6a32_gate import SUBINDEX_SHA, protected_lineage
from d6a4 import QA_LIMITS
from d6a5_inventory import read_ref
from r1d_bounded_prepare import WindowsJob

POLICY = 'd7a1-train-tile-qa-v1'
MAX_BATCH = 300
MIB = 1024**2
PLAN_LIMIT = 16 * MIB
REPORT_LIMIT = 8 * MIB
FREE_FLOOR = 256 * MIB
RUN_LIMIT = 128 * MIB
SCOPE = {'train': (3341, 384), 'val': (828, 102), 'holdout': (439, 55)}
CATALOG_PINS = {
    'train': '589ede089a85f8cdd126a0cc6c1c97fa788abf5d8957ba4b59d570375e6dbf24',
    'test': 'c03eabff7f105944f1e4a412a351790384fb52821f5407ef88b5a08d8b780ec9',
    'coco': '32469e72763033b3c4e3507a475967fb344a068472877fb55bb201c8ecc2ffb0',
}
A5_MANIFEST = '66b2ab066eb362c583456bc270609dca533da2bafbf8f9645c07529409e4cff5'
A5_ROSTER = '6989821353b5028ae51663ffb5be813c531cf39655de9dcca0164fab367193a9'
G0 = qa.REPO / 'docs/implementation/M1_7_G0_MANIFEST.json'
G0_PIN = 'c2f4ccd56da8770cd73ef1db299d67d5528dcab8ea0051da1c2d5f8174a850ca'
VALID_STATUS = {qa.ELIGIBLE, qa.HOLD, qa.EXCLUDE, qa.FAIL}


def ref(path, pin):
    return {'path': str(plain(Path(path))), 'sha256': pin}


def decision(status, reason):
    return dict(status=status, reason=reason, observed=None)


def reason_scope(reason):
    if reason.startswith('HOLD_') or reason in {
        'CROSS_SPLIT_SOURCE_IDENTITY', 'ORIGINAL_OBJECT_UNRESOLVED', 'AMBIGUOUS_SOURCE_ALIAS',
        'OPPOSITE_GEOGRAPHY_UNRESOLVED', 'CATALOG_SPATIAL_CONFLICT', 'REAL_PROTECTED_IDENTITY',
        'STAC_PIN_MISSING', 'STAC_EVIDENCE_MISSING', 'STAC_HASH_MISMATCH', 'STAC_DECLARATION_CONFLICT',
    }:
        return 'group'
    return 'tile'


def catalog_scope(rows):
    roles = {role: [row for row in rows.values() if row['split'] == role] for role in SCOPE}
    need({role: (len(rs), len({r['oam_id'] for r in rs})) for role, rs in roles.items()} == SCOPE,
         'D7_CATALOG_SCOPE')
    return sorted(r['image_id'] for r in roles['train'])


def alias_groups(groups):
    aliases = defaultdict(set)
    for oid, group in groups.items():
        for alias in group['source_objects'] - {None}:
            aliases[alias].add(oid)
    return aliases


def documentary(row, candidate, groups, objects, aliases, protected, evidence):
    qa.check(row['split'] == 'train' and row['validation_fold'] in range(1, 5),
             qa.EXCLUDE, 'D7_TRAIN_FOLDS_ONLY')
    alias = qa.identity(row)
    if len(aliases.get(alias, ())) > 1:
        reason = ('CROSS_SPLIT_SOURCE_IDENTITY' if len(objects[alias]) > 1
                  else 'AMBIGUOUS_SOURCE_ALIAS')
        raise qa.Decision(qa.HOLD, reason)
    result = qa.source_preflight(row, candidate, groups, objects, set(), evidence)
    try:
        protected_lineage(row, groups[row['oam_id']], protected)
    except ValueError as exc:
        raise qa.Decision(qa.HOLD, str(exc)) from None
    return result


def source_files(root, row):
    stem = f"{row['oam_id']}_{row['image_id']}"
    base = root / 'extracted/dataset/holdout'
    return {key: plain(base / folder / (stem + ext))
            for key, folder, ext in [('rgb', 'images', '.tif'), ('annotation', 'masks', '.png')]}


def histories(references, rows):
    records = defaultdict(list)
    for reference in references:
        report = read_ref(reference)
        need(report['policy'] == qa.POLICY and report['catalog_sha256'] == CATALOG_PINS,
             'D7_HISTORICAL_POLICY_OR_CATALOG')
        seen = set()
        for record in report['results']:
            rid = record['image_id']
            need(type(rid) is int and rid not in seen and rid in rows and all(
                record[k] == rows[rid][k] for k in ('oam_id', 'validation_fold', 'split')),
                 'D7_HISTORICAL_TILE_IDENTITY')
            seen.add(rid)
            need(record['final_decision']['status'] in VALID_STATUS, 'D7_HISTORICAL_STATUS')
            records[rid].append((reference['sha256'], record))
    return records


def external_pins(records):
    pins = [r['expected_source_hashes'] for _, r in records
            if 'expected_source_hashes' in r]
    need(all(p == pins[0] and set(p) == {'rgb', 'annotation'} and all(qa.digest(h) for h in p.values())
             for p in pins), 'D7_CONFLICTING_EXTERNAL_EXPECTATION')
    return pins[0] if pins else None


def reuse_evidence(source, records):
    fields = ('crop_xywh', 'crop_transform', 'output_shape', 'source_hashes',
              'source_hash_verification', 'stac_sha256', 'source_object_sha256')
    matching = [(h, r) for h, r in records if r['final_decision']['status'] == qa.ELIGIBLE
                and all(r.get(k) == source[k] for k in fields)]
    need(matching, 'D7_A5_ROSTER_QA_MISMATCH')
    return matching[0]


def paths_and_catalog(config):
    need(config['catalog_sha256'] == CATALOG_PINS, 'D7_PINNED_ZENODO_V1_ONLY')
    root = plain(Path(config['cache']))
    paths = {k: plain(root / name) for k, name in qa.FILES.items()}
    for k, path in paths.items():
        qa.require_hash(path, CATALOG_PINS[k])
    rows, groups, objects = qa.load_catalog(paths)
    return root, paths, rows, groups, objects, catalog_scope(rows)


def previous_assets(config, rows):
    for key, pin in [('protected', SUBINDEX_SHA), ('parent_manifest', A5_MANIFEST),
                     ('parent_roster', A5_ROSTER)]:
        need(config[key]['sha256'] == pin, 'D7_A5_OR_V5_ANCHOR')
    protected = read_ref(config['protected'])['sources']
    manifest = read_ref(config['parent_manifest'])
    roster = read_ref(config['parent_roster'])['sources']
    a5 = {r['image_id']: r for r in roster}
    need(manifest['complete'] and manifest['roster']['sha256'] == A5_ROSTER
         and len(a5) == len(roster) == 200 and
         manifest['eligible_ids'] == {role: [r['image_id'] for r in roster if r['split'] == role]
                                     for role in ('train', 'val')}, 'D7_A5_SCOPE')
    need(Counter(r['split'] for r in roster) == {'train': 175, 'val': 25}, 'D7_A5_SPLITS')
    g2 = read_ref(ref(G0, G0_PIN))['samples']
    for sample in [*g2, *protected, *roster]:
        row = rows[sample['image_id']]
        need(row['split'] == sample['split'] and row['oam_id'] == sample['oam_id'],
             'D7_HISTORICAL_LINEAGE')
    return protected, a5, {'g2': g2, 'v5': protected, 'a5': roster}


def tile_plan(row, ledger, history, materialized, lineages, root, preflight):
    rid, oid = row['image_id'], row['oam_id']
    candidate = {k: row[k] for k in ('image_id', 'oam_id', 'validation_fold')}
    candidate['stac_sha256'] = ledger['stac_sha256']
    external = external_pins(history)
    if external:
        candidate['source_hashes'] = external
    prior = [dict(report_sha256=h, decision=r['final_decision']) for h, r in history]
    adverse = [p for p in prior if p['decision']['status'] != qa.ELIGIBLE]
    blocking = [p for p in adverse if p['decision']['reason'] != 'DUPLICATE_POOL_SOURCE_GROUP']
    pairs = {k: p.is_file() and p.stat().st_size > 0 for k, p in source_files(root, row).items()}
    tile = dict(candidate=candidate, alias=qa.identity(row), bbox=row['wgs84_bounds'],
                region=ledger['region'], local_pair=pairs, history=prior,
                usage={name: dict(tile=rid in tiles, group=oid in groups)
                       for name, (tiles, groups) in lineages.items()},
                materialized_a5=materialized is not None)
    if adverse and not blocking:
        tile['reconsideration'] = 'D7_DISTINCT_TILE_RULE_REPLACES_V1_GROUP_DUPLICATE_ONLY'
    try:
        tile['documentary'] = preflight(row, candidate)
    except qa.Decision as exc:
        tile['blocked'] = exc.result
        tile['blocked_origin'] = reason_scope(exc.result['reason'])
    if blocking and 'blocked' not in tile:
        tile['blocked'] = blocking[0]['decision']
        tile['blocked_origin'] = 'historical'
    if not all(pairs.values()) and 'blocked' not in tile:
        tile['blocked'] = decision(qa.HOLD, 'LOCAL_SOURCE_FILE_MISSING')
        tile['blocked_origin'] = 'tile'
    if materialized is not None:
        evidence_pin, record = reuse_evidence(materialized, history)
        tile['reuse'] = dict(report_sha256=evidence_pin, result=record)
    return tile


def freeze(config_ref, inventory_ref, evidence, seed, batch_size, commit):
    need(type(seed) is int and 0 <= seed < 2**32 and 1 <= batch_size <= MAX_BATCH, 'D7_PLAN_LIMITS')
    config = read_ref(config_ref)
    root, paths, rows, groups, objects, ids = paths_and_catalog(config)
    protected, materialized, assets = previous_assets(config, rows)
    records = histories(config['a1_reports'], rows)
    ledger_path = plain(Path(inventory_ref['path']))
    qa.require_hash(ledger_path, inventory_ref['sha256'])
    with ledger_path.open(encoding='utf-8-sig') as stream:
        lines = [qa.strict_json(line) for line in stream if line.strip()]
    ledger = {r['oam_id']: r for r in lines}
    membership = defaultdict(list)
    for row in rows.values():
        membership[row['oam_id']].append(row['image_id'])
    need(len(lines) == len(ledger) and set(ledger) == set(groups)
         and {o: sorted(t['image_id'] for t in r['tiles']) for o, r in ledger.items()} ==
         {o: sorted(members) for o, members in membership.items()},
         'D7_INVENTORY_SCOPE')
    aliases = alias_groups(groups)
    lineage = {k: ({r['image_id'] for r in rs}, {r['oam_id'] for r in rs}) for k, rs in assets.items()}

    def check(row, candidate):
        return documentary(row, candidate, groups, objects, aliases, protected, evidence)

    tiles = [tile_plan(rows[i], ledger[rows[i]['oam_id']], records[i], materialized.get(i),
                       lineage, root, check) for i in ids]
    active = [t['candidate']['image_id'] for t in tiles if 'blocked' not in t and 'reuse' not in t]
    annotations = qa.coco_annotation_summary(paths['coco'], active) if active else {}
    for tile in tiles:
        rid = tile['candidate']['image_id']
        if rid in annotations:
            tile['categories'] = annotations[rid]['categories']
    qa.require_hash(paths['coco'], CATALOG_PINS['coco'])
    qa.require_hash(ledger_path, inventory_ref['sha256'])
    return dict(policy=POLICY, source_generation=qa.GENERATION, purpose='EXPLORATORY_RESEARCH_ONLY',
                formal_r1='UNCHANGED', excluded_roles=['val', 'holdout'], commit=commit, seed=seed,
                batch_size=batch_size, config=config_ref, inventory=inventory_ref,
                evidence=str(evidence), catalog_sha256=CATALOG_PINS,
                crop_policy=qa.CROP_POLICY, labels=qa.LABEL_POLICY,
                external_independence='UNLISTED_SOURCES_NOT_VERIFIED', tiles=tiles)


def inspect_batch(plan, number):
    need(plan['policy'] == POLICY and plan['source_generation'] == qa.GENERATION
         and type(plan['seed']) is int and 0 <= plan['seed'] < 2**32
         and plan['catalog_sha256'] == CATALOG_PINS, 'D7_PLAN_IDENTITY')
    config = read_ref(plan['config'])
    root, _, rows, groups, objects, ids = paths_and_catalog(config)
    need(ids == [t['candidate']['image_id'] for t in plan['tiles']], 'D7_PLAN_SCOPE_OR_ORDER')
    protected = read_ref(config['protected'])['sources']
    aliases = alias_groups(groups)
    evidence = plain(Path(plan['evidence']))

    def check(row, candidate, g, o, _duplicates, snapshots):
        return documentary(row, candidate, g, o, aliases, protected, snapshots)

    result = []
    for tile in batch_tiles(plan, number):
        c = tile['candidate']
        row = rows[c['image_id']]
        need(all(c[k] == row[k] for k in ('image_id', 'oam_id', 'validation_fold'))
             and tile['alias'] == qa.identity(row), 'D7_TILE_BINDING')
        if 'blocked' in tile:
            item = dict(c, final_decision=tile['blocked'], disposition='METADATA_OR_HISTORY_BLOCKED',
                        decision_scope=tile['blocked_origin'])
        else:
            if 'reuse' in tile:
                item = reuse_tile(root, tile, row, check, groups, objects, evidence)
            else:
                item = qa.inspect(c, row, groups, objects, set(), tile['categories'], root,
                                  evidence, plan['seed'], preflight=check)
                item['final_decision'] = qa.final_decision(item['source_decision'], item['window_decision'])
                item['disposition'] = 'REASSESSED' if tile['history'] else 'NEW_ASSESSMENT'
            item['decision_scope'] = reason_scope(item['final_decision']['reason'])
        result.append(item)
    return result


def reuse_tile(root, tile, row, check, groups, objects, evidence):
    old = tile['reuse']['result']
    candidate = tile['candidate']
    expected = candidate.get('source_hashes')
    evidence_fields = {k: v for k, v in candidate.items() if k != 'source_hashes'}
    evidence_fields['source_hash_verification'] = 'NOT_CHECKED'
    if expected is not None:
        evidence_fields['expected_source_hashes'] = expected
    try:
        check(row, candidate, groups, objects, set(), evidence)
        try:
            paths = source_files(root, row)
            qa.check(all(p.is_file() for p in paths.values()), qa.HOLD, 'LOCAL_SOURCE_FILE_MISSING')
            actual = {k: qa.sha(p) for k, p in paths.items()}
        except OSError as exc:
            if (exc.errno in {errno.ENOMEM, errno.ENOSPC, errno.EMFILE, errno.ENFILE,
                              getattr(errno, 'EDQUOT', -1)}
                    or getattr(exc, 'winerror', None) in {8, 14, 39, 112, 1450, 1453, 1454, 1455, 1816}):
                raise
            raise qa.Decision(qa.FAIL, 'A5_REUSE_SOURCE_READ_ERROR',
                              {'errno': exc.errno, 'winerror': getattr(exc, 'winerror', None)}) from None
        evidence_fields['source_hashes'] = actual
        evidence_fields['source_hash_verification'] = (
            'SOURCE_AUTHENTICITY_NOT_EXTERNALLY_VERIFIED' if expected is None else
            'MATCHED_EXTERNAL_EXPECTED_SHA256' if actual == expected else
            'EXTERNAL_EXPECTED_SHA256_MISMATCH')
        qa.check(actual == old['source_hashes'], qa.FAIL, 'A5_REUSE_SOURCE_BYTES_MISMATCH')
        qa.check(expected is None or actual == expected, qa.FAIL,
                 'A5_REUSE_EXTERNAL_EXPECTED_SHA256_MISMATCH')
    except qa.Decision as exc:
        # Keep the prior crop only in the frozen plan, never emit it as an eligible new result.
        return dict(evidence_fields, final_decision=exc.result, disposition='A5_REUSE_BLOCKED')
    result = dict(old, **evidence_fields, disposition='REUSED_A5',
                  a5_report_sha256=tile['reuse']['report_sha256'])
    if expected is None:
        result.pop('expected_source_hashes', None)
    return result


def batch_tiles(plan, number):
    size = plan['batch_size']
    need(type(size) is int and 1 <= size <= MAX_BATCH and type(number) is int and number >= 1,
         'D7_BATCH_SCOPE')
    batch = plan['tiles'][(number - 1)*size:number*size]
    need(batch, 'D7_EMPTY_BATCH')
    return batch


def partition_result(plan, pin, number, results, environment):
    tiles = batch_tiles(plan, number)
    expected = [t['candidate']['image_id'] for t in tiles]
    actual = [r['image_id'] for r in results]
    need(all(type(i) is int for i in actual) and actual == expected
         and all(r['final_decision']['status'] in VALID_STATUS
                 and all(r[k] == t['candidate'][k] for k in ('oam_id', 'validation_fold'))
                 for r, t in zip(results, tiles)), 'D7_BATCH_ACCOUNTING')
    return dict(policy=POLICY, plan_sha256=pin, batch=number, results=results,
                environment=environment)


def verified_batches(plan, pin, output):
    receipts = {}
    n = (len(plan['tiles']) + plan['batch_size'] - 1) // plan['batch_size']
    for number in range(1, n+1):
        path = plain(output / f'batch-{number:03d}.json')
        if not path.exists():
            continue
        need(path.stat().st_size <= REPORT_LIMIT, 'D7_REPORT_CAP')
        record = qa.strict_json(path.read_bytes())
        report = partition_result(plan, pin, number, record['report']['results'],
                                  record['report']['environment'])
        need(record['receipt_sha256'] == identifier({k: v for k, v in record.items() if k != 'receipt_sha256'})
             and report == record['report'] and identifier(report) == record['report_sha256'],
             'D7_BATCH_RECEIPT_MISMATCH')
        receipts[number] = record
    need(list(receipts) == list(range(1, len(receipts)+1)), 'D7_NONCONTIGUOUS_RECEIPTS')
    return receipts


def histogram(values):
    return dict(Counter('unknown' if v is None else min(9, int(v * 10)) for v in values))


def summarize(plan, receipts):
    result = {r['image_id']: r for receipt in receipts.values() for r in receipt['report']['results']}
    counts, reasons, lineage, regions = Counter(), Counter(), Counter(), Counter()
    by_group = Counter()
    groups_by_status = defaultdict(set)
    eligible = []
    for tile in plan['tiles']:
        c = tile['candidate']
        item = result.get(c['image_id'])
        if item is None:
            counts['NOT_PROCESSED'] += 1
            groups_by_status['NOT_PROCESSED'].add(c['oam_id'])
            continue
        state = item['final_decision']['status']
        counts[state] += 1
        groups_by_status[state].add(c['oam_id'])
        lineage[item['disposition']] += 1
        if state == qa.ELIGIBLE:
            eligible.append(item)
            by_group[c['oam_id']] += 1
            regions[str(tile['region'])] += 1
            for name, lineage_usage in tile['usage'].items():
                for scope, used in lineage_usage.items():
                    if used:
                        lineage[f'ELIGIBLE_USED_{name.upper()}_{scope.upper()}'] += 1
            if not any(v['tile'] for v in tile['usage'].values()):
                lineage['ELIGIBLE_NEW_TILE_TO_G2_V5_A5'] += 1
            if not any(v['group'] for v in tile['usage'].values()):
                lineage['ELIGIBLE_NEW_GROUP_TILE_TO_G2_V5_A5'] += 1
        else:
            reasons[f"{item['decision_scope']}:{item['final_decision']['reason']}"] += 1
    stats = [r['measurements'] for r in receipts.values()]
    planned_blockers = Counter(t['blocked']['reason'] for t in plan['tiles'] if 'blocked' in t)
    return dict(policy=POLICY, formal_r1='UNCHANGED', state='INCOMPLETE' if counts['NOT_PROCESSED'] else 'COMPLETE',
                total_tiles=len(plan['tiles']), counts=dict(counts), reasons=dict(reasons), lineage=dict(lineage),
                planned_blockers=dict(planned_blockers),
                planned_a5_materialized=sum(t['materialized_a5'] for t in plan['tiles']),
                group_counts_by_tile_status={k: len(v) for k, v in groups_by_status.items()},
                eligible_groups=len(by_group), eligible_tiles_per_group=dict(Counter(by_group.values())),
                eligible_region_tiles=dict(regions),
                crop_binary_fraction_deciles=histogram(r.get('crop_binary_fraction') for r in eligible),
                crop_fraction_deciles=histogram(r.get('crop_canopy_fraction') for r in eligible),
                source_fraction_deciles=histogram(r.get('source_canopy_fraction') for r in eligible),
                batches=[dict(batch=n, report_sha256=r['report_sha256'], measurements=r['measurements'])
                         for n, r in receipts.items()],
                elapsed_seconds=sum(m['elapsed_seconds'] for m in stats),
                peak_rss_bytes=max((m['peak_rss_bytes'] for m in stats), default=None),
                peak_commit_bytes=max((m['peak_commit_bytes'] for m in stats), default=None))


def worker(action, request_path, destination):
    offline_worker()
    WindowsJob.require_current(QA_LIMITS['commit_bytes'])
    request_path, destination = map(lambda p: plain(Path(p)), (request_path, destination))
    require_local_fixed(request_path, destination)
    request = qa.strict_json(request_path.read_bytes())
    if action == 'plan':
        value = freeze(request['config'], request['inventory'], Path(request['evidence']),
                       request['seed'], request['batch_size'], request['commit'])
        limit = PLAN_LIMIT
    else:
        need(action == 'batch', 'D7_WORKER_ACTION')
        plan = load_plan(Path(request['plan']), request['pin'])
        number = request['batch']
        # The offline worker cannot probe Git. The launcher binds the plan's commit,
        # and the running worker records its script bytes and installed environment.
        environment = dict(qa.environment(), plan_git_commit=plan['commit'],
                           worker_script_sha256_raw=qa.sha(Path(__file__)))
        value = partition_result(plan, request['pin'], number, inspect_batch(plan, number),
                                 environment)
        limit = REPORT_LIMIT
    write_new(destination, canonical(value), limit)
    print(json.dumps(dict(sha256=qa.sha(destination))))


def guarded(action, request, directory, publish, *, limit):
    need(shutil.disk_usage(directory).free >= FREE_FLOOR + 2*limit, 'RESOURCE_STOP: free space')
    with tempfile.TemporaryDirectory(prefix='.d7-attempt-', dir=directory) as stage:
        stage = Path(stage)
        payload, result = stage/'request.json', stage/'worker.json'
        write_new(payload, canonical(request), MIB)
        stats = watch((action, payload, result), QA_LIMITS, attempt=True, train_tiles=True)
        need(result.stat().st_size <= limit, 'D7_REPORT_CAP')
        value = read_ref(ref(result, stats['sha256']))
        publish(stage, result, value, stats['attempt_measurements'])


def load_plan(path, pin):
    path = plain(path)
    need(path.stat().st_size <= PLAN_LIMIT, 'D7_PLAN_CAP')
    plan = read_ref(ref(path, pin))
    ids = [t['candidate']['image_id'] for t in plan['tiles']]
    need(plan['policy'] == POLICY and len(ids) == SCOPE['train'][0]
         and all(type(i) is int for i in ids)
         and ids == sorted(set(ids)) and type(plan['batch_size']) is int
         and 1 <= plan['batch_size'] <= MAX_BATCH, 'D7_PLAN_SCOPE_OR_ORDER')
    return plan


def check_output(reference, destination, config, evidence, inventory):
    root = plain(Path(config['cache']))
    inputs = [plain(Path(r['path'])) for r in
             [config['protected'], config['parent_roster'], config['parent_manifest'], *config['a1_reports']]]
    require_local_fixed(root, evidence, reference, inventory, destination, *inputs)
    # The plan and run may be siblings, but an output may never replace an input.
    output_scope(reference, root, evidence, destination, (*(p.parent for p in inputs), inventory))


@contextmanager
def run_directory(output, pin):
    """One local writer. Windows releases the byte-range lock with the process."""
    import msvcrt

    anchor = plain(output/'run.json')
    marker = dict(policy=POLICY, plan_sha256=pin)
    if not output.exists():
        output.mkdir()
        write_new(anchor, canonical(marker), MIB)
    need(anchor.is_file(), 'D7_RUN_MARKER_MISSING')
    with anchor.open('r+b') as stream:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        need(qa.strict_json(stream.read()) == marker, 'D7_RUN_MARKER_MISMATCH')
        yield


def run_batches(plan_path, plan, pin, output, batch_limit):
    with run_directory(output, pin):
        receipts = verified_batches(plan, pin, output)
        last = (len(plan['tiles']) + plan['batch_size'] - 1) // plan['batch_size']
        if batch_limit is not None:
            need(batch_limit > 0, 'D7_BATCH_LIMIT')
            last = min(last, len(receipts)+batch_limit)
        for n in range(len(receipts)+1, last+1):
            # A stale attempt never becomes a receipt. Count its storage before starting another.
            used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
            need(used + 2*REPORT_LIMIT <= RUN_LIMIT, 'RESOURCE_STOP: campaign report cap')

            def publish(stage, _file, report, measurements):
                expected = partition_result(plan, pin, n, report['results'], report['environment'])
                need(report == expected, 'D7_WORKER_REPORT_MISMATCH')
                sealed = dict(report=report, report_sha256=identifier(report), measurements=measurements)
                sealed['receipt_sha256'] = identifier(sealed)
                staged = stage/'sealed.json'
                write_new(staged, canonical(sealed), REPORT_LIMIT)
                os.link(staged, output/f'batch-{n:03d}.json')
                receipts[n] = sealed

            guarded('batch', dict(plan=str(plan_path), pin=pin, batch=n), output, publish,
                    limit=REPORT_LIMIT)
        return summarize(plan, receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('plan')
    for name in ('config', 'inventory', 'evidence', 'output'):
        prepare.add_argument('--'+name, type=Path, required=True)
    for name in ('config', 'inventory'):
        prepare.add_argument(f'--{name}-sha256', required=True)
    prepare.add_argument('--seed', type=int, default=118)
    prepare.add_argument('--batch-size', type=int, default=MAX_BATCH)
    for action in ('run', 'status'):
        command = sub.add_parser(action)
        command.add_argument('--plan', type=Path, required=True)
        command.add_argument('--plan-sha256', required=True)
        command.add_argument('--output', type=Path, required=True)
        if action == 'run':
            command.add_argument('--execute', action='store_true', required=True)
            command.add_argument('--batches', type=int)
    args = parser.parse_args(argv)
    try:
        output = plain(args.output)
        if args.action == 'status':
            plan = load_plan(args.plan, args.plan_sha256)
            print(canonical(summarize(plan, verified_batches(plan, args.plan_sha256, output))).decode())
            return 0
        need(not subprocess.check_output(['git', '--no-optional-locks', 'status', '--porcelain'],
                                         cwd=qa.REPO), 'D7_CLEAN_CHECKOUT_REQUIRED')
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=qa.REPO, text=True).strip()
        if args.action == 'plan':
            cfg = ref(args.config, args.config_sha256)
            inv = ref(args.inventory, args.inventory_sha256)
            evidence = plain(args.evidence)
            check_output(args.config, output, read_ref(cfg), evidence, plain(args.inventory))
            need(not output.exists(), 'D7_PLAN_ALREADY_EXISTS')
            request = dict(config=cfg, inventory=inv, evidence=str(evidence), seed=args.seed,
                           batch_size=args.batch_size, commit=commit)
            guarded('plan', request, output.parent, lambda _s, file, _v, _m: os.link(file, output),
                    limit=PLAN_LIMIT)
            print(json.dumps(dict(plan_sha256=qa.sha(output))))
            return 0
        pin = args.plan_sha256
        plan_path = plain(args.plan)
        plan = load_plan(plan_path, pin)
        need(plan['commit'] == commit, 'D7_CHECKOUT_CHANGED')
        cfg = plan['config']
        config = read_ref(cfg)
        check_output(Path(cfg['path']), output, config,
                     plain(Path(plan['evidence'])), plain(Path(plan['inventory']['path'])))
        need(not plan_path.is_relative_to(output), 'D7_OUTPUT_CONTAINS_PLAN')
        qa.require_hash(Path(plan['inventory']['path']), plan['inventory']['sha256'])
        for reference in [config['protected'], config['parent_manifest'], config['parent_roster'],
                          *config['a1_reports']]:
            qa.require_hash(plain(Path(reference['path'])), reference['sha256'])
        print(canonical(run_batches(plan_path, plan, pin, output, args.batches)).decode())
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, qa.Decision) as exc:
        parser.exit(1, f'D7 STOP: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
