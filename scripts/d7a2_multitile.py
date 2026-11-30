"""D7-A2 report-bound multi-tile producer and composed research Reader."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import d6a_research_qa as qa
import d7a1_train_qa as a1
from d6a3_guard import require_local_fixed, watch
from d6a3_produce import (D7_SHARD, D7_SHARD_PLAN, RECEIPT, canonical,
                          identifier, inventory, need, offline_worker, output_scope,
                          pinned, plain, publish, validate_source, write_new)
from d6a32_gate import MINIMUMS, SHARD_MAXIMUMS
from d6a4 import D6Shards, SOURCE_FIELDS
from r1_dataset import safe_path
from r1d_bounded_prepare import WindowsJob

ROSTER = 'd7-multitile-roster-v1'
DATASET = 'd7-multitile-dataset-v1'
A5_GENERATION = '9571151c0037d2ba7b05c9ad46a860579efa547d62a7248eccac7c96b47faf60'
A1_PINS = {
    'train-tile-plan.json': '5a09f800473eb364029050df0f8621009b94a613ac8d86f7aaf9ee61e9c0dd8a',
    'campaign-status.json': '27fbb8a0880ee5b1cea1d9dca154da7d3b86313f83099db069b6eb4c6a8b02d9',
    'campaign-accounting.json': '1e7ae2eea1468a2dcbc79d5081dddc5e3ea4d74eb37deaf561dd5066c4067353',
    'SHA256SUMS.txt': '88607d09867adee2100734b61264b4ff88b6d3d517672f067d5044dbe03dce25',
}
A1_COMMIT = '25b9f95d6e990b556c712c121489575bb89d8b4c'
LIMITS = dict(SHARD_MAXIMUMS, **MINIMUMS)
CONTROL_LIMIT = 8 * 1024**2
SHARD_SIZE = 50
PARENT_COUNTS = {'train': 175, 'val': 25}
NEW_COUNT = 1473
BATCH_COUNT = 12


def control(path, pin):
    path = plain(Path(path))
    need(path.stat().st_size <= CONTROL_LIMIT, 'D7_CONTROL_SIZE')
    return pinned(path, pin)


def membership(rows):
    """Unique tile IDs. A group/alias can recur only with identical identity."""
    ids, groups, aliases = set(), {}, {}
    for row in rows:
        rid, oid, role, fold, alias = (row[k] for k in
            ('image_id', 'oam_id', 'split', 'validation_fold', 'source_object_sha256'))
        need(type(rid) is int and rid >= 0 and rid not in ids
             and isinstance(oid, str) and oid and qa.digest(alias)
             and type(fold) is int and 0 <= fold <= 4
             and role == ('val' if fold == 0 else 'train'), 'D7_TILE_IDENTITY')
        ids.add(rid)
        group = (oid, alias, role, fold)
        need(groups.setdefault(oid.casefold(), group) == group
             and aliases.setdefault(alias, group) == group, 'D7_GROUP_OR_ALIAS_CONFLICT')


def a1_results(campaign):
    plan = a1.load_plan(campaign/'train-tile-plan.json', A1_PINS['train-tile-plan.json'])
    index = safe_path(campaign, 'SHA256SUMS.txt')
    qa.require_hash(index, A1_PINS[index.name])
    expected = (set(A1_PINS) - {index.name}
                | {f'train-tile-qa/batch-{n:03d}.json' for n in range(1, BATCH_COUNT+1)})
    seen = set()
    for line in index.read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        need(name in expected and name not in seen and qa.digest(digest), 'D7_A1_INDEX')
        seen.add(name)
        qa.require_hash(safe_path(campaign, name), digest)
    need(seen == expected, 'D7_A1_INDEX')
    status = control(campaign/'campaign-status.json', A1_PINS['campaign-status.json'])
    account = control(campaign/'campaign-accounting.json', A1_PINS['campaign-accounting.json'])
    receipts = a1.verified_batches(plan, A1_PINS['train-tile-plan.json'], campaign/'train-tile-qa')
    need(len(receipts) == BATCH_COUNT and status == json.loads(canonical(a1.summarize(plan, receipts)))
         and status['state'] == account['state'] == 'COMPLETE'
         and account['plan_sha256'] == A1_PINS['train-tile-plan.json']
         and plan['commit'] == account['commit'] == A1_COMMIT
         and plan['catalog_sha256'] == a1.CATALOG_PINS, 'D7_A1_COMPLETION')
    rows = [(n, sealed, r) for n, sealed in receipts.items() for r in sealed['report']['results']
            if r['final_decision']['status'] == qa.ELIGIBLE]
    need(len(rows) == status['counts'][qa.ELIGIBLE] == PARENT_COUNTS['train']+NEW_COUNT,
         'D7_A1_ELIGIBLE_COUNT')
    return plan, rows


def recipe(result, tile, catalog_row, lineage):
    candidate = tile['candidate']
    identity = ('image_id', 'oam_id', 'validation_fold')
    need(all(result[k] == candidate[k] == catalog_row[k] for k in identity)
         and result['official_split'] == catalog_row['official_split'] == 'train'
         and result['split'] == catalog_row['split'] == 'train'
         and result['source_object_sha256'] == tile['alias'] == qa.identity(catalog_row)
         and all(type(result[k]) is int for k in ('image_id', 'validation_fold'))
         and 1 <= result['validation_fold'] <= 4 and 'blocked' not in tile
         and all(tile['local_pair'].values())
         and result['final_decision'] == qa.final_decision(result['source_decision'], result['window_decision'])
         and result['final_decision']['status'] == qa.ELIGIBLE
         and type(result['selected_black_support_cells']) is int
         and result['selected_black_support_cells'] == 0, 'D7_A1_RECIPE_BINDING')
    documentary = tile['documentary']
    need(result['stac_sha256'] == candidate['stac_sha256'] and qa.digest(candidate['stac_sha256'])
         and all(result[k] == v for k, v in documentary.items()), 'D7_A1_STAC_BINDING')
    categories = tile['categories']
    need(result['coco_categories'] == categories
         and all(type(k) is int and k in (1, 2) for k in categories), 'D7_A1_CATEGORIES')
    hashes, status = result['source_hashes'], result['source_hash_verification']
    expected = candidate.get('source_hashes')
    need(set(hashes) == {'rgb', 'annotation'} and all(qa.digest(v) for v in hashes.values())
         and (status == 'MATCHED_EXTERNAL_EXPECTED_SHA256'
              and expected == result.get('expected_source_hashes') == hashes
              if expected is not None else
              status == 'SOURCE_AUTHENTICITY_NOT_EXTERNALLY_VERIFIED'
              and 'expected_source_hashes' not in result), 'D7_A1_AUTHENTICITY')
    x, y, w, h = crop = result['crop_xywh']
    oh, ow = result['output_shape']
    transform = result['crop_transform']
    need(all(type(v) is int for v in [*crop, oh, ow]) and min(x, y) >= 0 and (w, h) == (224, 224)
         and x+w <= ow <= catalog_row['width'] and y+h <= oh <= catalog_row['height']
         and len(transform) == 6 and all(type(v) in (int, float) and math.isfinite(v) for v in transform)
         and result['crs'] == catalog_row['crs'] == 'EPSG:3395', 'D7_A1_CROP_GRID')
    return dict({k: result[k] for k in SOURCE_FIELDS if k != 'historical_train_reuse'},
                historical_train_reuse=tile['usage']['v5']['group'],
                categories=categories, expected_source_hashes=expected, a1=lineage,
                catalog_row={k: catalog_row[k] for k in (*identity, 'crs', 'bounds', 'width', 'height')})


def freeze(campaign, commit):
    campaign = plain(Path(campaign))
    plan, eligible = a1_results(campaign)
    config = a1.read_ref(plan['config'])
    root, _, rows, _, _, _ = a1.paths_and_catalog(config)
    parent_ref = config['parent_manifest']
    need(parent_ref['sha256'] == a1.A5_MANIFEST
         and config['parent_roster']['sha256'] == a1.A5_ROSTER, 'D7_A5_ANCHOR')
    parent_doc = a1.read_ref(parent_ref)
    parent = a1.read_ref(config['parent_roster'])['sources']
    need(parent_doc['generation_id'] == A5_GENERATION and parent_doc['complete'] is True
         and parent_doc['roster']['sha256'] == a1.A5_ROSTER
         and parent_doc['eligible_ids'] == {role: [s['image_id'] for s in parent if s['split'] == role]
                                            for role in PARENT_COUNTS}, 'D7_A5_IDENTITY')
    parent_train = {s['image_id']: s for s in parent if s['split'] == 'train'}
    targets = {t['candidate']['image_id']: t for t in plan['tiles']}
    new, reused = [], set()
    evidence = plain(Path(plan['evidence']))
    for n, sealed, result in eligible:
        rid = result['image_id']
        tile = targets[rid]
        if rid in parent_train:
            prior = parent_train[rid]
            need(result['disposition'] == 'REUSED_A5' and tile['materialized_a5']
                 and all(result[k] == prior[k] for k in SOURCE_FIELDS if k != 'historical_train_reuse')
                 and result['a5_report_sha256'] == tile['reuse']['report_sha256'], 'D7_A5_CROP_BINDING')
            reused.add(rid)
        else:
            need(result['disposition'] in {'NEW_ASSESSMENT', 'REASSESSED'}
                 and not tile['materialized_a5'], 'D7_NEW_TILE_BINDING')
            lineage = dict(batch=n, receipt_sha256=sealed['receipt_sha256'],
                           report_sha256=sealed['report_sha256'])
            new.append(recipe(result, tile, rows[rid], lineage))
    need(reused == set(parent_train), 'D7_A5_TRAIN_ALLOWLIST')
    roster = dict(schema=ROSTER, source_generation=qa.GENERATION, commit=commit,
                  purpose='EXPLORATORY_RESEARCH_ONLY', formal_r1='UNCHANGED_HOLD',
                  a1_pins=A1_PINS, catalog_sha256=plan['catalog_sha256'],
                  crop_policy=plan['crop_policy'], labels=plan['labels'],
                  external_independence=plan['external_independence'],
                  photographed_coverage='UNVERIFIED', category_crosswalk='UNVERIFIED',
                  cache=str(root), evidence=str(evidence), a1_root=str(campaign),
                  a1_config=plan['config'], a1_inventory=plan['inventory'],
                  parent=parent_ref, parent_generation=A5_GENERATION,
                  parent_sources=parent, new=sorted(new, key=lambda r: r['image_id']))
    validate_roster(roster)
    return roster


def validate_roster(roster):
    parent, new = roster['parent_sources'], roster['new']
    need(roster['schema'] == ROSTER and roster['source_generation'] == qa.GENERATION
         and roster['parent']['sha256'] == a1.A5_MANIFEST
         and roster['parent_generation'] == A5_GENERATION
         and roster['a1_pins'] == A1_PINS and roster['catalog_sha256'] == a1.CATALOG_PINS
         and roster['crop_policy'] == qa.CROP_POLICY and roster['labels'] == qa.LABEL_POLICY
         and roster['formal_r1'] == 'UNCHANGED_HOLD'
         and Counter(s['split'] for s in parent) == PARENT_COUNTS
         and len(new) == NEW_COUNT and all(s['split'] == 'train' for s in new)
         and [s['image_id'] for s in new] == sorted(s['image_id'] for s in new), 'D7_ROSTER_SCOPE')
    membership([*parent, *new])


def shard_count(roster):
    return (len(roster['new']) + SHARD_SIZE - 1) // SHARD_SIZE


def shard_plan(roster, pin, index):
    need(type(index) is int and 1 <= index <= shard_count(roster), 'D7_SHARD_INDEX')
    return dict(schema=D7_SHARD_PLAN, roster_sha256=pin, index=index,
                sources=roster['new'][(index-1)*SHARD_SIZE:index*SHARD_SIZE])


def expected_source(source, pin):
    crop = source['crop_xywh']
    key = identifier([qa.GENERATION, source['image_id'], source['oam_id'], source['source_object_sha256']])
    return dict({k: source[k] for k in ('image_id', 'oam_id', 'split', 'validation_fold', 'source_object_sha256',
                'crop_xywh', 'historical_train_reuse', 'stac_sha256', 'source_hash_verification',
                'categories', 'a1', 'expected_source_hashes')}, schema=RECEIPT,
                plan_sha256=pin, source_key=key, patch_id=identifier([pin, key, crop]),
                input_sha256=source['source_hashes'], a1_output_shape=source['output_shape'],
                a1_crop_transform=source['crop_transform'], final_decision=qa.ELIGIBLE)


def shard_inputs(plan, pin, evidence):
    sources = plan['sources']
    for oid, stac in {(s['oam_id'], s['stac_sha256']) for s in sources}:
        qa.require_hash(safe_path(evidence, oid+'-stac.json'), stac)
    return LIMITS, [expected_source(s, pin) for s in sources], {
        s['image_id']: s['catalog_row'] for s in sources}


def read_shard(folder, manifest_pin, roster, roster_pin, number):
    folder = plain(Path(folder))
    manifest = control(safe_path(folder, 'manifest.json'), manifest_pin)
    plan_pin = manifest['plan_sha256']
    plan = control(safe_path(folder, 'plan.json'), plan_pin)
    need(set(inventory(folder)) == {'plan.json', 'sources', 'commits', 'manifest.json'}
         and manifest['schema'] == D7_SHARD and manifest['mode'] == 'real-shard'
         and manifest['source_generation'] == qa.GENERATION
         and identifier({k: v for k, v in manifest.items() if k != 'generation_id'}) == manifest['generation_id']
         and plan == shard_plan(roster, roster_pin, number), 'D7_SHARD_BINDING')
    sources = [expected_source(s, plan_pin) for s in plan['sources']]
    keys = [s['source_key'] for s in sources]
    refs = manifest['source_receipts']
    need(keys == [r['source_key'] for r in refs]
         and set(inventory(folder/'sources')) == set(keys)
         and set(inventory(folder/'commits')) == {k+'.json' for k in keys}
         and manifest['eligible_ids'] == {'train': [s['image_id'] for s in sources], 'val': []},
         'D7_SHARD_MEMBERSHIP')
    for source, ref in zip(sources, refs):
        key = source['source_key']
        commit = safe_path(folder, f'commits/{key}.json')
        need(commit.read_bytes() == canonical(dict(ref, plan_sha256=plan_pin)), 'D7_SOURCE_COMMIT')
        path = safe_path(folder, f'sources/{key}/source.json')
        receipt = control(path, ref['sha256'])
        validate_source(path.parent, receipt, source)
        yield receipt, ref['sha256'], path


def read_parent(roster, resolve):
    parent = D6Shards(resolve(roster['parent'], 'aggregate'), roster['parent']['sha256'], resolve=resolve)
    expected = roster['parent_sources']
    need(parent.complete and parent.identity['dataset_id'] == roster['parent_generation']
         and list(parent.samples) == [r['image_id'] for r in expected], 'D7_PARENT_MEMBERSHIP')
    for row in expected:
        record = parent.records[row['image_id']]
        need(all(record[k] == row[k] for k in SOURCE_FIELDS if k not in
                 {'source_hashes', 'output_shape', 'crop_transform'})
             and record['input_sha256'] == row['source_hashes']
             and record['a1_output_shape'] == row['output_shape']
             and record['a1_crop_transform'] == row['crop_transform'], 'D7_PARENT_CROP_BINDING')
    return parent


def locations(ref, kind):
    return Path(ref['path'])


def aggregate_document(roster, roster_ref, shards):
    need(len(shards) == shard_count(roster), 'D7_INCOMPLETE_SHARDS')
    roles = {role: [r['image_id'] for r in [*roster['parent_sources'], *roster['new']] if r['split'] == role]
             for role in PARENT_COUNTS}
    doc = dict(schema=DATASET, source_generation=qa.GENERATION,
               purpose=roster['purpose'], formal_r1=roster['formal_r1'],
               roster=roster_ref, parent=roster['parent'], parent_generation=roster['parent_generation'],
               shards=shards, eligible_ids=roles, complete=True)
    return dict(doc, generation_id=identifier(doc))


class D7Data:
    """A5 products by reference, followed by exact D7 shard membership."""

    def __init__(self, manifest_path, manifest_sha256, *, resolve=locations):
        self.manifest_path = plain(Path(manifest_path))
        self.manifest_sha256 = manifest_sha256
        doc = control(self.manifest_path, manifest_sha256)
        self._load(doc, resolve)
        self.identity = dict(dataset_id=doc['generation_id'], manifest_sha256=manifest_sha256,
                             source_generation=qa.GENERATION, purpose=doc['purpose'])

    def _load(self, doc, resolve):
        ref = doc['roster']
        roster = control(resolve(ref, 'roster'), ref['sha256'])
        validate_roster(roster)
        need(doc == aggregate_document(roster, ref, doc['shards']), 'D7_AGGREGATE_BINDING')
        self.parent = read_parent(roster, resolve)
        self.samples = dict(self.parent.samples)
        self.crop_positions = dict(self.parent.crop_positions)
        self.records = dict(self.parent.records)
        self._sources = {}
        used_patches = {r['patch_id'] for r in self.records.values()}
        used_keys = {r['source_key'] for r in self.records.values()}
        for n, shard in enumerate(doc['shards'], 1):
            need(shard['index'] == n, 'D7_SHARD_ORDER')
            for receipt, pin, path in read_shard(resolve(shard, 'shard'), shard['sha256'], roster, ref['sha256'], n):
                rid, patch, key = (receipt[k] for k in ('image_id', 'patch_id', 'source_key'))
                need(rid not in self.samples and patch not in used_patches and key not in used_keys,
                     'D7_PRODUCT_IDENTITY_DUPLICATE')
                used_patches.add(patch)
                used_keys.add(key)
                self.records[rid] = receipt
                self._sources[rid] = (receipt, pin, path)
                self.samples[rid] = dict(image_id=rid, oam_id=receipt['oam_id'], split='train',
                                         grid=receipt['full_grid'])
                self.crop_positions[rid] = [tuple(receipt['crop_xywh'][:2])]
        need(doc['eligible_ids'] == {role: [i for i, s in self.samples.items() if s['split'] == role]
                                     for role in PARENT_COUNTS}, 'D7_AGGREGATE_MEMBERSHIP')
        self.complete = True

    def patch(self, item, split):
        import torch

        rid = item['image_id']
        need(type(rid) is int and rid in self.samples, 'UNKNOWN_D7_TILE')
        qa.require_hash(self.manifest_path, self.manifest_sha256)
        if rid not in self._sources:
            return self.parent.patch(item, split)
        receipt, pin, path = self._sources[rid]
        crop = item['crop_xywh']
        need(split == 'train' and item['oam_id'] == receipt['oam_id']
             and crop == receipt['crop_xywh'] and all(type(v) is int for v in crop), 'D7_PATCH_IDENTITY')
        arrays = validate_source(path.parent, control(path, pin), receipt)
        return (torch.from_numpy(arrays['rgb.tif']).unsqueeze(0).to(torch.float32)/255,
                torch.from_numpy(arrays['canopy_mask.tif']).to(torch.long), arrays)


def finalize(output, roster, ref, shards, *, resolve=locations):
    doc = aggregate_document(roster, ref, shards)
    D7Data.__new__(D7Data)._load(doc, resolve)
    payload = canonical(doc)
    dest = plain(output/'manifest.json')
    partial = plain(output/'.manifest.partial')
    if dest.exists():
        need(dest.read_bytes() == payload, 'D7_PUBLISHED_AGGREGATE_MISMATCH')
        if partial.exists():
            need(partial.samefile(dest), 'D7_AGGREGATE_PARTIAL_MISMATCH')
            partial.unlink()
    else:
        if partial.exists():
            need(partial.read_bytes() == payload, 'D7_AGGREGATE_PARTIAL_MISMATCH')
        else:
            write_new(partial, payload, CONTROL_LIMIT)
        os.link(partial, dest)
        partial.unlink()
    return dict(manifest_sha256=qa.sha(dest), generation_id=doc['generation_id'])


def private_output(roster_path, roster, output):
    import ctypes
    from ctypes import wintypes

    cfg = a1.read_ref(roster['a1_config'])
    roots = [Path(roster[k]) for k in ('cache', 'evidence', 'a1_root')]
    paths = [Path(r['path']) for r in (roster['parent'], roster['a1_inventory'],
              roster['a1_config'], cfg['protected'], cfg['parent_roster'], *cfg['a1_reports'])]
    production_roots = [Path(cfg[k]['path']).parent.parent for k in ('parent_manifest', 'protected')]
    require_local_fixed(roster_path, output, *roots, *paths, *production_roots)
    output_scope(roster_path, *map(plain, roots[:2]), output,
                 (plain(roots[2]), *map(plain, production_roots), *(plain(p).parent for p in paths)))
    get_volume = ctypes.WinDLL('kernel32', use_last_error=True).GetVolumeInformationW
    get_volume.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD,
                           ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                           ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR, wintypes.DWORD]
    get_volume.restype = wintypes.BOOL
    fs = ctypes.create_unicode_buffer(32)
    need(get_volume(output.anchor, None, 0, None, None, None, fs, len(fs)) and fs.value == 'NTFS',
         'RESOURCE_STOP: NTFS output required')


def worker(action, roster_path, pin, output, number='0'):
    offline_worker()
    WindowsJob.require_current(LIMITS['commit_bytes'])
    if action == 'verify':
        reader = D7Data(Path(roster_path), pin)
        result = dict(reader.identity, counts=dict(Counter(
            row['split'] for row in reader.samples.values())))
        print(canonical(result).decode(), end='')
        return
    roster_path, output = map(lambda p: plain(Path(p)), (roster_path, output))
    roster = control(roster_path, pin)
    validate_roster(roster)
    private_output(roster_path, roster, output)
    if action == 'parent':
        read_parent(roster, locations)
        result = dict(parent_verified=True)
    elif action == 'shard':
        n = int(number)
        plan = shard_plan(roster, pin, n)
        path = plain(output/f'shard-plan-{n:03d}.json')
        payload = canonical(plan)
        if not path.exists():
            write_new(path, payload, CONTROL_LIMIT)
        plan_pin = identifier(plan)
        need(path.read_bytes() == payload, 'D7_SHARD_PLAN_MISMATCH')
        folder = plain(output/f'shard-{n:03d}')
        inputs = shard_inputs(plan, plan_pin, plain(Path(roster['evidence'])))
        result = publish(path, plan_pin, plain(Path(roster['cache'])), folder, inputs,
                         resume=folder.exists(), real=True)
    else:
        need(action == 'final', 'D7_WORKER_ACTION')
        shards = [completed_shard(output, pin, n) for n in range(1, shard_count(roster)+1)]
        result = finalize(output, roster, a1.ref(roster_path, pin), shards)
    print(canonical(result).decode(), end='')


def completed_shard(output, roster_pin, index):
    folder = plain(output/f'shard-{index:03d}')
    path = safe_path(output, f'shard-result-{index:03d}.json')
    need(path.stat().st_size <= CONTROL_LIMIT, 'D7_CONTROL_SIZE')
    saved = qa.strict_json(path.read_bytes())
    pin = saved['manifest_sha256']
    need(saved['roster_sha256'] == roster_pin and saved['index'] == index
         and qa.digest(pin), 'D7_COMPLETED_SHARD_PIN')
    qa.require_hash(safe_path(folder, 'manifest.json'), pin)
    return dict(index=index, path=str(folder), sha256=pin)


def run(roster_path, pin, output, limit):
    roster = control(roster_path, pin)
    validate_roster(roster)
    private_output(roster_path, roster, output)
    cfg = a1.read_ref(roster['a1_config'])
    # One catalog pin check per invocation. Categories and rows were frozen in the roster.
    for key, relative in qa.FILES.items():
        qa.require_hash(safe_path(Path(cfg['cache']), relative), roster['catalog_sha256'][key])
    total = shard_count(roster)
    need(limit is None or type(limit) is int and limit > 0, 'D7_SHARD_RUN_LIMIT')
    need(shutil.disk_usage(output.parent).free >= total*LIMITS['physical_bytes']+LIMITS['free_bytes'],
         'D7_CAMPAIGN_DISK_HEADROOM')
    marker = plain(output/'run.json')
    payload = canonical(dict(schema=ROSTER, roster_sha256=pin))
    if not output.exists():
        output.mkdir()
        write_new(marker, payload, CONTROL_LIMIT)
    need(marker.is_file() and marker.read_bytes() == payload, 'D7_RUN_BINDING')

    # The same local byte-range lock pattern used by D7-A1.
    import msvcrt
    with marker.open('r+b') as stream:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        allowed = {'run.json', 'manifest.json', '.manifest.partial'}
        for n in range(1, total+1):
            allowed.update({f'shard-{n:03d}', f'shard-plan-{n:03d}.json', f'shard-result-{n:03d}.json'})
        need(set(inventory(output)) <= allowed, 'D7_RUN_INVENTORY')
        pending = []
        for n in range(1, total+1):
            result = plain(output/f'shard-result-{n:03d}.json')
            if result.exists():
                completed_shard(output, pin, n)
            else:
                pending.append(n)
        need(not pending or pending == list(range(pending[0], total+1)), 'D7_SHARD_GAP')
        if pending:
            watch(('parent', roster_path, pin, output), LIMITS, attempt=True, tile_products=True)
        for n in pending[:limit]:
            result = watch(('shard', roster_path, pin, output, n), LIMITS, attempt=True, tile_products=True)
            record = dict(result, roster_sha256=pin, index=n)
            write_new(output/f'shard-result-{n:03d}.json', canonical(record), CONTROL_LIMIT)
            print(canonical(record).decode(), end='', flush=True)
        if limit is None or len(pending) <= limit:
            result = watch(('final', roster_path, pin, output), LIMITS, attempt=True, tile_products=True)
            print(canonical(result).decode(), end='')
        else:
            print(canonical(dict(state='INCOMPLETE', remaining_shards=len(pending)-limit)).decode(), end='')


def git(*args):
    return subprocess.check_output(['git', '--no-optional-locks', *args],
                                   cwd=qa.REPO, text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    prepare = commands.add_parser('plan')
    prepare.add_argument('--campaign', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    produce = commands.add_parser('run')
    for name in ('roster', 'output'):
        produce.add_argument('--'+name, type=Path, required=True)
    produce.add_argument('--roster-sha256', required=True)
    produce.add_argument('--execute', action='store_true', required=True)
    produce.add_argument('--shards', type=int)
    check = commands.add_parser('verify')
    check.add_argument('--manifest', type=Path, required=True)
    check.add_argument('--manifest-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'verify':
            result = watch(('verify', args.manifest, args.manifest_sha256, '.'), LIMITS,
                           attempt=True, tile_products=True)
            print(canonical(result).decode(), end='')
            return 0
        need(not git('status', '--porcelain'), 'D7_CLEAN_CHECKOUT_REQUIRED')
        commit = git('rev-parse', 'HEAD')
        out = plain(args.output)
        if args.action == 'plan':
            roster = freeze(args.campaign, commit)
            plan = plain(Path(roster['a1_root'])/'train-tile-plan.json')
            private_output(plan, roster, out)
            need(shutil.disk_usage(out.parent).free >= LIMITS['free_bytes']+CONTROL_LIMIT,
                 'D7_PLAN_DISK_HEADROOM')
            write_new(out, canonical(roster), CONTROL_LIMIT)
            print(canonical(dict(roster_sha256=qa.sha(out), shards=shard_count(roster))).decode(), end='')
        else:
            roster_path = plain(args.roster)
            need(control(roster_path, args.roster_sha256)['commit'] == commit, 'D7_CHECKOUT_CHANGED')
            run(roster_path, args.roster_sha256, out, args.shards)
        return 0
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, qa.Decision) as exc:
        parser.exit(1, f'D7-A2 STOP: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
