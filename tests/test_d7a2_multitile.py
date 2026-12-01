from pathlib import Path
import shutil

import pytest

from test_d6a32_gate import fake_real, synthetic
import d6a32_gate as gate
import d6a3_guard
import d6a3_produce as producer
from d6a4 import SOURCE_FIELDS, aggregate_document
import d6b_bundle as bundle
import d7a2_multitile as d7
from test_research_data import pilot as historical_fixture


def test_frozen_recipe_binds_hash_basis_and_rejects_hold(fake_real):
    plan, _, (_, root, _, _), _ = fake_real
    rows, _, _ = d7.qa.load_catalog({k: root/v for k, v in d7.qa.FILES.items()})
    result = plan['sources'][0]
    row = rows[result['image_id']]
    candidate = {k: result[k] for k in ('image_id', 'oam_id', 'validation_fold', 'stac_sha256')}
    candidate['source_hashes'] = result['source_hashes']
    tile = dict(candidate=candidate, alias=d7.qa.identity(row), local_pair={'rgb': True, 'annotation': True},
                documentary={}, categories=result['coco_categories'], usage={'v5': {'group': False}})
    lineage = dict(batch=1, receipt_sha256='1'*64, report_sha256='2'*64)
    recipe = d7.recipe(result, tile, row, lineage)
    assert recipe['expected_source_hashes'] == result['source_hashes']
    assert recipe['crop_xywh'] == result['crop_xywh'] and recipe['a1'] == lineage
    changed = dict(result, source_hash_verification='SOURCE_AUTHENTICITY_NOT_EXTERNALLY_VERIFIED')
    with pytest.raises(ValueError, match='D7_A1_AUTHENTICITY'):
        d7.recipe(changed, tile, row, lineage)
    changed = dict(result, window_decision=dict(status=d7.qa.HOLD, reason='TEST', observed=None))
    with pytest.raises(ValueError, match='D7_A1_RECIPE_BINDING'):
        d7.recipe(changed, tile, row, lineage)


@pytest.mark.parametrize('synthetic', [(320, 8)], indirect=True)
def test_composed_multitile_products_and_resume(fake_real, historical_fixture, monkeypatch):
    plan, write, (base, root, evidence, out), _ = fake_real
    monkeypatch.setattr(d6a3_guard, 'allocated_bytes', lambda p: p.stat().st_size)
    parent_rows = [{k: r[k] for k in SOURCE_FIELDS} for r in plan['sources'][:4]]
    pilot_plan = dict(plan, sources=parent_rows)
    pilot_ref = write('plan.json', pilot_plan)
    expected = gate.verify_evidence(pilot_plan, pilot_ref['sha256'], base, root, evidence)
    pilot = out.with_name('pilot')
    info = producer.publish(base/'plan.json', pilot_ref['sha256'], root, pilot, expected, real=True)
    parent_roster = dict(schema=gate.ROSTER, pilot_sha256=info['manifest_sha256'], sources=parent_rows,
                         shard_sizes=[])
    old = write('old.json', parent_roster)
    parent_doc = aggregate_document(old, parent_roster,
                                    [dict(path=str(pilot), sha256=info['manifest_sha256'])], 4)
    parent = write('parent.json', parent_doc)
    parent['path'] = str(base/parent['path'])
    original = {p: d7.qa.sha(p) for p in pilot.rglob('*') if p.is_file()}

    train = parent_rows[0]
    assert train['split'] == 'train'
    catalog, _, _ = gate.qa.load_catalog({k:root/v for k,v in gate.qa.FILES.items()})
    new = []
    for row in plan['sources'][4:]:
        if row['split'] == 'val':
            continue
        rid, oid = row['image_id'], train['oam_id']
        for suffix, subdir in (('tif', 'images'), ('png', 'masks')):
            files = root/'extracted/dataset/holdout'/subdir
            shutil.copyfile(files/f"{row['oam_id']}_{rid}.{suffix}", files/f'{oid}_{rid}.{suffix}')
        source = {k: row[k] for k in SOURCE_FIELDS}
        source.update({k: train[k] for k in ('oam_id', 'validation_fold', 'source_object_sha256',
                                             'stac_sha256')})
        source.update(categories=[], expected_source_hashes=None,
                      a1=dict(batch=1, receipt_sha256='1'*64, report_sha256='2'*64),
                      catalog_row=dict(catalog[rid], oam_id=oid, validation_fold=train['validation_fold']))
        new.append(source)
    assert len(new) == 2
    new.sort(key=lambda r: r['image_id'])
    monkeypatch.setattr(d7, 'SHARD_SIZE', 1)
    monkeypatch.setattr(d7, 'NEW_COUNT', 2)
    monkeypatch.setattr(d7, 'PARENT_COUNTS', {'train': 2, 'val': 2})
    monkeypatch.setattr(d7.a1, 'A5_MANIFEST', parent['sha256'])
    monkeypatch.setattr(d7, 'A5_GENERATION', parent_doc['generation_id'])
    roster = dict(schema=d7.ROSTER, source_generation=d7.qa.GENERATION, parent=parent,
                  parent_generation=d7.A5_GENERATION, a1_pins=d7.A1_PINS,
                  catalog_sha256=d7.a1.CATALOG_PINS, crop_policy=d7.qa.CROP_POLICY,
                  labels=d7.qa.LABEL_POLICY, formal_r1='UNCHANGED_HOLD', purpose='EXPLORATORY_RESEARCH_ONLY',
                  parent_sources=parent_rows, new=new)
    pin = write('d7.json', roster)
    pin['path'] = str(base/pin['path'])
    d7.validate_roster(roster)
    bad = dict(new[0], source_hashes=dict(new[0]['source_hashes'], rgb='0'*64))
    with pytest.raises(ValueError, match='INPUT_PIN_MISMATCH'):
        producer.stage_source(root, out/'unused', d7.expected_source(bad, pin['sha256']),
                              bad['catalog_row'], d7.LIMITS['temporary_bytes'], real=True)
    assert not out.exists()

    def interrupt(event):
        if event == 'source_verified':
            raise RuntimeError('interrupted')

    out.mkdir()
    refs = []
    for n in (1, 2):
        child = d7.shard_plan(roster, pin['sha256'], n)
        child_pin = write(f'child-{n}.json', child)
        path = base/child_pin['path']
        ready = d7.shard_inputs(child, child_pin['sha256'], evidence)
        folder = out/f'shard-{n:03d}'
        if n == 1:
            with pytest.raises(RuntimeError, match='interrupted'):
                producer.publish(path, child_pin['sha256'], root, folder, ready, real=True, hook=interrupt)
            assert not (folder/'manifest.json').exists()
        result = producer.publish(path, child_pin['sha256'], root, folder, ready, real=True, resume=n == 1)
        write_path = out/f'shard-result-{n:03d}.json'
        write_path.write_bytes(producer.canonical(dict(result, roster_sha256=pin['sha256'], index=n)))
        refs.append(d7.completed_shard(out, pin['sha256'], n))
        if n == 1:
            with pytest.raises(ValueError, match='D7_INCOMPLETE_SHARDS'):
                d7.finalize(out, roster, pin, refs)
            assert not (out/'manifest.json').exists()
    result = d7.finalize(out, roster, pin, refs)
    (out/'.manifest.partial').hardlink_to(out/'manifest.json')
    assert d7.finalize(out, roster, pin, refs) == result
    assert not (out/'.manifest.partial').exists()
    reader = d7.D7Data(out/'manifest.json', result['manifest_sha256'])
    assert list(reader.samples) == [r['image_id'] for r in parent_rows+new]
    for row in parent_rows+new:
        rgb, gt, _ = reader.patch(row, row['split'])
        assert rgb.shape == (1, 3, 224, 224) and gt.shape[-2:] == (224, 224)
    with pytest.raises(ValueError, match='D7_PATCH_IDENTITY'):
        reader.patch(new[0], 'val')
    with pytest.raises(ValueError, match='D7_PATCH_IDENTITY'):
        reader.patch(dict(new[0], crop_xywh=[0, 0, 224, 224]), 'train')
    with pytest.raises(ValueError, match='D7_TILE_IDENTITY'):
        d7.membership([*parent_rows, *new, new[0]])
    with pytest.raises(ValueError, match='D7_GROUP_OR_ALIAS_CONFLICT'):
        d7.membership([*parent_rows, dict(new[0], split='val', validation_fold=0)])
    with pytest.raises(ValueError, match='D7_GROUP_OR_ALIAS_CONFLICT'):
        d7.membership([*parent_rows, dict(new[0], oam_id='alias-with-another-name')])
    with pytest.raises(ValueError, match='D7_PARENT_CROP_BINDING'):
        d7.read_parent(dict(roster, parent_sources=[dict(parent_rows[0], crop_xywh=[0, 0, 224, 224]),
                                                   *parent_rows[1:]]), d7.locations)
    assert {p: d7.qa.sha(p) for p in original} == original
    product = next(Path(refs[0]['path']).rglob('rgb.tif'))
    original_product = product.read_bytes()
    product.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='PRODUCT_INTEGRITY_FAIL'):
        reader.patch(new[0], 'train')

    # Re-encode no products: restore the fixture bytes to test portable reuse.
    product.write_bytes(original_product)
    check_portable(out/'manifest.json', result, pin['sha256'], parent['sha256'],
                   base, pilot, historical_fixture, monkeypatch)


def check_portable(manifest, result, roster_pin, parent_pin, base, pilot, historical, monkeypatch):
    history_root, plan, reviews = historical
    v5 = base.parent/'v5'
    v5.mkdir()
    history_root.rename(v5/'dataset-v5')
    val = [r for r in plan['samples'] if r['split']=='val']
    for row in val:
        for pin in row['products'].values():
            src=v5/'dataset-v5'/pin['path']
            dst=src.parent/'crop-10-20'/src.name
            dst.parent.mkdir(exist_ok=True)
            src.rename(dst)
            pin['path']=dst.relative_to(v5/'dataset-v5').as_posix()
    reviews['samples'] = [dict(image_id=r['image_id'],crop_xywh=r['crop_xywh'],
                               decision='CLEAR_FOR_EXPLORATION') for r in val]

    def write(path, obj):
        path.write_bytes(producer.canonical(obj))
        return d7.qa.sha(path)

    plan_pin = write(v5/'dataset-v5/crop_plan.json',plan)
    review_pin = write(v5/'research_review.json',reviews)
    candidates_pin = write(v5/'candidates.json',{})
    freeze_pin = write(v5/'dataset_freeze_v5.json',dict(identity=dict(
        crop_plan_sha256=plan_pin,research_review_sha256=review_pin,candidate_manifest_sha256=candidates_pin)))
    for name,pin in (('PLAN',plan_pin),('REVIEW',review_pin),('CANDIDATES',candidates_pin)):
        monkeypatch.setattr(bundle.d5,name,pin)
    monkeypatch.setattr(bundle.d5,'VAL',[r['image_id'] for r in val])
    monkeypatch.setattr(bundle,'V5_PINS',dict(zip(bundle.V5_PINS,(plan_pin,review_pin,candidates_pin,freeze_pin))))
    for key,value in dict(D7_SHA=result['manifest_sha256'],D7_ID=result['generation_id'],D7_ROSTER_SHA=roster_pin,
                          A5_SHA=parent_pin,D7_TRAIN=4,D7_FRESH=2,D7_GROUPS=2).items():
        monkeypatch.setattr(bundle,key,value)
    zip_path = base.parent/'portable.zip'
    packed = bundle.pack(None,v5,zip_path,'1'*40,d7=manifest)
    # The frozen original paths in the controls cannot resolve at readback.
    for original in (base,pilot,manifest.parent,v5):
        original.rename(original.with_name('relocated-'+original.name))
    output=base.parent/'portable'
    restored=bundle.unpack(zip_path,packed['archive_sha256'],output)
    assert restored['identity']['dataset_id']==result['generation_id']
    assert (restored['train'],restored['val'],restored['historical_val'])==(4,2,len(val))
    assert len(list(output.rglob('*.tif')))==3*(6+len(val))
