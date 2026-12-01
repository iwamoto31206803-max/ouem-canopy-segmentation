import json
import math
import random
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import d6b_bundle as bundle
import d6b_relay as relay
import d6b_train as train
from research_val18_recovery import verified_load
from test_research_cuda import ToyModel


class StochasticToy(ToyModel):
    def forward(self,x,y):
        if self.training:
            x=x*(0.5+torch.rand(())+random.random()+float(np.random.rand()))
        return super().forward(x,y)


@pytest.fixture
def run(tmp_path,request):
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    samples={i:dict(image_id=i,split='train' if i<3 else 'val',oam_id=str(i),grid={'shape':[230,230]})
             for i in (1,2,3)}
    def patch(row,split):
        assert row['crop_xywh']==[2,3,224,224]
        assert row['image_id']<3 if split=='train' else row['image_id']>=3
        return (torch.full((1,3,224,224),.2*row['image_id']),
                torch.full((1,224,224),row['image_id']%2,dtype=torch.long),{})
    data=SimpleNamespace(samples=samples,crop_positions={i:[(2,3)] for i in samples},
                         identity={'dataset_id':'synthetic'},patch=patch)
    historical=SimpleNamespace(entries=[dict(image_id=4,oam_id='4',crop_xywh=[2,3,224,224])],
                               identity={'dataset_id':'old-synthetic'},patch=patch)
    binding,schedule=train.make_binding(dict(commit='1'*40,initializer_sha256='e'*64),'8'*64,data,historical,
                                        run_id='synthetic',total=4,save_every=2,eval_every=4)
    if getattr(request,'param',False):
        binding.update(schema=train.D7_PLAN,kind=train.D7_KIND)
    env={'software':{'torch':'test'},'device':'cpu'}

    def segment(name,updates,**kwargs):
        return train.run_segment(data,historical,kwargs.pop('binding',binding),schedule,StochasticToy,
                'cpu',env,name,tmp_path/('local-'+name),tmp_path/('relay-'+name),updates=updates,
                seconds=100,reserve=10,max_vram=1,**kwargs)
    try:
        yield segment,binding,schedule
    finally:
        torch.set_num_threads(previous)


def checkpoint(tmp_path,session,result):
    ref=[p for p in result['published'] if p['kind']=='checkpoint'][-1]
    return tmp_path/('relay-'+session)/ref['name'],ref['receipt_sha256']


def committed_updates(tmp_path,session,result,kind):
    intervals=[]
    for ref in result['published']:
        folder=tmp_path/('relay-'+session)/ref['name']
        receipt=relay.verify(folder,ref['receipt_sha256'])
        logs=sorted(folder.glob('update-*.json'))
        jsonl=folder/'updates.jsonl'
        if ref['kind']!='checkpoint':
            assert not logs and not jsonl.exists()
            continue
        assert receipt['details']['completed']==ref['step']
        if kind==train.D7_KIND:
            assert not logs and 'updates.jsonl' in receipt['files']
            with jsonl.open('rb') as handle:
                records=[json.loads(line) for line in handle]
        else:
            assert not jsonl.exists()
            records=[json.loads(path.read_bytes()) for path in logs]
        intervals.append(records)
    return intervals


def update_item(record):
    return {key:record[key] for key in ('step','image_id','oam_id','crop_xywh')}


@pytest.mark.parametrize('run',[False,True],ids=['d6','d7'],indirect=True)
def test_cold_relocated_round_trip_matches_continuous_cpu(run,tmp_path):
    segment,binding,schedule=run
    continuous=segment('whole',4)
    first=segment('first',1)
    address,pin=checkpoint(tmp_path,'first',first)
    readback=tmp_path/'cold-readback'
    relay.copy(address,pin,readback)
    shutil.rmtree(tmp_path/'local-first')
    second=segment('second',3,resume=readback,receipt_sha=pin)
    assert second['parent']['completed']==1 and second['parent']['receipt_sha256']==pin
    assert second['status']==continuous['status']=='RUN_COMPLETE'
    segmented=(committed_updates(tmp_path,'first',first,binding['kind'])
               +committed_updates(tmp_path,'second',second,binding['kind']))
    uninterrupted=committed_updates(tmp_path,'whole',continuous,binding['kind'])
    assert [[r['step'] for r in interval] for interval in segmented]==[[1],[2],[3,4]]
    assert [[r['step'] for r in interval] for interval in uninterrupted]==[[1,2],[3,4]]
    split_records=[r for interval in segmented for r in interval]
    whole_records=[r for interval in uninterrupted for r in interval]
    assert [update_item(r) for r in split_records]==schedule['train']
    for split,whole in zip(split_records,whole_records,strict=True):
        for row in (split,whole):
            assert set(row)==set(update_item(row))|{'loss','seconds','memory'}
            assert math.isfinite(row['loss']) and row['seconds']>=0 and row['memory']=={}
        assert {**split,'seconds':whole['seconds']}==whole
    if binding['kind']==train.D7_KIND:
        with (readback/'updates.jsonl').open('ab') as log:
            log.write(b'\n')
        with pytest.raises(ValueError,match='SHA'):
            relay.verify(readback,pin)
    def state(name,result):
        folder,pin=checkpoint(tmp_path,name,result)
        ref=relay.verify(folder,pin)['files']['checkpoint.pth']
        return verified_load(folder/'checkpoint.pth',ref['sha256'],ref['size'],torch)
    assert state('second',second)['fingerprints']==state('whole',continuous)['fingerprints']
    assert state('second',second)['next_item'] is None
    assert state('second',second)['kind']==binding['kind']
    final,final_pin=checkpoint(tmp_path,'second',second)
    init_pin=first['published'][0]['receipt_sha256']
    comp=train.compare_cohorts(tmp_path/'relay-first/evaluation-0000',init_pin,final,final_pin)
    assert comp['final_step']==4 and set(comp['cohorts'])=={'fresh_val25','historical_val18'}
    assert len(list(final.rglob('*.png')))==2


def test_resume_rejects_bad_hash_config_session_and_payload(run,tmp_path):
    segment,binding,_=run
    first=segment('first',2)
    address,pin=checkpoint(tmp_path,'first',first)
    with pytest.raises(ValueError,match='SHA|PIN'):
        segment('bad-pin',2,resume=address,receipt_sha='0'*64)
    with pytest.raises(ValueError,match='receipt binding'):
        segment('first',2,resume=address,receipt_sha=pin)
    with pytest.raises(ValueError,match='receipt binding'):
        segment('other',2,resume=address,receipt_sha=pin,binding=dict(binding,run_id='other'))
    (address/'checkpoint.pth').write_bytes(b'bad')
    with pytest.raises(ValueError,match='SHA'):
        segment('damaged',2,resume=address,receipt_sha=pin)


def test_expired_budget_avoids_updates(run):
    segment,_,_=run
    times=iter((0,95,95,95,95))
    result=segment('expired',2,clock=lambda:next(times))
    assert result['status']=='TIME_RESERVE' and result['completed']==0
    assert all(r['kind']!='checkpoint' for r in result['published'])


@pytest.mark.parametrize('names',[['../escape'],['a','A'],['C:/other'],['a/x','A/y'],['a','a/x'],['COM1.txt']])
def test_archive_rejects_unsafe_members(names,tmp_path):
    archive=tmp_path/'bad.zip'
    with ZipFile(archive,'w') as z:
        for name in names:
            z.writestr(name,'x')
    with pytest.raises(ValueError,match='Unsafe'):
        bundle.unpack(archive,bundle.sha(archive),tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_d7_bundle_caps_and_fixed_schedule(tmp_path,monkeypatch):
    from d6a3_produce import canonical
    from types import SimpleNamespace

    archive=tmp_path/'sized.zip'
    with ZipFile(archive,'w') as z:
        z.writestr('bundle.json',canonical(dict(schema=bundle.D7_SCHEMA,files={'x':{'size':1}})))
        z.writestr('x','x')
    monkeypatch.setattr(bundle,'D7_LIMIT',32)
    with pytest.raises(ValueError, match='capacity'):
        bundle.unpack(archive,bundle.sha(archive),tmp_path/'output')
    assert not (tmp_path/'output').exists()

    data=SimpleNamespace(identity={'dataset_id':bundle.D7_ID},samples={
        i:dict(oam_id=str(i//8),split='train' if i<=1648 else 'val',grid={'shape':[226,226]})
        for i in range(1,1674)},crop_positions={i:[(1,1)] for i in range(1,1674)})
    historical=SimpleNamespace(entries=[{'image_id':i} for i in range(18)],identity={'dataset_id':'historical'})
    spec=dict(schema=bundle.D7_SCHEMA,commit='1'*40,initializer_sha256='2'*64)
    args=dict(run_id='d7',total=6592,save_every=824,eval_every=824)
    binding,schedule=train.make_binding(spec,'3'*64,data,historical,**args)
    assert (binding['schema'],binding['kind'])==(train.D7_PLAN,train.D7_KIND)
    for start in range(0,6592,1648):
        assert sorted(row['image_id'] for row in schedule['train'][start:start+1648])==list(range(1,1649))
    assert all(row['crop_xywh']==[1,1,224,224] for row in schedule['train'])
    assert len(canonical(schedule))<8*1024**2
    with pytest.raises(ValueError,match='Fixed D7 schedule'):
        train.make_binding(spec,'3'*64,data,historical,**dict(args,total=6591))


@pytest.mark.parametrize('run',[False,True],ids=['d6','d7'],indirect=True)
def test_interrupted_update_preserves_prior_relay(run,tmp_path,monkeypatch):
    segment,binding,schedule=run
    original=train.d5.update
    count=0
    def update(*args):
        nonlocal count
        count+=1
        if count==4:
            raise RuntimeError('interrupted update')
        return original(*args)
    monkeypatch.setattr(train.d5,'update',update)
    with pytest.raises(RuntimeError,match='interrupted'):
        segment('interrupted',4)
    previous=tmp_path/'relay-interrupted/checkpoint-0002'
    pin=bundle.sha(previous/'receipt.json')
    assert relay.verify(previous,pin)['details']['completed']==2
    assert not (previous.parent/'checkpoint-0004').exists()
    if binding['kind']==train.D7_KIND:
        pending=tmp_path/'local-interrupted/pending/updates.jsonl'
        assert [update_item(json.loads(line)) for line in pending.read_bytes().splitlines()]==schedule['train'][2:3]
        assert [update_item(json.loads(line)) for line in (previous/'updates.jsonl').read_bytes().splitlines()]==schedule['train'][:2]
    monkeypatch.setattr(train.d5,'update',original)
    recovered=segment('recovered',2,resume=previous,receipt_sha=pin)
    assert recovered['completed']==4
    assert [[update_item(r) for r in interval] for interval in
            committed_updates(tmp_path,'recovered',recovered,binding['kind'])]==[schedule['train'][2:]]
    assert bundle.sha(previous/'receipt.json')==pin


@pytest.mark.parametrize('run',[True],ids=['d7'],indirect=True)
def test_d7_checkpoint_refuses_missing_update(run,tmp_path,monkeypatch):
    segment,_,_=run
    original=train.d5.update
    path=tmp_path/'local-gap/pending/updates.jsonl'

    def update(*args):
        if path.exists():
            path.write_bytes(b'')
        return original(*args)

    monkeypatch.setattr(train.d5,'update',update)
    with pytest.raises(ValueError,match='D7 update log'):
        segment('gap',2)
    assert not list((tmp_path/'relay-gap').glob('checkpoint-*'))
    assert path.exists() and (path.parents[1]/'error.json').exists()
