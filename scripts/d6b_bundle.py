"""Private D6-A5 or D7-A2 and historical Val18 bundle for Notebook scratch."""
import argparse
import re
import shutil
import stat
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from d6a3_produce import canonical, identifier, need, pinned, plain
from d6a4 import D6Shards
from d6a_research_qa import digest, sha, strict_json
from d7a2_multitile import D7Data
from r1_dataset import safe_path
import research_cuda as d5
from research_data import ResearchData

SCHEMA='ouem-d6-input-v1'
A5_SHA='66b2ab066eb362c583456bc270609dca533da2bafbf8f9645c07529409e4cff5'
A5_ID='9571151c0037d2ba7b05c9ad46a860579efa547d62a7248eccac7c96b47faf60'
LIMIT=128*1024**2
MEMBERS=1536
D7_SCHEMA='ouem-d7-input-v1'
D7_SHA='40094dade80bb95f90d8562c1cf05d5aae82e9b7dd1d5b5a334628528dcb6fa6'
D7_ID='2700e36f8ffd18744ef91f81c1d400192b19bcb10be8567be1764218e448f2c6'
D7_ROSTER_SHA='0b8b06fad1595c9eed5838a765a7f25d902421ef4f314a7be5b87070df4990fd'
D7_TRAIN=1648
D7_FRESH=25
D7_GROUPS=227
D7_LIMIT=512*1024**2
D7_MEMBERS=12000
CONTROL_LIMIT=4*1024**2
V5_PINS={'crop_plan.json':d5.PLAN,'research_review.json':d5.REVIEW,
         'candidates.json':d5.CANDIDATES,'dataset_freeze_v5.json':d5.FREEZE}


class HistoricalVal(ResearchData):
    """Pinned Val-only projection. Uses the frozen product reader and patch API."""
    def __init__(self, root):
        self.root=Path(root)
        self.plan_path,self.review_path,self.candidates_path=(
            safe_path(self.root,k) for k in ('crop_plan.json','research_review.json','candidates.json'))
        plan, review, _,freeze=(pinned(safe_path(self.root,k),pin) for k,pin in V5_PINS.items())
        self.expanded=True
        self.identity=freeze['identity']
        need(self.identity['crop_plan_sha256']==d5.PLAN and self.identity['research_review_sha256']==d5.REVIEW
             and self.identity['candidate_manifest_sha256']==d5.CANDIDATES, 'Historical freeze binding')
        self.targets={i:'val' for i in d5.VAL}
        allowed={self._key(r) for r in review['samples'] if r['image_id'] in self.targets
                 and r['decision']=='CLEAR_FOR_EXPLORATION'}
        self._records={self._key(r):r for r in plan['samples'] if self._key(r) in allowed}
        need(set(self._records)==allowed and len(allowed)==len(self.targets)
             and {k[0] for k in allowed}==set(self.targets),'Fixed historical Val18 scope')
        self._allowed=allowed
        self.entries=[]
        self.samples={}
        for rid in d5.VAL:
            row=next(r for r in self._records.values() if r['image_id']==rid)
            need(row['split']=='val' and row['validation_fold']==0,'Historical Val fold')
            self._read(row)
            item={k:row[k] for k in ('image_id','oam_id','crop_xywh')}
            self.entries.append(item)
            self.samples[rid]=dict(item,split='val')


def relative(name):
    need(isinstance(name,str) and not re.search(r'[\\:<>"|?*\x00-\x1f]',name)
         and all(p not in ('','.','..') and not p.endswith((' ','.'))
                 and not re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])',p.split('.')[0])
                 for p in name.split('/')),
         'Unsafe bundle member')
    return name


def limits(schema):
    need(schema in (SCHEMA,D7_SCHEMA),'Bundle schema')
    return (D7_MEMBERS,D7_LIMIT) if schema==D7_SCHEMA else (MEMBERS,LIMIT)


def generation_files(path,pin,schema,resolve,add):
    """Visit exactly the immutable products and controls bound to the outer manifest."""
    doc=pinned(path,pin)
    add(path)
    roster=doc['roster']
    d7=schema==D7_SCHEMA
    add(resolve(roster,'roster') if d7 else safe_path(path.parent,roster['path']))
    if 'parent' in doc:
        ref=doc['parent']
        generation_files(resolve(ref,'aggregate'),ref['sha256'],SCHEMA,resolve,add)
    for ref in doc['shards']:
        folder=resolve(ref,'shard')
        manifest=safe_path(folder,'manifest.json')
        shard=pinned(manifest,ref['sha256'])
        add(manifest)
        add(safe_path(folder,'plan.json'))
        for row in shard['source_receipts']:
            key=row['source_key']
            need(digest(key),'Bundle source key')
            add(safe_path(folder,f'commits/{key}.json'))
            for name in ('source.json','rgb.tif','canopy_fraction.tif','canopy_mask.tif'):
                add(safe_path(folder,f'sources/{key}/{name}'))


def read_bundle(root):
    root=plain(Path(root))
    control=safe_path(root,'bundle.json')
    need(control.stat().st_size<=CONTROL_LIMIT,'Bundle control size')
    spec=strict_json(control.read_bytes())
    members,byte_limit=limits(spec['schema'])
    d7=spec['schema']==D7_SCHEMA
    need(spec['a5_sha256']==A5_SHA and spec['initializer_sha256']==d5.INITIALIZER
         and spec['satlas']=='0.3.1' and re.fullmatch('[0-9a-f]{40}',spec['commit']),'Bundle identity')
    expected=spec['files']
    need(len(expected)+1<=members and all(type(i['size']) is int and i['size']>=0 for i in expected.values())
         and sum(i['size'] for i in expected.values())+control.stat().st_size<=byte_limit,'Bundle capacity')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    need(actual==set(expected)|{'bundle.json'},'Bundle inventory')
    for name,info in expected.items():
        path=safe_path(root,relative(name))
        need(path.stat().st_size==info['size'] and sha(path)==info['sha256'],'Bundle product SHA')
    used=set()
    def resolve(ref,kind):
        key=identifier([ref['path'],ref['sha256'],kind])
        used.add(key)
        return plain(root/relative(spec['relocations'][key]))

    manifest=safe_path(root,'d7/manifest.json' if d7 else 'a5/manifest.json')
    if d7:
        need(spec['d7_sha256']==D7_SHA and spec['d7_roster_sha256']==D7_ROSTER_SHA,'Pinned D7 bundle identity')
        data=D7Data(manifest,D7_SHA,resolve=resolve)
    else:
        data=D6Shards(manifest,A5_SHA,resolve=resolve)
    val=HistoricalVal(root/'historical')
    needs_roles(data,spec['schema'])
    if d7:
        selected=set()
        generation_files(manifest,D7_SHA,D7_SCHEMA,resolve,lambda p:selected.add(p.relative_to(root).as_posix()))
        historical=[*V5_PINS,*(pin['path'] for r in val._records.values() for pin in r['products'].values())]
        historical_count=len(V5_PINS)+3*len(d5.VAL)
        need(len(historical)==len(set(historical))==historical_count
             and sum(n.endswith('.tif') for n in selected)==3*len(data.samples)
             and selected|{'historical/'+n for n in historical}==set(expected)
             and used==set(spec['relocations']),'D7 portable scope')
    return spec,data,val


def needs_roles(data,schema=SCHEMA):
    if schema==D7_SCHEMA:
        train=[row for row in data.samples.values() if row['split']=='train']
        need(data.complete and data.identity['dataset_id']==D7_ID and len(data.samples)==D7_TRAIN+D7_FRESH
             and len(train)==D7_TRAIN and len({row['oam_id'] for row in train})==D7_GROUPS
             and sum(r['split']=='val' for r in data.samples.values())==D7_FRESH,'Fixed D7 scope')
        return
    need(data.complete and data.identity['dataset_id']==A5_ID
         and len(data.samples)==200
         and sum(row['split']=='train' for row in data.samples.values())==175,'Fixed A5 scope')


def pack(a5, v5, archive, commit, *, d7=None):
    started=perf_counter()
    need(re.fullmatch('[0-9a-f]{40}',commit),'Pinned code commit required')
    need((a5 is None)!=(d7 is None),'Select exactly one dataset')
    archive=plain(archive)
    v5=plain(v5)
    files, relocations={},{}
    def add(name,path):
        name=relative(name)
        path=plain(path)
        need(name not in files and not archive.is_relative_to(path.parent),'Bundle destination overlap')
        files[name]=path

    def aggregate(path,pin,folder):
        doc=pinned(path,pin)
        add(folder+'/manifest.json',path)
        ref=doc['roster']
        add(folder+'/'+relative(ref['path']),safe_path(path.parent,ref['path']))
        if 'parent' in doc:
            r=doc['parent']
            target='parent/'+r['sha256']+'/manifest.json'
            relocations[identifier([r['path'],r['sha256'],'aggregate'])]=target
            aggregate(plain(Path(r['path'])),r['sha256'],target.rsplit('/',1)[0])
        for r in doc['shards']:
            root=plain(Path(r['path']))
            target='shards/'+r['sha256']
            relocations[identifier([r['path'],r['sha256'],'shard'])]=target
            for f in root.rglob('*'):
                if f.is_file():
                    add(target+'/'+f.relative_to(root).as_posix(),f)
    schema=SCHEMA
    if d7 is None:
        a5=plain(a5)
        needs_roles(D6Shards(a5,A5_SHA))
        aggregate(a5,A5_SHA,'a5')
    else:
        schema=D7_SCHEMA
        d7=plain(d7)
        doc=pinned(d7,D7_SHA)
        need(doc['complete'] is True and doc['generation_id']==D7_ID
             and doc['roster']['sha256']==D7_ROSTER_SHA and doc['parent']['sha256']==A5_SHA,
             'Pinned D7 aggregate')
        mappings={d7:'d7/manifest.json'}
        def resolve(ref,kind):
            src=plain(Path(ref['path']))
            folder={'aggregate':'parent','roster':'roster','shard':'shards'}[kind]
            target=folder+'/'+ref['sha256']+{'aggregate':'/manifest.json','roster':'.json','shard':''}[kind]
            need(digest(ref['sha256']) and mappings.setdefault(src,target)==target,'D7 relocation')
            relocations[identifier([ref['path'],ref['sha256'],kind])]=target
            return src
        def select(path):
            if path in mappings:
                target=mappings[path]
            else:
                base=next(p for p in path.parents if p in mappings)
                root=mappings[base]
                # An aggregate roster lives beside its unchanged D6 manifest.
                target=root+'/'+path.relative_to(base).as_posix()
            add(target,path)
        # Map the sibling rosters as well as the referenced manifests and shard roots.
        def mapped(ref,kind):
            src=resolve(ref,kind)
            if kind=='aggregate':
                roster=pinned(src,ref['sha256'])['roster']
                name=relative(roster['path'])
                mappings[safe_path(src.parent,name)]=mappings[src].rsplit('/',1)[0]+'/'+name
            return src
        generation_files(d7,D7_SHA,schema,mapped,select)
    plan=pinned(safe_path(v5/'dataset-v5','crop_plan.json'),d5.PLAN)
    review=pinned(safe_path(v5,'research_review.json'),d5.REVIEW)
    def key(row):
        return row['image_id'],*row['crop_xywh']
    allow={key(r) for r in review['samples'] if r['image_id'] in d5.VAL
           and r['decision']=='CLEAR_FOR_EXPLORATION'}
    for name in V5_PINS:
        add('historical/'+name,safe_path(v5/'dataset-v5' if name=='crop_plan.json' else v5,name))
    for row in plan['samples']:
        if key(row) in allow:
            for pin in row['products'].values():
                add('historical/'+pin['path'],safe_path(v5/'dataset-v5',pin['path']))
    members,byte_limit=limits(schema)
    need(len(files)+1<=members and sum(p.stat().st_size for p in files.values())<=byte_limit,'Bundle capacity')
    spec=dict(schema=schema,commit=commit,a5_sha256=A5_SHA,initializer_sha256=d5.INITIALIZER,
              satlas='0.3.1',relocations=relocations,
              files={n:dict(size=p.stat().st_size,sha256=sha(p)) for n,p in files.items()})
    if d7 is not None:
        spec.update(d7_sha256=D7_SHA,d7_roster_sha256=D7_ROSTER_SHA)
    encoded=canonical(spec)
    payload=sum(item['size'] for item in spec['files'].values())
    need(len(encoded)<=CONTROL_LIMIT and payload+len(encoded)<=byte_limit,'Bundle capacity')
    with archive.open('xb') as dst, ZipFile(dst,'w') as zipped:
        for name,data in [('bundle.json',encoded),*((n,p) for n,p in sorted(files.items()))]:
            info=ZipInfo(name)
            info.compress_type=ZIP_DEFLATED
            with zipped.open(info,'w') as member:
                if isinstance(data,bytes):
                    member.write(data)
                else:
                    with data.open('rb') as stream:
                        shutil.copyfileobj(stream,member)
    return dict(archive_sha256=sha(archive),bundle_sha256=identifier(spec),archive_bytes=archive.stat().st_size,
                payload_bytes=payload,files=len(files),members=len(files)+1,
                extracted_bytes=payload+len(encoded),pack_seconds=perf_counter()-started)


def unpack(archive,pin,output):
    started=perf_counter()
    need(digest(pin) and sha(plain(archive))==pin,'Archive SHA')
    output=plain(output)
    with ZipFile(archive) as zipped:
        entries=zipped.infolist()
        names=[relative(e.filename).casefold() for e in entries]
        need(len(entries)<=D7_MEMBERS and len(names)==len(set(names))
             and all(not e.is_dir() and stat.S_IFMT(e.external_attr>>16) in (0,stat.S_IFREG)
                     for e in entries),'Unsafe archive inventory')
        dirs={}
        for e in entries:
            parts=e.filename.split('/')
            for i in range(1,len(parts)):
                part='/'.join(parts[:i])
                folded=part.casefold()
                need(dirs.setdefault(folded,part)==part,'Unsafe archive directory case collision')
        need(not (dirs.keys() & set(names)) and 'bundle.json' in zipped.namelist(),'Unsafe archive inventory')
        control=zipped.getinfo('bundle.json')
        need(control.file_size<=CONTROL_LIMIT,'Bundle control size')
        spec=strict_json(zipped.read(control))
        members,byte_limit=limits(spec['schema'])
        extracted=sum(e.file_size for e in entries)
        need(len(entries)<=members and extracted<=byte_limit,'Unsafe archive capacity')
        need({e.filename:e.file_size for e in entries if e!=control}==
             {n:i['size'] for n,i in spec['files'].items()},'Unsafe archive inventory')
        output.mkdir()
        for entry in entries:
            path=output/entry.filename
            path.parent.mkdir(parents=True,exist_ok=True)
            with zipped.open(entry) as src,path.open('xb') as dst:
                shutil.copyfileobj(src,dst)
    extracted_at=perf_counter()
    spec,data,val=read_bundle(output)
    return dict(commit=spec['commit'],bundle_sha256=sha(output/'bundle.json'),
                train=sum(row['split']=='train' for row in data.samples.values()),
                val=sum(row['split']=='val' for row in data.samples.values()),historical_val=len(val.entries),identity=data.identity,
                members=len(entries),extracted_bytes=extracted,unpack_seconds=extracted_at-started,
                reader_seconds=perf_counter()-extracted_at)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('pack')
    group=p.add_mutually_exclusive_group(required=True)
    for key in ('a5','d7'):
        group.add_argument('--'+key,type=Path)
    for key in ('v5','archive'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--commit',required=True)
    p=sub.add_parser('unpack')
    for key in ('archive','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--sha256',required=True)
    args=ap.parse_args()
    result=(pack(args.a5,args.v5,args.archive,args.commit,d7=args.d7) if args.action=='pack'
            else unpack(args.archive,args.sha256,args.output))
    print(canonical(result).decode(),end='')


if __name__=='__main__':
    main()
