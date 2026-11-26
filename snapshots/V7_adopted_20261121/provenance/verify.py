from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse,json,os
S=Path(__file__).resolve().parents[1];P=S/'project'
def digest(p):
    a=sha256()
    with p.open('rb') as f:
        while part:=f.read(2**20):a.update(part)
    return a.hexdigest()
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--with-origin',action='store_true');args=cli.parse_args()
    O=Path((S/'provenance/original_project_path.txt').read_text().strip())
    outpath=S/'provenance/artifacts.sha256.jsonl'
    nfiles=0;nbytes=0;scene_count=0;split_counts=Counter();split_rows=Counter();models=set();critical={}
    ds=P/'experiments/world_sources_v4/data'
    manifest=ds/'world_manifest.jsonl';assert digest(manifest)==(ds/'world_manifest.sha256').read_text().strip()
    for r in map(json.loads,manifest.read_text().splitlines()):
        gid=r['physical_id'];folder=ds/'physical'/r['collection']
        for group,name,ext in [('data','raw','csv'),('scenes','scenes','json'),('fast_cache','cache_npz','npz'),('fast_cache','fast_cache','json'),('receipts','physical_receipt','json')]:
            key=(folder/group/(gid+'.'+ext)).relative_to(S).as_posix()
            if key in critical:raise ValueError('Duplicate path '+key)
            critical[key]=r['digests'][name]
        if r['collection']=='standard':
            scene_count+=1;models.add(r['robot_model']);split_counts[r['role']]+=1;split_rows[r['role']]+=r['rows']
    assert (scene_count,len(models),sum(split_rows.values()))==(4300,43,8599705)
    for d,r in json.loads((ds/'world_validation.json').read_bytes())['datasets'].items():
        for key,signature in r['geometry_sha256'].items():
            critical[(ds/'physical'/d/key).relative_to(S).as_posix()]=signature
    v=P/'experiments/marginal_hits_v7';entry=json.loads((P/'manifests/active_world_model.json').read_bytes())
    assert entry['release']=='experiments/marginal_hits_v7/release.json' and digest(P/entry['release'])==entry['release_sha256']
    lock=json.loads((v/'bounded_field/release/lock.json').read_bytes())
    critical[(v/'bounded_field/release/best.pt').relative_to(S).as_posix()]=lock['checkpoint_sha256']
    for p,h in lock['files'].items():critical[(v/'bounded_field/release/code'/p).relative_to(S).as_posix()]=h
    critical.update(json.loads((S/'provenance/assets_sha256.json').read_bytes()))
    def compute(p):
        if p.is_symlink() or not p.is_file():raise ValueError(str(p))
        rel=p.relative_to(S);key=rel.as_posix();signature=digest(p)
        if key in critical and critical[key]!=signature:raise ValueError('Integrity mismatch '+key)
        if args.with_origin:
            if rel.parts[0]=='project':src=O/rel.relative_to('project')
            elif rel.parts[0]=='isaac-sim-assets':src=O.parent/rel
            else:src=O.parent/rel.relative_to('runtime')
            if p.samefile(src) or digest(src)!=signature:raise ValueError('Not an independent copy: '+key)
        return key,p.stat().st_size,signature
    files=sorted(p for r in [P,S/'isaac-sim-assets',S/'runtime'] for p in r.rglob('*') if p.is_file() or p.is_symlink())
    keys=set()
    if args.with_origin:
        fout=outpath.with_suffix('.tmp').open('w')
    else:
        exp={x['path']:(x['bytes'],x['sha256']) for x in map(json.loads,outpath.read_text().splitlines())}
    with ThreadPoolExecutor(6) as pool:
        for key,size,sig in pool.map(compute,files):
            nfiles+=1;nbytes+=size;keys.add(key)
            if args.with_origin:fout.write(json.dumps(dict(path=key,bytes=size,sha256=sig),ensure_ascii=False,separators=(',',':'))+'\n')
            elif exp[key]!=(size,sig):raise ValueError(key)
            if nfiles%20000==0:print(nfiles,nbytes,flush=True)
    if not set(critical)<=keys:raise ValueError('Missing frozen paths '+str(list(set(critical)-keys)[:5]))
    if args.with_origin:fout.close();outpath.with_suffix('.tmp').replace(outpath)
    elif set(exp)!=keys:raise ValueError('File inventory mismatch')
    doc={'all_files':nfiles,'bytes':nbytes,'origin_verified':args.with_origin,'source_independent_inodes':args.with_origin,'frozen_hashes_checked':len(critical),'standard_installations':scene_count,'models':len(models),'splits':dict(split_counts),'rows':dict(split_rows),'primary_weights_sha256':lock['checkpoint_sha256'],'artifact_manifest_sha256':digest(outpath)}
    count_project=sum(k.startswith('project/') for k in keys)
    plan=(S/'provenance/project_size.txt').read_text()
    import re
    expected_files=int(re.search(r'reg: ([0-9,]+)',plan).group(1).replace(',',''))
    if count_project!=expected_files:raise ValueError(('Archive scope file count differs',count_project,expected_files))
    doc.update(project_files=count_project,internal_deduplication=json.loads((S/'provenance/internal_deduplication.json').read_bytes()))
    if args.with_origin:(S/'provenance/verification.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(doc,flush=True)
if __name__=='__main__':main()
