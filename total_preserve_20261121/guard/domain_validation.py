"""Independently tie the replayed fold inventory to already-published score files."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent;R=H.parents[1]/'rebuild_v7_20261121'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    audit=read(H/'domain_audit.json')
    assert audit['hashes']['total_preserve_20261121/guard/domains.csv']==sha(H/'domains.csv')
    with (H/'domains.csv').open() as f:rows=list(csv.DictReader(f))
    by=defaultdict(list);closest={}
    for row in rows:
        f=row['family'];key=(f,row['scene'],int(row['budget']),row['profile'],row['variant'])
        by[key].append(row)
        margin=max(float(row['median_rad'])/(np.pi/3),float(row['p90_rad'])/(2*np.pi/3))
        if f not in closest or closest[f]['max_ratio_of_actual_to_cutoff']>margin:
            closest[f]=dict(scene=row['scene'],profile=row['profile'],budget=int(row['budget']),
                            fold=int(row['fold']),max_ratio_of_actual_to_cutoff=margin,
                            median_rad=float(row['median_rad']),p90_rad=float(row['p90_rad']))
    ext=read(R/'external_m800/scores.json')
    orig={(x['scene_id'],x['support_records']):x for x in ext['raw_cells']}
    pfields=read(R/'studies/panel_design.json')
    checked=defaultdict(int);cached={}
    for (fam,sid,b,profile,kind),rr in by.items():
        assert len(rr)==2 and sorted(r['fold'] for r in rr)==['0','1']
        n=sum(int(r['queries']) for r in rr);cache=(fam,sid)
        if fam=='external':
            e=orig[sid,b];assert e['queries']==n
            for r in rr:
                fold=e['folds'][int(r['fold'])]
                assert int(r['queries'])==fold['queries']
                assert r['support_ids_sha256']==fold['support_record_ids_sha256']
                assert r['query_ids_sha256']==fold['query_record_ids_sha256']
        elif fam=='intervention':
            if cache not in cached:
                with np.load(R/'studies/cells'/(sid+'.npz')) as z:cached[cache]=z['n']
            assert n==int(cached[cache][pfields['budgets'].index(b),pfields['profiles'].index(profile)])
        else:
            if cache not in cached:
                with np.load(R/'training/evaluation'/fam/'scenes'/(sid+'.npz')) as z:
                    cached[cache]=(int(z['n']),str(z['profile']),str(z['model']),set(map(int,z['budgets'])))
            count,old_profile,model,budgets=cached[cache]
            assert n==count and profile==old_profile and rr[0]['model']==model and b in budgets
        checked[fam]+=len(rr)
    assert dict(checked)==audit['episodes'] and all(x['max_ratio_of_actual_to_cutoff']>1 for x in closest.values())
    result={'status':'verified','domain_sha256':sha(H/'domain_audit.json'),'episodes_reconciled':dict(checked),
            'closest_support_episode':closest,'external_fold_support_and_query_hashes_verified':checked['external'],
            'note':'An episode activates only when both distances divided by their cutoffs are <=1.'}
    (H/'domain_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(dict(checked), min(x['max_ratio_of_actual_to_cutoff'] for x in closest.values()))
if __name__=='__main__':main()

