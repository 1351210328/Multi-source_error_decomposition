"""Candidate-independent replay. Record reference consistency, original row ID hashes and expected coverage."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import csv,json,time
from geometry_cases import *
from total_preserve_20261121.consistency import deviations

FIELDS=('family','model','scene','budget','fold','profile','variant','queries','support_ids_sha256','query_ids_sha256','support_reference_max_mm','query_reference_max_mm')
KEYS=FIELDS[:10]
def one(spec):
    fam,r=spec;sid=r['scene_id'];out=[]
    for b,fi,s,q,p,v,pack,y in episodes(fam,r):
        ds,dq=deviations(pack['support'],pack['query'],pack['reach'])
        out.append((fam,r['model'],sid,b,fi,p,v,len(q),ah(s),ah(q),np.abs(ds).max(),np.abs(dq).max()))
    return out
def main():
    set_up();tasks=specs();start=time.monotonic()
    rows=Counter();hits=Counter();qns=Counter();maxs=Counter();maxq=Counter()
    src=OLD/'domains.csv';target=H/'reference_episodes.csv';tmp=target.with_suffix('.csv.tmp')
    oldcells={'local_native':OLD/'envelope_intervention/cells','local_native_confirm':OLD/'envelope_max_confirmation/cells'}
    with tmp.open('w',newline='') as outf,src.open(newline='') as inf,ProcessPoolExecutor(14,initializer=set_up) as pool:
        rr=csv.DictReader(inf);w=csv.writer(outf);w.writerow(FIELDS)
        for i,case in enumerate(pool.map(one,tasks,chunksize=1),1):
            fam,model,sid=case[0][:3]
            if fam in BANKS:
                with np.load(oldcells[fam]/f'{sid}.npz',allow_pickle=False) as t:known=json.loads(str(t['folds']))
            for line in case:
                if fam in BANKS:
                    ids=known[f'{line[3]}_{line[4]}']
                    assert ids==[line[8],line[9],line[7]],(fam,sid,line[3:5],ids)
                else:
                    old=next(rr)
                    assert list(map(str,line[:10]))==[old[k] for k in KEYS]
                rows[fam]+=1;qns[fam]+=line[7];hits[fam]+=int(line[10]>0)
                maxs[fam]=max(maxs[fam],line[10]);maxq[fam]=max(maxq[fam],line[11])
                w.writerow(line)
            if i%200==0 or i==len(tasks):print(i,len(tasks),dict(hits),flush=True)
        assert next(rr,None) is None
    assert sum(rows.values())==56880 and all(rows[bank]==5760 for bank in BANKS)
    assert sum(qns.values())==56984850,qns
    tmp.replace(target)
    files=[src,OLD/'domain_validation.json',Path(__file__),H/'geometry_cases.py',D/'consistency.py',R/'training/bridge.py',R/'studies/variants.py',target]
    for bank in BANKS:files.extend([D/bank/'effective_plan.jsonl',D/bank/'VERIFIED.json',D/bank/'COMPLETE.json'])
    result={'status':'verified','seconds':time.monotonic()-start,'scope':'registered original nominal-input episodes; local source switches rebuilt from native coalition states with the original noise draws','eps':dict(rows),'query_exposures':dict(qns),'nonzero_support_reference_residual_episodes':dict(hits),'max_support_reference_residual_mm':dict(maxs),'max_query_reference_residual_mm':dict(maxq),'residual':'max absolute nominal discrepancy after removing the fitted common offset / tool and a five-parts-per-million reach dead zone; this is diagnostic, not the candidate decision','files':{str(p.relative_to(P)):sha(p) for p in files}}
    (H/'reference_inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)
if __name__=='__main__':main()

