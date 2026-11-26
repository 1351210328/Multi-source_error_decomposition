"""Verify matching support/query identities and quantify between-model paired differences."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from summarize import metrics,table

def load(path):
    all_rows={}
    for p in path.glob('phys_*.s*.json'):
        obj=json.loads(p.read_bytes())
        for r in obj['rows']:
            key=(obj['scene'],obj['seed'],r['budget'],r['per_pose'],r['intervention'])
            if key in all_rows:raise ValueError('Duplicate scenario')
            all_rows[key]=r
    return all_rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('first',type=Path);ap.add_argument('second',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args()
    aa,bb=load(args.first),load(args.second)
    if aa.keys()!=bb.keys():raise ValueError('Task identities differ')
    settings={}
    for key,a in aa.items():
        b=bb[key]
        for prop in ('support_sha256','query_sha256','mass_record_counts','exposed_group'):
            if a[prop]!=b[prop]:raise ValueError(f'Unpaired {prop}: {key}')
        ma,mb=metrics(a),metrics(b)
        sig=key[2:]
        settings.setdefault(sig,{}).setdefault(key[0],[]).append({k:mb[k]-ma[k] for k in ma})
    rs=[]
    rng=np.random.default_rng(20261118)
    num=len({r[0] for r in aa})
    idx=rng.integers(0,num,size=(3000,num))
    for (budget,ratio,mode),by_scene in sorted(settings.items()):
        columns=list(next(iter(by_scene.values()))[0])
        x=np.array([[np.mean([r[k] for r in rows]) for k in columns] for _,rows in sorted(by_scene.items())])
        lo,hi=np.quantile(x[idx].mean(1),[.025,.975],axis=0)
        for j,c in enumerate(columns):
            rs.append(dict(budget=budget,per_pose=ratio,intervention=mode,metric=c,
                   v008_minus_v006=float(x[:,j].mean()),ci95_low=lo[j],ci95_high=hi[j]))
    args.output.mkdir(exist_ok=True,parents=True)
    table(args.output/'paired_models.csv',rs)
    d={'first':str(args.first),'second':str(args.second),'matched_tasks':len(aa),'unique_scenes':num,'support_and_query_hashes_matched':True,
       'exposure_and_load_counts_matched':True,'bootstrap_unit':'physical scene, retaining all five seeds'}
    (args.output/'paired_design.json').write_text(json.dumps(d,indent=2)+'\n')
    print(d)
if __name__=='__main__':main()

