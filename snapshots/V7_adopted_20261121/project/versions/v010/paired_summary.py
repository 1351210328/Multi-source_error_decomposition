"""Per-installation paired risk-minus-old gains and frame differences for the unknown position term."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);a=p.parse_args()
    rows=[r for f in sorted(a.folder.glob('phys*.json')) for r in json.loads(f.read_bytes())]
    if len(rows)!=1600:raise ValueError('Expected a complete 1600 forward comparison')
    key=lambda r:(r['sid'],r['seed'],r['frame'],r['n'],r['profile'],r['mode'])
    raw={key(r):r['parts']['unknown'] for r in rows}
    sids=sorted({r['sid'] for r in rows});seeds=sorted({r['seed'] for r in rows})
    rng=np.random.default_rng(20261118);boot=rng.integers(0,len(sids),size=(5000,len(sids)))
    table=[]
    for n in (16,64):
      for profile in ('full','orientation_hidden'):
        contrasts=[(frame,mode,frame,'old') for frame in ('scene','actual_base') for mode in ('disable_mix','isotropic','risk')]
        contrasts += [('actual_base',mode,'scene',mode) for mode in ('old','isotropic','risk')]
        for f1,m1,f0,m0 in contrasts:
            dif=np.array([np.mean([raw[(s,j,f1,n,profile,m1)]-raw[(s,j,f0,n,profile,m0)] for j in seeds]) for s in sids])
            lo,hi=np.quantile(dif[boot].mean(1),[.025,.975]);table.append(dict(n=n,profile=profile,frame=f1,mode=m1,reference_frame=f0,reference_mode=m0,
                 mean_mm=dif.mean(),ci95_low_mm=lo,ci95_high_mm=hi,negative_scenes=int((dif<0).sum())))
    with (a.folder/'paired_unknown.csv').open('w',newline='') as s:
        w=csv.DictWriter(s,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
if __name__=='__main__':main()

