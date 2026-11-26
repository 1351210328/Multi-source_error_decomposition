"""Aggregate paired interventions by physical installation, with a seed average within installation."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np

SOURCES=('installation','joint','payload','unknown')
INFO=('hidden','known_mass','known_joints','both')

def metrics(r):
    m=r['metrics']
    z=dict(total_mm=m['position_vector_rmse_mm'],rotation_deg=m['orientation_geodesic_rmse_deg'],
           cancellation_mm=m['cancelling_position_error_mm'],rank=r['physical_rank'],free=r['free_parameters'],
           nullity=r['nullity'],rank_fraction=r['physical_rank']/r['free_parameters'])
    for s in SOURCES:
        z[s+'_mm']=m['sources'][s]['error_position_rmse_mm']
        z[s+'_deg']=m['sources'][s]['error_rotvec_rmse_deg']
    comp=m['completion']
    count=sum(v['count'] for v in comp.values())
    imputed=sum(v['estimated'] for v in comp.values())
    z['remaining_hidden']=count
    z['imputed']=imputed
    z['completion_coverage']=imputed/count
    for k,v in comp.items():
        if v['numeric_unresolved']:raise ValueError('unresolved slots carried a numeric estimate')
        z['coverage_'+k]=v['estimated']/v['count']
    return z

def table(path,rows):
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    args=ap.parse_args()
    d=args.directory
    done=json.loads((d/'finished.json').read_bytes())
    design=json.loads((d/'design.json').read_bytes())
    cells=defaultdict(dict)
    for path in sorted(d.glob('phys_*.s*.json')):
        data=json.loads(path.read_bytes())
        for r in data['rows']:
            key=(r['budget'],r['per_pose'],r['intervention'])
            cells[key][data['scene'],data['seed']]=metrics(r)
    expected=set((s,seed) for s in design['scenes'] for seed in design['seeds'])
    if len(cells)!=48 or any(set(v)!=expected for v in cells.values()):raise ValueError('Incomplete paired design')
    order=sorted(expected)
    first=next(iter(next(iter(cells.values())).values()))
    columns=list(first)
    arrays={k:np.array([[v[s][c] for c in columns] for s in order],dtype=float).reshape(len(design['scenes']),len(design['seeds']),len(columns)) for k,v in cells.items()}
    summaries=[dict(budget=k[0],per_pose=k[1],unique_poses=k[0]//k[1],intervention=k[2],**dict(zip(columns,a.mean(axis=(0,1))))) for k,a in sorted(arrays.items())]
    table(d/'summary.csv',summaries)
    rng=np.random.default_rng(20261118)
    indices=rng.integers(0,len(design['scenes']),size=(3000,len(design['scenes'])))
    pairs=[]
    def compare(a,b,contrast):
        diff=(arrays[a]-arrays[b]).mean(1)
        avg=diff.mean(0)
        ci=np.quantile(diff[indices].mean(1),[.025,.975],axis=0)
        for i,col in enumerate(columns):
            pairs.append(dict(budget=a[0],per_pose=a[1],intervention=a[2],contrast=contrast,metric=col,
                 mean_difference=avg[i],ci95_low=ci[0,i],ci95_high=ci[1,i],positive_scenes=int((diff[:,i]>0).sum())))
    for budget in (8,16,32,64):
        for ratio in (1,2,4):
            for mode in INFO[1:]:compare((budget,ratio,mode),(budget,ratio,'hidden'),mode+' - hidden')
        for mode in INFO:
            for ratio in (2,4):compare((budget,ratio,mode),(budget,1,mode),f'{ratio} loads per pose - 1 load per pose')
    table(d/'paired_contrasts.csv',pairs)
    out={'cells':done['cells'],'scenes':len(design['scenes']),'seeds':len(design['seeds']),
       'estimator':'equal mean across seed-level vector RMSE and physical-scene means',
       'paired_intervals':'3000 percentile bootstrap resamples of physical scenes, preserving every seed and condition within each scene',
       'unit_coverage':'hidden scalar fields plus one slot per complete orientation quaternion; local physical tangent only'}
    (d/'aggregation.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()

