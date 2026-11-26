"""Compare already published same-support baselines, independent of new optimization."""
import csv,json
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parents[1];E=P/'experiments/source_refinement_v3/external'
groups={}
def add(arm,n,kind,meth,value):
    groups.setdefault((arm,n),{}).setdefault(kind,{})[meth]=value
for row in json.loads((H/'references.json').read_bytes()):
    for k,x in row['methods'].items():
        kind='comparator' if k in ('gtpn_single','gtpn_ensemble','strong_physical') else 'project'
        add(row['arm'],row['n'],kind,k,x)
for p in ('paired_pose_intervals.csv','paired_GTPN64.csv'):
    for r in csv.DictReader((E/p).open()):
        if r['mode']=='local_known' and r['metric']=='group_balanced_XYZ_MAE':
            kind='project' if r['reference'] in ('candidate','parent','v012_standard','reference_839') else 'comparator'
            add('W'+r['workspace'],int(r['support']),kind,r['reference'],float(r['reference_mm']))
records=[];long=[]
for (arm,n),cats in groups.items():
    entry={'site':arm,'budget':n}
    pool={}
    for cat,methods in cats.items():
        k=min(methods,key=methods.get)
        entry[cat]=k;entry[cat+'_mae_mm']=methods[k]
        for k,v in methods.items():
            pool[cat+'/'+k]=v
            long.append(dict(site=arm,budget=n,category=cat,method=k,mae_mm=v))
    best=min(pool,key=pool.get);entry['combined']=best;entry['combined_mae_mm']=pool[best]
    records.append(entry)
for f,d in [('historical_envelope.csv',records),('historical_methods.csv',long)]:
    with (H/f).open('w',newline='') as o:
        wr=csv.DictWriter(o,fieldnames=d[0]);wr.writeheader();wr.writerows(d)

