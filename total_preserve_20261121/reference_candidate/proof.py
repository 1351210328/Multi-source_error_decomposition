"""Enumerate the actual support/query geometry for every original and local evaluation budget."""
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from total_preserve_20261121.guard import domain_audit as da
from total_preserve_20261121.consistency import deviations
from rebuild_v7_20261121.training.bridge import make_scene,subsets,stable,BUDGETS
H=Path(__file__).resolve().parent
P=H.parents[1]
def read(p):return json.loads(p.read_bytes())
def local(rec):
    g=P/'total_preserve_20261121/local_native';sid=rec['scene_id']
    with np.load(g/'arrays'/(sid+'.npz')) as z:return make_scene(z,read(g/'scenes'/(sid+'.json')),read(g/'models'/(rec['model']+'.json')))
def one(ar):
    fam,rec=ar;sid=rec['scene_id']
    if fam.startswith('local'):
        sc=local(rec);mult=6;seed=stable(sid,'local-native-evaluation')
    else:
        g=da.R/'external_m800/generated' if fam=='external' else da.R/'generation'
        with np.load(g/'arrays'/(sid+'.npz')) as z:sc=make_scene(z,read(g/'scenes'/(sid+'.json')),read(g/'models'/(rec['model']+'.json')))
        mult=24 if fam=='intervention' else 1
        seed=da.run_panel.seed(sid,'folds') if fam=='intervention' else stable(sid,'evaluation')
    geom=sc['geom'];pose=sc['pose'];records=[]
    for b in BUDGETS:
        for f,(s,q) in enumerate(subsets(sc,b,seed)):
            def extract(ix):return {k:geom[k][pose[ix]] for k in ('p','fr','origins')}
            ds,unused=deviations(extract(s),extract(q),geom['reach'])
            records.append([fam,sid,b,f,len(q),float(np.max(np.abs(ds))),mult])
    return records
def main():
    torch.set_num_threads(1)
    cases=list(da.spec_list())
    cases += [('local_'+r['role'],r) for r in (json.loads(l) for l in (P/'total_preserve_20261121/local_native/plan.jsonl').read_text().splitlines())]
    by=defaultdict(lambda:Counter());max0=defaultdict(float)
    import csv,hashlib
    ledger=H/'original_cases.csv'
    with ledger.open('w',newline='') as fp, ProcessPoolExecutor(16) as executor:
        writer=csv.writer(fp);writer.writerow(('family','scene','budget','fold','queries','max_post_deadband_discrepancy_mm','replicated_conditions'))
        for result in executor.map(one,cases):
            for row in result:
                fam,sid,b,f,n,peak,mult=row
                writer.writerow(row)
                by[fam]['geometry_folds']+=1;by[fam]['public_episodes']+=mult;by[fam]['queries']+=mult*n
                by[fam]['episodes_with_nonzero_gate_input']+=mult*int(peak>0);max0[fam]=max(max0[fam],peak)
    d=dict(unmodified_geometry={'summary':by,'max_mm':max0},ledger_sha=hashlib.sha256(ledger.read_bytes()).hexdigest(),note='Source toggles and field replacement do not change nominal TCP, flange orientation or joint origins. Support-fold geometry is common across the four profiles and six variants. Where the deadbanded support discrepancy is exactly zero the release returns the original prediction object.')
    (H/'original_proof.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()

