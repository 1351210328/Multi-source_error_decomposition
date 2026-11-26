"""Stage-level selection strictly from locked development summaries."""
import json
from pathlib import Path
import argparse
import hashlib
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STAGE=HERE.parent
MODELS=STAGE/'model'
V4=ROOT/'experiments/world_sources_v4/model'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--extra',type=Path,nargs='+',required=True)
    a=ap.parse_args()
    source=MODELS/'development_selection.json';d=read(source)
    pos_path=MODELS/'position_only_selection.json';pos=read(pos_path)
    entries={}
    def register(name,metrics,checkpoint,code,source):
        entries[name]=dict(domain_joint=metrics['domain_joint'],source_hits=metrics['source_individual_hits'],
                           vector_rmse=metrics['vector_rmse'],joint_xyz=metrics['joint_all_3d'],
                           checkpoint=str(checkpoint.resolve()),code=str(code.resolve()),source=str(source.resolve()),
                           source_sha=sha(source),checkpoint_sha=sha(checkpoint))
    for k in ('v4','refinement_off'):
        ck=V4/'best.pt'
        if k=='refinement_off':
            ck=HERE/'off.pt'
            if not ck.exists():
                t=torch.load(MODELS/'best.pt',weights_only=True,map_location='cpu')
                t['state_dict']['fixed_mode']=torch.tensor(1,dtype=torch.long)
                t['fixed_threshold_refinement']={'name':'refinement_off'}
                torch.save(t,ck)
        register(k,d['methods'][k],ck,(V4 if k=='v4' else MODELS)/'code',source)
    for k in {d['chosen'],d['exploratory']}-{'v4','refinement_off'}:
        register(k,d['methods'][k],MODELS/'candidates'/(k+'.pt'),MODELS/'code',source)
    k=pos['frozen'];register(k,pos['methods'][k],MODELS/'candidates'/(k+'.pt'),MODELS/'code',pos_path)
    for f in a.extra:
        r=read(f)
        register(r['name'],r['metrics'],Path(r['checkpoint']),Path(r['code']),f)
    base=entries['v4'];eligible=[]
    for key,v in entries.items():
        v['each_vs_v4']=(np.asarray(v['source_hits'][0])>=np.asarray(base['source_hits'][0])).tolist()
        v['domains_vs_v4']=(np.asarray(v['domain_joint'])>=np.asarray(base['domain_joint'])).tolist()
        if all(v['each_vs_v4']) and all(v['domains_vs_v4']):eligible.append(key)
    selected=sorted(eligible,key=lambda k:(-entries[k]['domain_joint'][0],-entries[k]['domain_joint'][1],k))[0]
    out=dict(selected=selected,chosen=entries[selected],methods=entries,eligible=eligible,protocol_sha256=sha(HERE/'selection_protocol.json'))
    fn=HERE/'decision.json'
    if fn.exists():assert read(fn)==out
    else:fn.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(selected,entries[selected]['domain_joint'])
if __name__=='__main__':main()

