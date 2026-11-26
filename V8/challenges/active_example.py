"""Report the first verified changed query and first worsened unknown-axis query in fixed panel order."""
from pathlib import Path
import json
import numpy as np
import torch
from V8.studies.conditions import V,read,sha,panel,scene_bank,masks,KINDS,pack
from V8.studies.score import model_manifest,dump
from V8.training.bridge import BUDGETS,subsets,stable
from V8.training.public_api import released
from V8.training.model import predict
from V8.geometry_addback.candidate import forward
def main():
    name='challenges';root=V/name;results={}
    assert read(root/'SCORING_LOCK.json')['model']==model_manifest()
    torch.set_num_threads(1);net=released().eval()
    for reg in ('world_cmd','world_common','link_cmd','link_common'):
        kk=KINDS[name].index(reg);first={}
        for r in sorted(panel(name),key=lambda x:x['scene_id']):
            sid=r['scene_id']
            with np.load(root/'cells'/f'{sid}.npz',allow_pickle=False) as z:
                ix=np.argwhere(z['foldchanged'][:,:,kk]>0)
            if not len(ix):continue
            w=scene_bank(name,r)
            for bi,ip,f in ix:
                p=masks(name)[ip];b=BUDGETS[bi]
                s,q=subsets(w['nominal'],b,stable(sid,'V8-study-folds'))[f]
                public,true=pack(w[reg],s,q,p,stable(sid,p,int(f),'V8-study-mask'))
                with torch.inference_mode():
                    a=predict(net,public);c=forward(net,public)
                old=a['parts'].numpy()[:,3,:3];new=c['parts'].numpy()[:,3,:3];y=true[:,3,:3]
                for tag,mask in [('first_changed',new!=old),('first_larger_error',abs(new-y)>abs(old-y))]:
                    if tag in first or not mask.any():continue
                    i,j=np.argwhere(mask)[0]
                    first[tag]=dict(role=r['role'],model=r['model'],scene=sid,support_budget=int(b),profile=p,fold=int(f),query_row=int(q[i]),axis='XYZ'[j],true_unknown_mm=float(y[i,j]),trunk_unknown_mm=float(old[i,j]),candidate_unknown_mm=float(new[i,j]),trunk_abs_residual_mm=float(abs(old[i,j]-y[i,j])),candidate_abs_residual_mm=float(abs(new[i,j]-y[i,j])),true_conditional_total_mm=float(true[i,:,j].sum()),measured_total_mm=float(w[reg]['observation'][q[i],j]),trunk_total_mm=float(a['total'][i,j]),candidate_total_mm=float(c['total'][i,j]),known_three_sources_exact=True)
                    assert torch.equal(a['parts'][i,:3],c['parts'][i,:3])
                if len(first)==2:break
            if len(first)==2:break
        results[reg]=first
    d={'checkpoint':model_manifest()['weights'],'panel_sha256':sha(root/'COMPLETE.json'),'selection':'For each regime, sort installation ID; then increasing budget, declared mask order, fold index; then order of query row in fold and X/Y/Z. First changed scalar and first scalar with larger absolute residual; native virtual ground truth in mm. Empty means observed no such change.','cases':results}
    dump(root/'ACTIVE_EXAMPLES.json',d);print(json.dumps(results))
if __name__=='__main__':main()

