"""Compare two independent frozen and candidate forwards on registered challenge episodes."""
import argparse
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import torch
import domain_audit as audit

H=audit.H
R=audit.R
from rebuild_v7_20261121.training.model import load_model,predict
from total_preserve_20261121.physical.candidate import applicable

def sample_indices():
    """One installation for each published role, profile, budget pair and each challenge variant."""
    buckets={}
    for family,rec in audit.spec_list():
        profile=audit.data.profile(rec) if family not in ('intervention','external') else family
        key=family,profile
        if key not in buckets or rec['scene_id']<buckets[key]['scene_id']:
            buckets[key]=rec
    return [(k[0],v) for k,v in sorted(buckets.items())]

def values(t):
    assert isinstance(t,torch.Tensor)
    a=t.detach().cpu().contiguous().numpy()
    assert np.isfinite(a).all()
    return (a.dtype.str,a.shape,a.tobytes())

def run(adapter_module,adapter_name,output,sample_all):
    adapter=getattr(importlib.import_module(adapter_module),adapter_name)
    modules={}
    for mod in tuple(sys.modules.values()):
        name=getattr(mod,'__file__',None)
        if name:
            path=Path(name).resolve()
            if path.is_relative_to(H.parent) and path.suffix=='.py':
                modules[str(path.relative_to(audit.P))]=audit.digest(path)
    release=audit.read(R/'training/release.json')
    for name, expected in release['code'].items():
        assert audit.digest(R/'training'/name)==expected,name
    ck=R/release['checkpoint']
    assert audit.digest(ck)==release['checkpoint_sha256']
    base_net=load_model(ck).eval();candidate_net=load_model(ck).eval()
    rows=[];h=hashlib.sha256()
    for family,rec in sample_indices():
        for b,fi,s,q,p,v,pub,_ in audit.enumerate_case(family,rec):
            # Smallest/largest support sizes, both folds, one sample for every formal profile
            # and every domain intervention. Every selected query row is compared.
            if not sample_all and b not in (8,256):
                continue
            assert not applicable(pub['support'])
            with torch.no_grad():
                before=predict(base_net,pub,refine=True)
                after=adapter(candidate_net,pub)
            for key in ('parts','total'):
                a=values(before[key]);z=values(after[key])
                if a!=z:raise ValueError((family,rec['scene_id'],p,b,fi,v,key))
                h.update(a[-1])
            rows.append([family,rec['scene_id'],b,fi,p,v,len(q)])
    assert rows
    for path,expected in modules.items():
        assert audit.digest(audit.P/path)==expected,path
    out={'baseline_checkpoint':release['checkpoint_sha256'],'adapter':adapter_module+'.'+adapter_name,
         'stage_modules_sha256':modules,'adapter_file_sha256':audit.digest(Path(inspect.getfile(adapter))),'sample_counts':len(rows),
         'total_query_exposures':sum(v[-1] for v in rows),
         'all_four_six_dimensional_sources_and_total':'bitwise identical including dtype and shape',
         'ordered_output_bytes_sha256':h.hexdigest(),'sampled_domains':rows}
    output.write_text(json.dumps(out,indent=2)+'\n')
    print(out['sample_counts'],out['total_query_exposures'],h.hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('module')
    p.add_argument('--function',default='predict')
    p.add_argument('--output',type=Path,default=H/'forward_samples.json')
    p.add_argument('--all-selected-budgets',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    run(args.module,args.function,args.output,args.all_selected_budgets)

