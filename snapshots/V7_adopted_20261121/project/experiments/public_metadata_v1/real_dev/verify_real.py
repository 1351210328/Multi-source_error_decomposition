"""Verify the acquisition metadata overlay against three archived model snapshots on real development queries."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'evaluation/v003')]
from audit.training_partitions import verify_completed
from env_check import environment
from inference.export_selected import local_dependencies
from inference.observability import ordered_inputs
from inference.predict import load_model_class, json_value
from inference.runtime_schema import apply_acquisition_contract
from real_data import SEEDS, ROBOTS, frozen_manifest, read_records, task_input, v1

RUNS=['strict_growth_1200_'+model+'_s17' for model in ('v009','v011','v012')]
ACQUISITION=('measurement_method','measurement_precision_mm','data_quality','repeat_index','batch_token')
AUXILIARY=('actual_orientation_wxyz','joint_feedback_deg')
SOURCES=('installation','joint','payload','unknown')

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def headers():
    result={}
    for p in sorted(v1.RAW.rglob('*.csv')):
        for enc in ('utf-8-sig','gb18030'):
            try:
                with p.open(encoding=enc,newline='') as stream:
                    row=next(csv.reader(stream))
            except UnicodeDecodeError:
                continue
            result[p.relative_to(v1.RAW).as_posix()]=row
            break
    return result

def mask_counts(support):
    states={k:Counter() for k in ACQUISITION+AUXILIARY}
    for row in support:
        for k in states:
            assert k in row
            f=row[k]
            if f['observed_mask']==0 and f['value'] is None:
                states[k]['masked_null']+=1
            elif f['observed_mask']==1 and f['value'] is not None:
                states[k]['observed']+=1
            else:
                raise ValueError('Inconsistent field availability: '+k)
    return {k:dict(c) for k,c in states.items()}

def create_inputs():
    data=read_records()
    manifest=frozen_manifest()
    all_inputs={};census={}
    for robot in ROBOTS:
        meta=manifest[robot]; partition=meta['partitions']
        allowed=set(partition['pool'])|set(partition['development'])
        assert allowed.isdisjoint(partition['test']) and allowed.isdisjoint(partition.get('calibration',[]))
        rows={i:data[robot][i] for i in allowed}
        query=partition['development']
        entire_pool=task_input(robot,partition['pool'],[],rows)['support']
        counts=mask_counts(entire_pool)
        census[robot]=dict(pool_size=len(entire_pool),query_records=len(query),entire_allowed_support_pool=counts)
        drawn=set()
        for seed in SEEDS:
            support=meta['support_order'][str(seed)][:64]
            drawn.update(support)
            inputs=ordered_inputs(task_input(robot,support,query,rows))
            assert all('total_position_error_mm' not in row for row in inputs['query'])
            assert all(c=={'masked_null':64} for c in mask_counts(inputs['support']).values())
            all_inputs[robot,seed]=inputs
        census[robot]['unique_support_records_in_five_draws']=len(drawn)
    return all_inputs,census

def verify(name,inputs):
    run=ROOT/'runs'/name
    proof=verify_completed(run)
    bundle=torch.load(run/'best.pt',weights_only=True,map_location='cpu')
    original=run/'code'; evidence=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        overlay_dir=Path(tmp)
        for p in local_dependencies(original):
            shutil.copy2(p,overlay_dir/p.name)
        overlay=apply_acquisition_contract(overlay_dir)
        models=[]
        for directory in (original,overlay_dir):
            model=load_model_class(directory)(**bundle['model_kwargs'])
            model.load_state_dict(bundle['state_dict'],strict=True)
            models.append(model.eval())
        with torch.inference_mode():
            for (robot,seed),u in inputs.items():
                a,b=(m(u,return_diagnostics=True) for m in models)
                exact={}
                for j,source in enumerate(SOURCES):
                    x=a['parts'][:,j];y=b['parts'][:,j]
                    assert x.shape==y.shape and x.dtype==y.dtype and x.shape[-1]==6
                    assert torch.isfinite(x).all() and torch.equal(x,y),(name,robot,seed,source)
                    exact[source]=int(x.numel())
                x,y=a['total'],b['total']
                assert x.dtype==y.dtype and torch.isfinite(x).all() and torch.equal(x,y),(name,robot,seed,'total')
                assert json_value(a['completion'])==json_value(b['completion'])
                d=b['diagnostics']['acquisition_evidence']
                assert not d['active'] and d['reason']=='no_contrast_between_known_acquisition_levels'
                evidence.append(dict(robot=robot,support_seed=seed,support_records=64,query_records=len(x),
                                     total_equal_elements=int(x.numel()),source_equal_elements=exact,
                                     maximum_absolute_change=0.,completion_equal=True,
                                     acquisition_active=d['active'],activation_reason=d['reason']))
    return dict(audited_checkpoint=proof['weights_sha256']['best.pt'],overlay=overlay,cells=evidence)

def main():
    torch.set_num_threads(2)
    inputs,census=create_inputs()
    runs={name:verify(name,inputs) for name in RUNS}
    result=dict(split='development',support_only_observed=True,site_seeds=list(SEEDS),architectures=RUNS,
                public_fields=ACQUISITION+AUXILIARY,raw_csv_headers=headers(),census=census,runs=runs,
                scoring_reference='All six total coordinates and all four source vectors. The query set contains no measured source or orientation labels.',
                hash_adapter=digest(ROOT/'evaluation/v003/real_data.py'),
                hash_raw_adapter=digest(ROOT/'evaluation/v001/real_data.py'),
                hash_manifest=digest(ROOT/'evaluation/v001/manifest.json'),runtime=environment(),script_sha256=digest(Path(__file__)))
    out=HERE/'identity.json'
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=1,ensure_ascii=False)+'\n')
    print('validated',len(runs)*len(inputs),'episodes',sum(c['total_equal_elements']+sum(c['source_equal_elements'].values()) for r in runs.values() for c in r['cells']),'equal scalars')
if __name__=='__main__':
    main()
