"""Test dual-overlay release equivalence and constant joint feedback degeneracies on real development inputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'experiments/public_metadata_v1/real_dev')]
import verify_real
from audit.training_partitions import verify_completed
from inference.export_selected import local_dependencies
from inference.predict import load_model_class, json_value
from inference.observability import ordered_inputs, certify
from inference.runtime_schema import apply_acquisition_contract
from inference.runtime_feedback import apply_feedback_contract

SOURCES=('installation','joint','payload','unknown')
OFFSET=(.011,-.013,.017,-.019,.023,-.029)
RUNS=verify_real.RUNS

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def serial(value):
    return json.dumps(value,allow_nan=False,sort_keys=True,separators=(',',':'))

def inputs_digest(inputs):
    return hashlib.sha256(serial(inputs).encode()).hexdigest()

def single_condition(inputs):
    u=deepcopy(inputs)
    groups=u['load_groups']
    assert all(not f['observed_mask'] and f['value'] is None for g in groups.values() for f in g.values())
    u['load_groups']={'shared_anonymous_condition':deepcopy(next(iter(groups.values())))}
    for r in u['support']+u['query']:
        r['load_group']='shared_anonymous_condition'
    return ordered_inputs(u)

def feedback_view(u,offset):
    v=deepcopy(u)
    for r in v['support']:
        old=r['joint_feedback_deg']
        assert not old['observed_mask'] and old['value'] is None
        r['joint_feedback_deg']={'value':[a+d for a,d in zip(r['command_joint_deg'],offset)],'observed_mask':1}
    return ordered_inputs(v)

def outputs(net,inputs):
    pred=net(inputs)
    pub,_=certify(inputs,pred,paired=hasattr(net,'paired_load'))
    return pub['total'],pub['parts'],serial(json_value(pub['completion']))

def compare(a,b):
    stats={}
    for name,x,y in [('total',a[0],b[0])]+[(s,a[1][:,j,:],b[1][:,j,:]) for j,s in enumerate(SOURCES)]:
        assert x.shape==y.shape and x.dtype==y.dtype
        if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError('Nonfinite output: '+name)
        same=torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
        stats[name]={'equal_bit_pattern':same,'scalars':x.numel(),'max_change':(x-y).abs().max().item()}
    stats['public_completion_equal']=a[2]==b[2]
    all_equal=stats['public_completion_equal'] and all(stats[k]['equal_bit_pattern'] for k in ('total',*SOURCES))
    return {'all_equal':all_equal,**stats}

def one(name,tasks):
    run=ROOT/'runs'/name
    proof=verify_completed(run)
    state=torch.load(run/'best.pt',weights_only=True,map_location='cpu')
    matrix=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        release=Path(tmp)
        for f in local_dependencies(run/'code'):
            shutil.copy2(f,release/f.name)
        first=apply_acquisition_contract(release)
        second=apply_feedback_contract(release)
        original,patched=[load_model_class(p)(**state['model_kwargs']).eval() for p in (run/'code',release)]
        for model in (original,patched):
            model.load_state_dict(state['state_dict'],strict=True)
        with torch.inference_mode():
            for (robot,seed),u in tasks.items():
                u=ordered_inputs(u);raw=outputs(original,u);base=outputs(patched,u)
                matches={'release_vs_original_on_recorded_inputs':compare(raw,base)}
                for label,view in (('original_load_tokens',u),('single_condition_control',single_condition(u))):
                    absent=base if label=='original_load_tokens' else outputs(patched,view)
                    for field,delta in [('command_echo',(0.,)*6),('fixed_offset',OFFSET)]:
                        supplied=feedback_view(view,delta)
                        matches[label+'_'+field]=compare(absent,outputs(patched,supplied))
                matrix.append(dict(robot=robot,support_seed=seed,n_support=len(u['support']),n_query=len(u['query']),
                                   base_inputs_sha256=inputs_digest(u),comparisons=matches))
    return dict(weight_sha256=proof['weights_sha256']['best.pt'],acquisition_overlay=first,
                feedback_overlay=second,cells=matrix)

def main():
    if Path(sys.executable).parent.parent.name!='genshin':raise RuntimeError('Use genshin')
    torch.set_num_threads(2)
    tasks,_=verify_real.create_inputs()
    sources=[Path(__file__),ROOT/'inference/runtime_feedback.py',ROOT/'inference/runtime_schema.py',
             ROOT/'inference/acquisition_evidence.py',ROOT/'inference/observability.py',ROOT/'inference/support_dispersion.py']
    sources.extend(p for p in sorted((ROOT/'inference').glob('*feedback*.py')) if p not in sources)
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    final_evidence='76a31534e07aed17dc75df34b734a0f0ee29209b8b19e7a8e40bf8e8980c503a'
    assert hashes['inference/feedback_evidence.py']==final_evidence
    results={n:one(n,tasks) for n in RUNS}
    if any(result['feedback_overlay']['files_after']['feedback_evidence.py']!=final_evidence for result in results.values()):
        raise RuntimeError('Incorrect per-model feedback source')
    if hashes!={str(p.relative_to(ROOT)):sha(p) for p in sources}:
        raise RuntimeError('Overlay changed during this run; rerun with a coherent snapshot')
    failures=[(n,c['robot'],c['support_seed'],key) for n,v in results.items() for c in v['cells']
              for key,q in c['comparisons'].items() if not q['all_equal']]
    count=sum(len(c['comparisons']) for r in results.values() for c in r['cells'])
    payload=dict(split='development',budget=64,axes_offset_deg=OFFSET,sources=hashes,
                 purpose='Check deployment equivalence with all permanently absent feedback, and invariance to constant encoder deviation when information contains no within-condition contrast.',
                 single_condition='A synthetic diagnostic view remaps all opaque, unobserved real payloads to one common anonymous condition. Outcomes, support IDs and query poses are unchanged.',
                 schedules=results,n_comparisons=count,failures=failures)
    identity=hashlib.sha256(serial(hashes).encode()).hexdigest()[:12]
    path=HERE/('result_'+identity+'.json')
    path.write_text(json.dumps(payload,indent=1)+'\n')
    print('result',path.name,'comparisons',count,'failed',len(failures),flush=True)
    if failures:raise RuntimeError('Exact-equivalence failures; inspect the recorded development matrix')
if __name__=='__main__':
    main()
