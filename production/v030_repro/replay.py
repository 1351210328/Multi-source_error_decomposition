"""Independent deterministic replay of selected already-accepted formal development scenes."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
def run(args,robot_class,generate,verify,targets):
    code=Path(__file__).resolve().parent;root=code.parent;strict=root/'strict_v1'
    registry={m['key']:m for m in json.loads((code/'registry.json').read_text())['models']}
    cases=[]
    for fid in json.loads((code/'selected.json').read_text()):
        ref=json.loads((strict/'receipts'/(fid+'.json')).read_text());plan=ref['plan'];key=plan['model_key'];targets[key]=registry[key]['synthetic_error_policy']['model_mean_error_target_mm']
        instance=robot_class(registry[key])
        try:info,model=generate(instance,plan);native=verify(instance,info,model)
        finally:instance.close()
        orig=strict/ref['dataset']['csv'];reg=args.output/info['csv']
        case=dict(id=fid,model=key,original_sha256=hashlib.sha256(orig.read_bytes()).hexdigest(),replay_sha256=hashlib.sha256(reg.read_bytes()).hexdigest(),
                  expected_rows=ref['dataset']['rows'],replayed_rows=info['rows'],native_conditions=native['native_replay'])
        with np.load(strict/'base_views_v2'/(fid+'.npz'),allow_pickle=False) as a,np.load(args.output/(fid+'.npz'),allow_pickle=False) as b:
            delta={k:float(np.max(np.abs(a[k]-b[k]))) for k in a if a[k].dtype.kind in 'fiu'}
            case['base_numerical_max_per_array']=delta
        if case['original_sha256']!=case['replay_sha256']:
            with orig.open() as a,reg.open() as b:
                nominal_discrete=0;max_difference={}
                for x,y in zip(csv.DictReader(a),csv.DictReader(b),strict=True):
                    for k in x:
                        if x[k]==y[k]:continue
                        try:delta=abs(float(x[k])-float(y[k]))
                        except ValueError:nominal_discrete+=1;continue
                        max_difference[k]=max(delta,max_difference.get(k,0.))
                case['differing_text_fields']=nominal_discrete;case['numeric_max_by_column']=max_difference
        cases.append(case)
        (code/'replay_checks.json').write_text(json.dumps(cases,indent=2));print('REPRO',key,'raw byte equal',case['original_sha256']==case['replay_sha256'],flush=True)
