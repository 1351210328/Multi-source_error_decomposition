"""Verify the final preregistered real-data comparison before making test predictions."""
from pathlib import Path
from hashlib import sha256
import json
from real_data import BASE,ROOT,SEEDS,models,describe
def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()
def freeze_fields(model_dir,checkpoint):
    model_dir=Path(model_dir)
    baselines={}
    for r in ['UR5','R2700','R3100','R3330']:
        baselines[r]={}
        for seed in SEEDS:
            dirname=f'gtpn_64_seed_{seed}' if r=='UR5' else f'gtpn_{r}_64_seed_{seed}'
            w=BASE/'runs'/dirname/'weights.pt'
            baselines[r][str(seed)]=digest(w)
    return {'checkpoint_sha256':digest(checkpoint),'split_sha256':digest(BASE/'manifest.json'),'model_sha256':digest(model_dir/'model.py'),'model_bundle':{p.name:digest(p) for p in sorted(model_dir.glob('*.py'))},'evaluation_sources':{k:digest(BASE/k) for k in ('real_data.py','score_frozen.py','freeze_tools.py','replay_gtpn.py','paired.py','gtpn.py','gtpn_ur5.py','env_check.py')} | {'v001_real_data':digest(ROOT/'real_data.py')},'kuka_nominal':{r:describe(r).fields['kinematic_source_sha256'] for r in models},'protocol_sha256':digest(ROOT/'protocol.md'),'comparator_fingerprints':baselines}
def check(path,model_dir,checkpoint):
    receipt=json.loads(Path(path).read_text()); required=freeze_fields(model_dir,checkpoint)
    for name,expected in required.items():
        if receipt.get(name)!=expected:raise RuntimeError(f'Frozen experiment mismatch in {name}')
    if not receipt.get('selection_reason') or receipt.get('locked_evaluation')!='final_once':raise RuntimeError('Incomplete freeze record')
    return receipt
if __name__=='__main__':
    import argparse,datetime
    cli=argparse.ArgumentParser()
    for n in ('model-dir','checkpoint','output','selection-reason'):cli.add_argument('--'+n,required=True)
    c=cli.parse_args();out=Path(c.output)
    if out.exists():raise FileExistsError(out)
    result=freeze_fields(c.model_dir,c.checkpoint)
    result.update(locked_evaluation='final_once',timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection_reason=c.selection_reason,model_dir=str(Path(c.model_dir).resolve()),checkpoint=str(Path(c.checkpoint).resolve()))
    out.write_text(json.dumps(result,indent=1)+'\n')
