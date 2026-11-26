"""Held-out five-initialization GTPN comparison. Requires model receipt and ensemble receipt."""
from pathlib import Path
import sys,json,argparse,hashlib
import numpy as np
import torch
from real_data import BASE,SEEDS,ROBOTS,metrics,read_records,frozen_manifest,describe
from env_check import environment
from ensemble import prediction_paths
import gtpn, gtpn_ur5
sys.path.insert(0,str(BASE.parent/'v003'))
from freeze_tools import check
def fingerprint():
    return {r:{str(s):{init:hashlib.sha256((d/'weights.pt').read_bytes()).hexdigest() for init,d in prediction_paths(r,s).items()} for s in SEEDS} for r in ROBOTS}
def append_freeze(candidate,extra):
    rec=json.loads(candidate.read_text());check(candidate,rec['model_dir'],rec['checkpoint'])
    if extra.exists():raise FileExistsError(extra)
    extra.write_text(json.dumps({'candidate_receipt_sha256':hashlib.sha256(candidate.read_bytes()).hexdigest(),'ensemble_weights':fingerprint(),'protocol_sha256':hashlib.sha256((BASE/'protocol_addendum.md').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=1)+'\n')
def run(candidate,extra,out):
    rec=json.loads(candidate.read_text());check(candidate,rec['model_dir'],rec['checkpoint']);en=json.loads(extra.read_text())
    if en['candidate_receipt_sha256']!=hashlib.sha256(candidate.read_bytes()).hexdigest() or en['ensemble_weights']!=fingerprint() or en['protocol_sha256']!=hashlib.sha256((BASE/'protocol_addendum.md').read_bytes()).hexdigest() or en['code_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():raise ValueError('Ensemble freeze mismatch')
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(3);raw=read_records();m=frozen_manifest()
    (out/'runtime.json').write_text(json.dumps(environment(),indent=1)+'\n')
    for r in ROBOTS:
        ids=m[r]['partitions']['test'];items=raw[r];xq=np.array([items[k]['q'] for k in ids]);truth=np.array([items[k]['y'] for k in ids])
        for support_seed in SEEDS:
            member_predictions=[]
            for s,d in prediction_paths(r,support_seed).items():
                cfg=json.loads((d/'config.json').read_text())
                if cfg['support_ids']!=m[r]['support_order'][str(support_seed)][:64] or cfg['seed']!=int(s):raise ValueError('Support or initialization mismatch')
                net=gtpn.GTPN().eval();state=torch.load(d/'weights.pt',map_location='cpu',weights_only=True);net.load_state_dict(state['state_dict'])
                token=gtpn_ur5.vector_input(xq) if r=='UR5' else gtpn.vector_input(xq,describe(r),np.array(cfg['flange_to_tcp_m']))
                with torch.no_grad():yp=net(*map(torch.from_numpy,token)).numpy()*np.array(state['target_scale'])+np.array(state['target_mu'])
                member_predictions.append(yp)
            pred=np.mean(member_predictions,axis=0);sub=out/(f'gtpn_64_seed_{support_seed}' if r=='UR5' else f'gtpn_{r}_64_seed_{support_seed}');sub.mkdir()
            np.savez_compressed(sub/'test.npz',ids=np.array(ids),truth=truth,pred=pred)
            (sub/'test_metrics.json').write_text(json.dumps(metrics(truth,pred))+'\n')
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--candidate-freeze',type=Path,required=True);cli.add_argument('--ensemble-freeze',type=Path,required=True);cli.add_argument('--output',type=Path);args=cli.parse_args()
    if args.output is None:append_freeze(args.candidate_freeze,args.ensemble_freeze)
    else:run(args.candidate_freeze,args.ensemble_freeze,args.output)
