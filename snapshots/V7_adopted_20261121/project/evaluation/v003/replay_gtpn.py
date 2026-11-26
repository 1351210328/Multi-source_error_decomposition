"""One-time locked GTPN replay for a given final candidate and receipt; immutable outputs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from env_check import environment
from real_data import BASE, ROBOTS, SEEDS, frozen_manifest, read_records, describe, metrics
from freeze_tools import check
import gtpn
import gtpn_ur5
def run(receipt_path,output):
    receipt=json.loads(Path(receipt_path).read_text());check(receipt_path,receipt['model_dir'],receipt['checkpoint'])
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    (output/'freeze.json').write_text(json.dumps(receipt,indent=1)+'\n')
    (output/'runtime.json').write_text(json.dumps(environment(),indent=1)+'\n')
    torch.set_num_threads(3)
    raw=read_records();m=frozen_manifest()
    for code in ROBOTS:
        data=raw[code]; ids=m[code]['partitions']['test'];q=np.array([data[i]['q'] for i in ids]); truth=np.array([data[i]['y'] for i in ids])
        for seed in SEEDS:
            dirname=f'gtpn_64_seed_{seed}' if code=='UR5' else f'gtpn_{code}_64_seed_{seed}'
            source=BASE/'runs'/dirname
            config=json.loads((source/'config.json').read_text())
            if config['support_ids']!=m[code]['support_order'][str(seed)][:64]:raise ValueError('Support mismatch')
            model=gtpn.GTPN().eval()
            weights=torch.load(source/'weights.pt',map_location='cpu',weights_only=True);model.load_state_dict(weights['state_dict'])
            tokens=gtpn_ur5.vector_input(q) if code=='UR5' else gtpn.vector_input(q,describe(code),np.array(config['flange_to_tcp_m']))
            with torch.no_grad():pred=model(*map(torch.from_numpy,tokens)).numpy()*np.array(weights['target_scale'])+np.array(weights['target_mu'])
            dest=output/dirname;dest.mkdir();np.savez_compressed(dest/'test.npz',ids=np.array(ids),truth=truth,pred=pred)
            (dest/'test_metrics.json').write_text(json.dumps(metrics(truth,pred))+'\n')
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--freeze',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    a=c.parse_args();run(a.freeze,a.output)
