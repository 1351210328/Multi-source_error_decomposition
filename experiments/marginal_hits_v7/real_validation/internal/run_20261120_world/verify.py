"""Independently recompute reported metrics from saved prediction arrays and archived identities."""
from pathlib import Path
import hashlib,json
import numpy as np
D=Path(__file__).resolve().parent
R=next(p for p in D.parents if (p/'scripts/network_python').is_file())
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    doc=read(D/'results.json');manifest=read(R/'evaluation/v001/manifest.json')['robots']
    metrics={};identity={};poses={};n=0;closed_max=0.
    if len(doc['cells'])!=80 or set(doc['models'])!=set(manifest):raise AssertionError('Cell count')
    for c in doc['cells']:
        r=c['code'];b=c['n'];seed=c['seed'];p=D/'cells'/c['file'];m=manifest[r]
        assert sha(p)==c['predictions_sha256']
        with np.load(p,allow_pickle=False) as z:
            ss=list(z['support']);qq=list(z['query']);bb=z['total'];yy=z['truth'];parts=z['parts'];gr=z['group']
            assert ss==m['support_order'][str(seed)][:b] and qq==m['partitions']['test']
            assert not set(m['group_id'][i] for i in ss).intersection(gr)
            assert np.array_equal(bb,z['total_v6'])
            with np.load(R/'experiments/source_refinement_v3/real_replay/cells'/p.stem/'predictions.npz',allow_pickle=False) as a:
                assert np.array_equal(a['truth'],yy) and np.array_equal(a['query'],qq) and np.array_equal(a['support'],ss)
            err=bb[:,:3]-yy
            nm=np.linalg.norm(err,axis=1)
            metrics.setdefault((r,b),[]).append([np.mean(abs(err)),np.sqrt(np.mean(nm**2)),np.quantile(nm,.95)])
            identity.setdefault(r,set()).update(qq);poses.setdefault(r,set()).update(gr)
            closed_max=max(closed_max,float(np.max(np.abs(parts.sum(1)-bb))))
            n+=len(qq)
    for (r,b),values in metrics.items():
        got=np.mean(values,axis=0);s=doc['models'][r][str(b)]['v7']
        np.testing.assert_allclose(got,[s['macro_mae'],s['vector_rmse'],s['p95_norm']],rtol=1e-13,atol=1e-13)
    assert closed_max<5e-5
    receipt={'results_sha256':sha(D/'results.json'),'protocol_sha256':sha(D/'protocol.json'),'verifier_sha256':sha(Path(__file__)),'student_prediction_roles':'V7 and historical V6 predicted separately with the released world inference API','cells':len(doc['cells']),'unique_records':{r:len(u) for r,u in identity.items()},'unique_groups':{r:len(u) for r,u in poses.items()},'scored_query_draws':n,'per_cell_coordinates_and_truth_match':True,'six_dimensional_total_v7_v6_bit_identical':True,'cell_outputs_closure_max':closed_max,'max_metric_recompute_tolerance':1e-13}
    dest=D/'verification.json'
    if dest.is_file() and read(dest)!=receipt:raise ValueError('Unexpected existing result')
    dest.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()

