"""Reproduce the 37 calibration / 24 held-out-model sparse-neighborhood panels and run both real forwards on each available task."""
import csv,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from geometry_cases import *
from geometry_release_audit import byte_same,to_np,lock_files
from total_preserve_20261121.geometry_addback import candidate
from total_preserve_20261121.physical.local_protocol import installs,sample_episodes
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.model import predict
from rebuild_v7_20261121.training.public_api import released
from total_preserve_20261121.physical.score_local import metrics
from total_preserve_20261121.consistency import deviations
ROLES=('calibration','heldout_model')
REG=D/'physical/envelope_release'
def init():
    global net
    set_up();net=released()
def one(r):
    sid=r['scene_id'];fam=r['role'];sc=data.load(r);rows=[]
    with torch.inference_mode():
        for b,s,q in sample_episodes(sc,sid):
            assert set(sc['pose'][s]).isdisjoint(sc['pose'][q])
            for prof in ('position_only','mixed'):
                p,y=bridge.episode(sc,s,q,prof,bridge.stable(sid,'local_mask_v1'))
                flag=bool(candidate.gate(p));sel=bool(candidate.use_direct(net,p));a=predict(net,p);c=candidate.forward(net,p)
                ds,dq=deviations(p['support'],p['query'],p['reach'])
                aa=to_np(a['parts']);cc=to_np(c['parts']);yy=to_np(y)
                closed=[float(abs(to_np(z['parts']).sum(1)-to_np(z['total'])).max()) for z in (a,c)]
                assert max(closed)<1e-8
                same=all(byte_same(to_np(a[k]),to_np(c[k])) for k in a)
                before,bt=metrics(aa[:,:,:3],yy[:,:,:3],sc['observation'][q,:3])
                after,at=metrics(cc[:,:,:3],yy[:,:,:3],sc['observation'][q,:3])
                rows.append(dict(role=fam,model=r['model'],scene=sid,budget=b,profile=prof,queries=len(q),support_poses=len(np.unique(sc['pose'][s])),support_index_sha=ah(s),query_index_sha=ah(q),gate=flag,selected=sel,all_output_bytes_equal=same,max_support_reference_mm=float(abs(ds).max()),max_query_reference_mm=float(abs(dq).max()),max_closure_mm_deg=closed,changed_queries=int(np.any(cc!=aa,axis=(1,2)).sum()),sums0=[before.tolist(),bt.tolist()],sums1=[after.tolist(),at.tolist()]))
    return rows
def main():
    locks=H.parent/'freeze.sha256';locked=lock_files(locks)
    assert sha(locks)=='a81a9589857217f8a3976701639ca7049d0547b3f0147c80473b780965f1098d'
    dest=H/'frozen_sparse';dest.mkdir(exist_ok=True);recs=[r for role in ROLES for r in installs(role)]
    with ProcessPoolExecutor(6,initializer=init) as pool:
        rows=[v for chunk in pool.map(one,recs) for v in chunk]
    Rf=[];S={}
    for role in ROLES:
        files=[REG/role/f for f in ('COMPLETE.json','run_spec.json','paired_cases.json')]
        Rf+=files;ref=read(files[0]);spec=read(files[1]);old=read(files[2]);qerr=0.
        assert spec['installs']==[r['scene_id'] for r in recs if r['role']==role]
        rr=[r for r in rows if r['role']==role];assert len(rr)==len(old)==ref['evaluated_budget_profile_pairs']
        for a,b in zip(rr,old):
            assert (a['scene'],a['budget'],a['profile'],a['queries'],a['support_poses'])==(b['install'],b['budget'],b['mask'],b['query'],b['support_poses'])
            for aa,bb in zip(a['sums0'],b['sums'][0]):
                qerr=max(qerr,float(abs(np.asarray(aa)-bb).max()))
                assert np.allclose(aa,bb,rtol=5e-14,atol=1e-12)
        S[role]=dict(planned=len(spec['installs']),available=len({r['scene'] for r in rr}),episodes=len(rr),queries=sum(r['queries'] for r in rr),gate=sum(r['gate'] for r in rr),selected=sum(r['selected'] for r in rr),different_outputs=sum(not r['all_output_bytes_equal'] for r in rr),changed_queries=sum(r['changed_queries'] for r in rr),max_closure=max(max(r['max_closure_mm_deg']) for r in rr),max_deviation_from_former_reference_unnormalized_error_sums=qerr)
    assert locked==lock_files(locks)
    dst=dest/'cases.json';dst.write_text(json.dumps(rows,allow_nan=False))
    o=dict(method='All eligible support/query tasks replayed; full released baseline and candidate executed independently, bitwise all five output tensors, with closure checked. The sparse neighborhood registration omits budgets having insufficient disjoint poses. Historic envelope candidates only identify the panel and baseline; reference output here is the reconstruction.',role_summary=S,all_outputs_bitwise_equal=all(r['all_output_bytes_equal'] for r in rows),frozen_hashes=locked,files={str(v.relative_to(P)):sha(v) for v in [*Rf,H/'geometry_cases.py',H/'geometry_release_audit.py',Path(__file__),locks,dst]})
    (dest/'COMPLETE.json').write_text(json.dumps(o,indent=2)+'\n')
    print(json.dumps(S))
if __name__=='__main__':main()

