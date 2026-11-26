"""Replay the locked gate and identity sentinels over every actual registered public input.
Compute an independent pair of full native forwards for preregistered strata and every gate-positive input.
No tolerance is used for output identity.
"""
import argparse,csv,importlib,json,time
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from geometry_cases import *

F=('family','model','scene','budget','fold','profile','variant','queries','support_ids_sha256','query_ids_sha256','gate','identity_sentinel','full_forward','changed_queries','base_closure','candidate_closure','all_output_bytes_equal')
def b_hash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()
def key(row):return tuple(str(x) for x in row[:7])
def selected():
    strata={};minimum={}
    with (H/'reference_episodes.csv').open() as rf:
        for r in csv.DictReader(rf):
            k=tuple(r[c] for c in F[:7])
            fields=(k[0],*k[3:]),(k[0],k[1])
            h=hashlib.sha256(('/'.join(k)).encode()).hexdigest()
            for idx,spec in enumerate(fields):
                if (idx,spec) not in minimum or h<minimum[idx,spec]:
                    minimum[idx,spec]=h;strata[idx,spec]=k
    return set(strata.values())
def lock_files(lockpath):
    result={}
    for l in lockpath.read_text().splitlines():
        if not l.strip():continue
        sig,name=l.split(None,1);name=name.lstrip('* ')
        possible=[p/name for p in (lockpath.parent,H.parent,D,P)]
        candidates=[p.resolve() for p in possible if p.is_file() and sha(p)==sig]
        assert candidates,(name,sig)
        p=candidates[0];result[str(p.relative_to(P))]=sig
    return result
def init(module,samples,out):
    global cand,net,samplekeys,output,base
    set_up()
    cand=importlib.import_module(module)
    from rebuild_v7_20261121.training.model import predict
    from rebuild_v7_20261121.training.public_api import released
    base=predict;net=released();samplekeys=samples;output=out
def byte_same(x,y):
    return x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes()
def to_np(x):return np.ascontiguousarray(x.detach().cpu().numpy())
def run_one(spec):
    fam,r=spec;sid=r['scene_id'];rows=[];qEx=0
    with torch.inference_mode():
        for b,fi,s,q,pro,v,p,y in episodes(fam,r):
            idx=(fam,r['model'],sid,b,fi,pro,v);k=key(idx)
            flag=bool(cand.gate(p));mark=None;is_selected=k in samplekeys
            if not flag:
                # Re-run the released dispatch/gate with its direct frozen predictor replaced
                # by an opaque per-call object: any inspection/modification of tensors then fails.
                token=object()
                with patch.object(cand,'predict',return_value=token) as stub:
                    mark=cand.forward(net,p) is token
                assert mark and stub.call_count==1 and stub.call_args.args[0] is net and stub.call_args.args[1] is p,k
            did=flag or is_selected;nch=cl0=cl1=same=None
            if did:
                baseline=base(net,p);candidate=cand.forward(net,p)
                assert baseline.keys()==candidate.keys()
                a={z:to_np(t) for z,t in baseline.items()};c={z:to_np(t) for z,t in candidate.items()}
                assert a['parts'].shape==c['parts'].shape==(len(q),4,6)
                assert a['total'].shape==c['total'].shape==(len(q),6)
                assert all(np.isfinite(t).all() for d in (a,c) for t in d.values())
                cl0=float(abs(a['parts'].sum(1)-a['total']).max());cl1=float(abs(c['parts'].sum(1)-c['total']).max())
                assert max(cl0,cl1)<1e-8,(k,cl0,cl1)
                equal={z:byte_same(a[z],c[z]) for z in a};same=all(equal.values())
                nq=np.any((c['parts']!=a['parts']).reshape(len(q),-1),axis=1)|np.any(c['total']!=a['total'],axis=1)
                nch=int(nq.sum())
                if not flag:assert same,(k,equal)
                if flag:
                    np.savez_compressed(output/'active'/('_'.join(k)+'.npz'),truth=to_np(y),before=a['parts'],after=c['parts'],before_total=a['total'],after_total=c['total'],query_ids=q,support_ids=s,changed=nq)
            rows.append((*idx,len(q),ah(s),ah(q),int(flag),None if mark is None else int(mark),int(did),nch,cl0,cl1,None if same is None else int(same)))
    return rows
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--module',default='total_preserve_20261121.geometry_addback.candidate');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=14)
    args=ap.parse_args();args.out.mkdir(exist_ok=True);(args.out/'active').mkdir(exist_ok=True)
    files=lock_files(args.lock);mod=importlib.import_module(args.module)
    assert str(Path(mod.__file__).resolve().relative_to(P)) in files
    roles=Counter();counts=defaultdict(Counter);maxc=[0.,0.];start=time.monotonic();samples=selected()
    with (args.out/'episodes.csv.tmp').open('w',newline='') as f,(H/'reference_episodes.csv').open() as rf,ProcessPoolExecutor(args.workers,initializer=init,initargs=(args.module,samples,args.out)) as pool:
        w=csv.writer(f);w.writerow(F);rr=csv.DictReader(rf)
        for i,rows in enumerate(pool.map(run_one,specs(),chunksize=1),1):
            fam=rows[0][0];roles[fam]+=1
            for row in rows:
                ref=next(rr);assert tuple(map(str,row[:10]))==tuple(ref[k] for k in F[:10])
                w.writerow(row);c=counts[fam];c['episodes']+=1;c['queries']+=row[7];c['gate']+=row[10];c['identity_sentinels']+=row[11] or 0
                c['forward_pairs']+=row[12];c['forward_queries']+=row[12]*row[7];c['changed_queries']+=row[13] or 0
                if row[12]:maxc=[max(maxc[0],row[14]),max(maxc[1],row[15])];c['different_output_pairs']+=int(not row[16])
            if not i%200:print(i,dict(counts[fam]),flush=True)
        assert next(rr,None) is None
    assert sum(c['episodes'] for c in counts.values())==56880 and sum(c['queries'] for c in counts.values())==56984850
    assert all(c['episodes']==c['gate']+c['identity_sentinels'] for c in counts.values())
    tmp=args.out/'episodes.csv.tmp';out=args.out/'episodes.csv';tmp.replace(out)
    assert files==lock_files(args.lock)
    allc=sum(counts.values(),Counter())
    evidence={'status':'all_published_outputs_identical' if allc['gate']==0 and allc['different_output_pairs']==0 else 'gate_positive_or_changed_requires_followup','role_installs':dict(roles),'role_stats':{r:dict(c) for r,c in counts.items()},'totals':dict(allc),'maximum_closure_residual':[float(v) for v in maxc],'registered_forward_samples':len(samples),'sample_design':'lowest SHA256 of (family,model,scene,budget,fold,profile,variant) for each family/budget/fold/profile/variant plus each family/model','model':'rebuild_v7_20261121.training.model.predict; frozen public_api.released()','module':args.module,'frozen_hashes':files,'files':{str(p.relative_to(P)):sha(p) for p in (args.lock.resolve(),H/'geometry_cases.py',H/'reference_inventory.json',Path(__file__),out.resolve())},'seconds':time.monotonic()-start,'scope':'wide formal episodes and two local-native blind banks as generated. A repeat model forward uses actual released parameters and bitwise-compares all five returned tensors. An identity sentinel checks direct frozen return on all gate-negative public inputs. These findings concern the named inputs.'}
    (args.out/'COMPLETE.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:evidence[k] for k in ('status','totals','maximum_closure_residual','seconds')}),flush=True)
if __name__=='__main__':main()

