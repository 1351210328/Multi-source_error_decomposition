"""Development-only check of the one-sided projection. Positive MAE gains must be measured directly."""
import numpy as np,torch,json,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from .screen_trusted import H,simulation
from .. import mix,root_tasks
from .field_gate import amount,amplitude
from rebuild_v7_20261121.training.public_api import released
from rebuild_v7_20261121.training.model import predict
SCALES={'half_sigma':[.5]*3,'unit':[1.]*3,'onehalf':[1.5]*3}
SCHEMES=[['blend',axi,power,1.,2.] for axi,power in itertools.product((0.,.6),(2.,8.))]
def init():
    global net
    torch.set_num_threads(1);net=released()
    prior=json.loads((H/'physical/envelope_prior.json').read_bytes())
    SCALES.update(prior['quantiles'])
@lru_cache(100)
def geom(domain,sid):
    s=simulation(domain,sid)['geom']
    return amplitude(net,s)
@torch.no_grad()
def chunk(rows):
    out={};base={}
    for domain,filename in rows:
        f=Path(filename);z=np.load(f)
        if domain=='real':
            arm,b,se=f.stem.split('_');b=int(b);p,t,g=root_tasks.task(arm,'development',b,int(se));n=len(t)
            k=(domain,arm,b);base[k]=base.get(k,0.)+root_tasks.mae(z['pred'][0],t,g)
            if not mix.eligible(p):continue
            u=predict(net,p)['parts'][:,3,:3].numpy();nominal=amplitude(net,p)
            groupw=np.full(n,1./n) if g is None else 1/(len(np.unique(g))*np.bincount(np.unique(g,return_inverse=True)[1])[np.unique(g,return_inverse=True)[1]])
            e=z['pred'][0]-t
        else:
            if not z['active']:continue
            u=z['u'];e=u-z['y'];token=f.stem.split('_');sid='_'.join(token[:2]);b=int(token[2]);k=(domain,'_'.join(token[4:]),b);nominal=geom(domain,sid)
        pred=z['pred'];cv=z['cv'];g=z['groups']
        for i,scheme in enumerate(SCHEMES):
            w,risk=mix.weights(cv,g,pred,scheme);proposal=np.einsum('ma,mna->na',w,pred-pred[:1])
            for key,scale in SCALES.items():
                cap=np.asarray(scale)*nominal;d=amount(u,proposal,cap);proj=np.clip(u,-cap,cap)-u
                for c in (0.,.03,.15):
                    corr=(1-c)*d+c*proj;x=e+corr
                    tag=(i,key,c,*k)
                    if domain=='real':v=np.array([((np.abs(x)-np.abs(e)).mean(1)*groupw).sum(),np.count_nonzero(corr)])
                    else:v=np.r_[(np.abs(x)<=.158004).sum(0)-(np.abs(e)<=.158004).sum(0),(np.abs(x)-np.abs(e)).sum(0),(x*x-e*e).sum(0),np.count_nonzero(corr)]
                    out.setdefault(tag,np.zeros_like(v));out[tag]+=v
    return out,base

def main():
    tasks=[(dom,str(f)) for dom in ('native','neighborhood') for f in sorted((H/'local_cache'/dom/'development').glob('*.npz'))]+[('real',str(f)) for f in sorted((H/'mix_dev').glob('*.npz'))]
    stats={};base={}
    with ProcessPoolExecutor(12,initializer=init) as pool:
        for sm,ref in pool.map(chunk,[tasks[i:i+35] for i in range(0,len(tasks),35)]):
            for k,v in sm.items():stats.setdefault(k,np.zeros_like(v));stats[k]+=v
            for k,v in ref.items():base[k]=base.get(k,0)+v
    prior=json.loads((H/'physical/envelope_prior.json').read_bytes());SCALES.update(prior['quantiles'])
    ranking=[]
    for i,k,c in sorted({tag[:3] for tag in stats}):
        vals={tag[3:]:v for tag,v in stats.items() if tag[:3]==(i,k,c)}
        failures=[g for g,v in vals.items() if g[0]!='real' and (np.any(v[:3]<0) or np.any(v[3:9]>1e-8))]
        real={g[1]:float((v[0]+base[g])/5) for g,v in vals.items() if g[0]=='real' and g[2]==64}
        rela=np.array([5*vv/base['real',arm,64] for arm,vv in real.items()])
        ranking.append(dict(scheme=SCHEMES[i],envelope_scale=SCALES[k],label=k,contraction=c,failed=len(failures),failure_cells=failures,active_sim_axes=sum(int(v[-1]) for g,v in vals.items() if g[0]!='real'),active_real_axes=sum(int(v[-1]) for g,v in vals.items() if g[0]=='real'),dev64=real,obj=np.log(rela).mean()+.45*np.log(rela).max()))
    ranking.sort(key=lambda x:(x['failed'],x['obj']));(H/'physical/field_gate_rank.json').write_text(json.dumps(ranking,indent=2));print(ranking[0])
if __name__=='__main__':main()

