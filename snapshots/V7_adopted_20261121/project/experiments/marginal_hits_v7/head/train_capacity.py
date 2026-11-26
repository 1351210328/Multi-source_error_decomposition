"""Training-label upper bound for the available transfer dictionary, never deployable or selectable."""
import hashlib
import numpy as np
import torch
from extract import HERE,load_model_class,atomic
from experiments.world_sources_v4.model.collect import schedule
def main():
    names=sorted(schedule('train'),key=lambda row:hashlib.sha256(('v7-training-capacity'+row[1]).encode()).hexdigest())[:120]
    pth=HERE/'pairwise/code';head=load_model_class(pth)().pair_head.cuda()
    raw=0;inc=0;oracle=0;free=0;rec={}
    for _,sid,n,profile,layout in names:
        with np.load(HERE/'cache/train'/(sid+f'_{n}.npz')) as z:
            y,b,h,m=(torch.from_numpy(z[k]).cuda() for k in ('target','base','hint','mask'))
        with torch.inference_mode():
            shift,legal=head.candidates(b,h,m);old=y.abs()<=.158004
            cum=old.sum(1)
            gains=[]
            for j,(p,q) in enumerate(head.pairs):
                u=shift[:,j];a=(u-y[:,p,:,None]).abs()<=.158004;b2=(u+y[:,q,:,None]).abs()<=.158004
                change=a.float()+b2.float()-old[:,p,:,None].float()-old[:,q,:,None].float()
                best=change.masked_fill(~legal[:,j],0).max(-1).values.clamp_min(0);gains.append(best)
            supergain=torch.stack((gains[0]+gains[5],gains[1]+gains[4],gains[2]+gains[3])).max(0).values
            vals=np.array([old.numel(),int(old.sum()),int((cum+supergain).sum()),int((m.sum(1)>1).sum())])
            rec.setdefault(profile,np.zeros(4,dtype=np.int64));rec[profile]+=vals
    allv=np.sum(list(rec.values()),axis=0)
    atomic(HERE/'train_oracle_dictionary.json',{'training_sentinel_installations':len(names),'warning':'Uses actual query labels to choose the best among zero-sum pair transfers for each query axis, so it is a capacity diagnostic only, not a success rate achievable by deployment.',
         'totals':[int(x) for x in allv],'raw_fraction':allv[1]/allv[0],'oracle_fraction':allv[2]/allv[0],'by_profile':{k:v.tolist() for k,v in rec.items()}})
if __name__=='__main__':main()
