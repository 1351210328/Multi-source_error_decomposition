from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
weights=[(0,0),(.5,0),(1,0),(.5,.25),(.5,.5),(.5,1),(1,.25),(1,.5),(1,1)]
def main():
    counts={};sse={};sizes={}
    for p in sorted((H/'cache/train').glob('*.npz')):
        with np.load(p) as z:
            e=z['err'];d=z['delta'];key=str(z['profile']);size=len(e)
        for kk in (key,'pooled'):
            if kk not in counts:counts[kk]=np.zeros((len(weights),4),np.int64);sizes[kk]=0;sse[kk]=np.zeros((len(weights),4))
            sizes[kk]+=3*size
        for k,(a,b) in enumerate(weights):
            delta=d[:,0]*a+d[:,1]*b
            new=e.copy();new[:,:3]+=delta;new[:,3]-=delta.sum(1)
            hit=(np.abs(new)<=.158004).sum((0,2));sq=(new.astype(float)**2).sum((0,2))
            for kk in (key,'pooled'):counts[kk][k]+=hit;sse[kk][k]+=sq
    for key,h in counts.items():
        score=(h-h[:1]).sum(1)/(sizes[key]*4);print(key,[(w,round(100*s,3)) for w,s in zip(weights,score)])
if __name__=='__main__':main()

