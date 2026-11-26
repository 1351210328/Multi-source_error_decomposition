"""Train-only field amplitude calibration; each of 2,590 scenes contributes one peak triple."""
import numpy as np,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from rebuild_v7_20261121.training import data
from rebuild_v7_20261121.training.public_api import released
H=Path(__file__).resolve().parent
def init():
    global coef
    coef=released().bound_coef.numpy()
@lru_cache(None)
def feature(arm):
    r=data.read(data.G/'models'/(arm+'.json'))
    return np.array([1.,np.log(r['reach_reference_mm']/1000),np.log(r['rated_payload_kg'])])
def peak(r):
    with np.load(data.G/'arrays'/(r['scene_id']+'.npz')) as z:
        true=np.max(np.abs(z['source_position_mm'][:,:,3,:]),axis=(0,1))
    nominal=np.exp(np.clip(feature(r['model'])@coef,-7,7))
    return true/nominal
def main():
    with ProcessPoolExecutor(12,initializer=init) as pool:ratios=np.stack(list(pool.map(peak,data.split('train'),chunksize=6)))
    rates=(.5,.7,.85,.95,.99,1.)
    q={str(p):np.quantile(ratios,p,axis=0,method='higher').tolist() for p in rates}
    (H/'envelope_prior.json').write_text(json.dumps(dict(n=len(ratios),quantiles=q,role='train'),indent=2))
    print(q)
if __name__=='__main__':main()

