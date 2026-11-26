"""Check public eligibility independently of component labels, original profiles and selected supports."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import hashlib
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from experiments.world_sources_v4.budgets.world_budget import open_world,episodes
from experiments.world_sources_v4.model.collect import schedule
from experiments.fixed_tolerance_v5.model.extract import atomic
def all_masks(inputs):
    def values(b):
        mask=b['observed_mask'];return mask if isinstance(mask,list) else [mask]
    return all(all(values(inputs['scene'][k])) for k in ('installation_translation_mm','installation_rotation_wxyz','joint_offset_deg','joint_compliance_rad_per_nm')) and all(not any(values(g['mass_kg'])) for g in inputs['load_groups'].values())
def one(s):
    split,sid,n,pr,l=s;sc=open_world(sid,split)
    # Visibility profiles are conditioned on the full canonical support pool and do not depend on subsampling.
    vals=[]
    for ep in episodes(sc,8,19361 if split=='train' else 21573,pr,l):
        pub=ep.context()['inputs'];vals.append([all_masks(pub),len(ep.query_rows),hashlib.sha256(ep.query_rows.tobytes()).hexdigest()])
    return sid,vals
def main():
    rows=schedule('train')+schedule('development')
    with ProcessPoolExecutor(28) as pool:result=dict(pool.map(one,rows))
    atomic(HERE/'public_masks.json',result)
if __name__=='__main__':main()
