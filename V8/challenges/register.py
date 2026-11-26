"""Seal independent V8 native cases without consulting predictions."""
from pathlib import Path
import json,hashlib
V=Path(__file__).resolve().parent.parent
N='20261121-V8-native-independent-challenge-v1'
def h(*x):return hashlib.sha256('|'.join(map(str,(N,*x))).encode()).hexdigest()
def rows(models,copies,stem):
    ans=[]
    for model in models:
        for i in range(copies):
            sid=stem+'_'+h(stem,model,i,'id')[:24]
            rec=dict(scene_id=sid,physical_instance_id=sid,parent_fixed_scene_id=sid,model=model,model_key=model,instance_index=i,role='test',activation='only_external_forward',evaluation_splits={'role':'test'},physical_spec_sha256=h(stem,model,i,'physical'))
            rec.update({n+'_seed':int(h(stem,model,i,n)[:15],16) for n in ('scene','noise','repeat','target')});ans.append(rec)
    return ans
def write(path,body):
    if path.is_file():assert path.read_text()==body,path
    else:path.write_text(body)
def main():
    reg={r['key'] for r in json.loads((V/'generation/native/registry.json').read_bytes())['models']}
    m=['ur5','ur20','fanuc_crx10ia','kawasaki_rs080n','fanuc_m710ic50','kuka_kr210_l150'];assert set(m)<=reg and 'fanuc_m800_60_20b' not in reg
    published={json.loads(x)['scene_id'] for x in (V/'generation/plan.jsonl').read_text().splitlines()}
    for folder,arms,n,stem in [('challenges',m,2,'w8loc'),('external_m800',['fanuc_m800_60_20b'],6,'w8m800')]:
        a=rows(arms,n,stem);assert not {s['scene_id'] for s in a}&published
        write(V/folder/'plan.jsonl',''.join(json.dumps(r,sort_keys=True)+'\n' for r in a))
        write(V/folder/'DESIGN.json',json.dumps(dict(arm_ids=arms,sites_per_arm=n,seed_namespace=N,records_per_pose='5 masses,1-3 repeated arrivals',unique_poses_per_install=200,world_frame=True,training_excluded=True,support_budgets=[8,16,32,64,128,256],fresh_isaac_required=True,admission='New V8 native accepted receipt required for each site; deterministic scene-only retries after documented physical rejection. Never selected by inferred scores.',pose_domain='fixed local neighborhood, 12-28 degree proximal halfwidth and 10-22 degree wrist halfwidth' if folder=='challenges' else 'full joint limits with original authored M800 TCP asset'),indent=2)+'\n')
if __name__=='__main__':main()
