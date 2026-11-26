"""Freeze parent identities, latent prescriptions, native generator sources and split assignments."""
from pathlib import Path
import collections, json, hashlib, shutil, os, math

HERE=Path(__file__).resolve().parent; STAGE=HERE.parent; ROOT=STAGE.parents[1]; PROD=ROOT/'production'
STRICT=PROD/'strict_v1'; FRESH=HERE/'fresh'; VARIANTS=HERE/'native'
def txt(path,s):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if path.read_text()!=s:raise RuntimeError('Changed frozen artifact '+str(path))
    else:path.write_text(s)
def save(p,o):txt(p,json.dumps(o,sort_keys=True,indent=2)+'\n')
def read(p):return json.loads(p.read_bytes())
def h(*a):return hashlib.sha256('|'.join(map(str,a)).encode()).hexdigest()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stage_code(old,new,changes):
    dest=HERE/'code'/new
    for src in (PROD/old).iterdir():
        if src.suffix not in {'.py','.json'}:continue
        c=src.read_text()
        if src.name in ('hulls.py','wrist.py'):
            c=c.replace("Path(__file__).resolve().parents[1]",repr(str(PROD)))
            c=c.replace("ROOT='"+str(PROD)+"'","ROOT=Path("+repr(str(PROD))+")")
        if src.name=='generate_plan.py':
            c=c.replace("'active_gpu':3,'physics_gpu':3","'active_gpu':int(__import__('os').environ['PAIR_GPU']),'physics_gpu':int(__import__('os').environ['PAIR_GPU'])")
        for a,b in changes.get(src.name,[]):
            if a not in c:raise KeyError((src,a))
            c=c.replace(a,b)
        txt(dest/src.name,c)
    txt(dest/'SHA256SUMS',''.join(digest(i)+'  '+i.name+'\n' for i in sorted(dest.iterdir()) if i.is_file() and i.name!='SHA256SUMS'))
def prepare_roots():
    for p in (FRESH,VARIANTS):
        for d in ('scenes','data','accepted','receipts','claims','base_views_v2','models','fast_cache','plans','logs','errors','task_views'):
            (p/d).mkdir(exist_ok=True,parents=True)
        if not (p/'nominal_native').exists():(p/'nominal_native').symlink_to(PROD/'nominal_native')
    stage_code('v023_strict','fresh',{'scaled.py':[
        ("for f in ('qualified_pilot430','qualified_standard4300'):", "for f in ('fresh_parents',):"),
        ("anchors=json.loads((root/'plans/legacy_frozen_parent_snapshot.json').read_text())","anchors=set()")
    ]})
    stage_code('v025_e2','variant',{'e2_parent.py':[
        ("strict=root.parent/'strict_v1';parent=plan['paired_parent_id']", "strict=Path(plan['parent_data_root']);parent=plan['paired_parent_id']"),
        ("import csv,hashlib,json","import csv,hashlib,json\nfrom pathlib import Path"),
        ("actual=nominal.copy();actual[:3,3]+=translation/1000", """translation+=np.asarray(plan['delta_translation_mm'])
    euler+=np.asarray(plan['delta_euler_deg'])
    bias+=np.deg2rad(plan['delta_joint_deg'])
    field=dict(field,mean_amplitude_mm=(np.asarray(field['mean_amplitude_mm'])*plan['field_gain']).tolist())
    actual=nominal.copy();actual[:3,3]+=translation/1000""")
    ],'e2_run.py':[
        ("(root/'plans/scenes.jsonl')","args.plan"),
        ("root.parent/'strict_v1'/'models'", "Path(row['parent_data_root'])/'models'"),
        ("'e2_v1_paired_intervention'","'v3_native_fixed_parent_intervention'"),
        ("if receipt.exists():continue","if receipt.exists() or (root/'errors'/(fid+'.json')).exists():continue")
    ]})
def make_variant(parent,split,mechanism,strength,root):
    key=parent['physical_instance_id'];v=h('source-refinement-native-v3',split,key,mechanism,strength)
    fid='phys_'+v;i=int(v[:9],16);direction=1 if i%2 else -1
    radial=[28*direction,-14*direction,50+25*strength] if mechanism in ('com','coupled') else [0,0,50]
    radscale=[float(x) for x in radial]
    dx=[strength*.70,-strength*.45,strength*.32] if mechanism=='installation' else [0,0,0]
    euler=[0,0,strength*.025*direction] if mechanism=='installation' else [0,0,0]
    dq=[strength*direction*(1 if j%2==0 else -1)*.04 if j in (i%6,(i+2)%6) else 0 for j in range(6)] if mechanism=='joint' else [0]*6
    return dict(parent,physical_instance_id=fid,physical_spec_sha256=v,scene_id=fid,
        paired_parent_id=key,parent_data_root=str(root),mechanism=mechanism,strength=strength,role=split,
        e2_alpha=(strength if mechanism in ('flex','coupled') else 0.),e2_com_flange_mm=radscale,
        delta_translation_mm=dx,delta_euler_deg=euler,delta_joint_deg=dq,field_gain=(1+strength if mechanism=='unknown' else 1),
        parent_plan_sha256=h(json.dumps(parent,sort_keys=True)))
def main():
    prepare_roots()
    prior=read(PROD/'e2_v1/plans/parents.json')['parents'];excluded={p[k] for ids in prior.values() for p in ids for k in ('key','parent_fixed_scene_id')}
    frozen=STRICT/'freeze_audit_v1/standard4300.jsonl';rows=[json.loads(x) for x in frozen.read_text().splitlines()]
    pools=collections.defaultdict(list)
    for r in rows:
        if not ({r['physical_id'],r['parent_fixed_scene_id']}&excluded):pools[r['splits']['seen_model_scene_holdout'],r['robot_model']].append(r)
    models=sorted({r['robot_model'] for r in rows},key=lambda m:h('model order',m))
    picks=[];fresh=[];vrows=[];modes=('com','joint','unknown','installation')
    brands={r['robot_model']:r['brand'] for r in rows}
    strat=sorted(models,key=lambda m:(sorted([x for x in models if brands[x]==brands[m]],key=lambda x:h('brand_model_order',x)).index(m),h('brand_order',brands[m])))
    for split,n in [('train',86),('development',24),('blind',24)]:
        for i in range(n):
            model=(models if split=='train' else strat)[i%len(models)]
            role='test' if split=='blind' else split
            pool=sorted(pools[role,model],key=lambda x:h('source-v3-parent',split,x['physical_id']))
            anchor=pool[i//len(models)];key=anchor['physical_id'];root=STRICT
            plan=read(STRICT/'receipts'/(key+'.json'))['plan']
            if split=='blind':
                fid='phys_'+h('fresh-blind-parent-new-sim-v3',model,i)
                fixed='phys_'+h('unique-blind-installation-slot-v3',model,i)
                plan=dict(plan,scene_id=fid,physical_instance_id=fid,physical_spec_sha256=h('new-spec',fid),parent_fixed_scene_id=fixed,
                    parent_physical_spec_sha256=h('new-spec-parent',fixed),instance_index=700000+i, batch_id=70000,
                    evaluation_splits=dict(seen_model_scene_holdout='test',unseen_model_holdout='test',unseen_family_holdout='test'))
                for k in ('scene_seed','repeat_seed','noise_seed','target_seed'):plan[k]=int(h(fid,k)[:15],16)
                root=FRESH;fresh.append(plan)
            else:fid=key
            kinds=(['flex',modes[(i+(i//43))%4]] if split=='train' else
                   ['flex','com','joint','unknown','installation']+(['coupled'] if split=='blind' else []))
            strength=( (.28,.55,.82)[i%3] if split=='train' else (.43,.69)[i%2] if split=='development' else (1.05,1.30)[i%2])
            picks.append({'role':split,'parent':plan['physical_instance_id'],'fixed_parent':plan['parent_fixed_scene_id'],'model':model,'brand':brands[model],'root':str(root)})
            for kind in kinds:vrows.append(make_variant(plan,split,kind,strength,root))
    groups={s:{x['fixed_parent'] for x in picks if x['role']==s} for s in ('train','development','blind')}
    assert all(not groups[a]&groups[b] for a,b in [('train','development'),('train','blind'),('development','blind')])
    assert not groups['blind']&{r['parent_fixed_scene_id'] for r in rows}
    assert not set.union(*groups.values())&excluded
    assert len({x['physical_instance_id'] for x in vrows})==len(vrows)
    save(HERE/'design.json',{'roles':picks,'source_manifest_sha256':digest(frozen),'excluded_historical_e2':sorted(excluded),
        'stimuli':vrows,'seed_namespace':'source-refinement-native-v3','excluded_on_native_error':True,
        'blind_policy':'new joint commands, mechanical parameters, field and paired noise seeds; all blind intervention gains outside train and dev; coupled flex+COM exclusive to blind. Source supervision derives from fresh Isaac coalition replay. No scoring before frozen selection.'})
    txt(FRESH/'plans/fresh_parents.jsonl',''.join(json.dumps(x)+'\n' for x in fresh))
    for split in ('train','development'):
        items=[x for x in vrows if x['role']==split]
        for x in items:
            fid=x['paired_parent_id'];cp=STRICT/'receipts'/(fid+'.json');r=read(cp)
            x.update(paired_parent_sha256=r['dataset']['sha256'],paired_parent_scene_sha256=r['scene_sha256'])
        txt(VARIANTS/('plans/'+split+'.jsonl'),''.join(json.dumps(x)+'\n' for x in items))
    print(len(picks),len(fresh),len(vrows),digest(HERE/'design.json'))
if __name__=='__main__':main()

