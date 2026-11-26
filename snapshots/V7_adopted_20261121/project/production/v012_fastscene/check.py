import json,sys,time,random,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from fast_scene import load_scene,adapter,read,ensure_cache
from task_frame_adapter import adapt_task
gen,_=adapter(root);samples=[];models=set()
for p in sorted((root/'base_views_v2').glob('*.json')):
    if len(samples)>=6:break
    receipt=read(root/'receipts'/p.name)
    key=receipt['dataset']['robot_model']
    if key in models:continue
    samples.append((p.stem,key));models.add(key)
raw_times=[];cache_times=[];episodes=0;poses=set()
for fid,key in samples:
    start=time.perf_counter();raw=gen.read_scene(root,root/'scenes'/(fid+'.json'),{key:read(root/'models'/(key+'.json'))})
    groups=gen.pose_groups(raw[2],raw[3],.5);raw_times.append(time.perf_counter()-start)
    ensure_cache(fid,root)
    start=time.perf_counter();loader=load_scene(fid,'scene',root=root);cache_times.append(time.perf_counter()-start)
    expected=gen.make_task(raw,groups,loader.split,2641,32,6,5,'mixed',.5,support_poses=12)
    for frame in ['scene','actual_base']:
        scene=load_scene(fid,frame,root=root)
        for budget,episode,profile,unique in [(0,1,'position_only',None),(8,0,'full',None),(32,5,'mixed',12),(64,3,'orientation_hidden',None)]:
            official=gen.make_task(raw,groups,scene.split,2641,budget,6,episode,profile,.5,support_poses=unique)
            target=adapt_task(official,frame,root)
            actual=scene.sample_task(n_support=budget,n_query=6,seed=2641,episode=episode,profile=profile,support_poses=unique)
            assert actual==target,(fid,frame,budget)
            episodes+=1
        left=scene.sample_task(8,6,999,0,'position_only')['metadata']['records']
        right=scene.sample_task(8,6,999,1,'position_only')['metadata']['records']
        assert left!=right
report=dict(integer_row_identity_checked=True,sample_models=sorted(models),scenes=len(samples),frames=['scene','actual_base'],
 samples_checked=episodes,budgets=[0,8,32,64],mixed_support_poses=12,exact_official_task_equality=True,
 varying_episode_changed_draw=True,cached_first_scene_load_ms_median=statistics.median(cache_times)*1000,
 official_CSV_read_and_group_ms_median=statistics.median(raw_times)*1000,runtime=sys.executable)
(root/'v012_fastscene/checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
