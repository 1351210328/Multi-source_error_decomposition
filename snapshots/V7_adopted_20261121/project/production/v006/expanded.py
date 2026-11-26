"""Registry-driven native admission and production, with receipt-last publication."""
import datetime, hashlib, importlib.util, json, os, traceback
from pathlib import Path
import numpy as np

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def publish(path,obj):
    pending=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pending.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    os.replace(pending,path)

def digest(path):
    with path.open('rb') as source:
        result=hashlib.sha256()
        for block in iter(lambda:source.read(2**20),b''): result.update(block)
    return result.hexdigest()

def plan_record(proposal, model, planner):
    rec=proposal.copy()
    spec=planner.physical_spec(model,20261117)
    spec_id=hashlib.sha256(planner.encode(spec).encode()).hexdigest()
    fid="phys_"+hashlib.sha256(planner.encode([spec_id,rec["instance_index"]]).encode()).hexdigest()
    rec.update(physical_instance_id=fid,physical_spec_sha256=spec_id,
               scene_id=f"native3_{model['key']}_i{rec['instance_index']:06d}",
               original_admission_plan_id=proposal["physical_instance_id"])
    for key in ("scene","repeat","noise","target"):
        rec[key+"_seed"]=planner.stable_seed(fid,key)
    rec["evaluation_splits"]=dict(rec["evaluation_splits"])
    rec["evaluation_splits"]["seen_model_scene_holdout"]=planner.physical_scene_split(spec_id,rec["instance_index"],20261117)
    return rec

def policy_for(model,metadata,baseline,targets,noise):
    anchors=sorted((rec["reach_reference_mm"],targets[key]) for key,rec in baseline.items())
    target=float(np.interp(metadata["reach_reference_mm"],*[list(a) for a in zip(*anchors)]))
    return dict(status="native_reach_interpolated_synthetic_policy_v1",model_mean_error_target_mm=round(target,6),
                scene_target_factor_range=[0.8,1.2],repeat_noise_principal_std_bounds_mm=list(noise[model["size_band"]]),
                reference="Interpolation of v4 native-reach/error anchors, clamped at extremes. Noise follows synthetic registered size band.",
                native_reach_reference_mm=metadata["reach_reference_mm"],v4_native_anchors=anchors,scope="Synthetic training distribution; no manufacturer accuracy claim.")

def audit(robot,native_check):
    if not robot.collision_shapes or not np.isfinite(robot.masses).all() or (robot.masses<=0).any():
        raise ValueError("Invalid native collision shapes or link mass")
    rng=np.random.default_rng(554401)
    reports=[]
    for fraction in rng.uniform(.2,.8,size=(8,6)):
        q=robot.limits[:,0]+fraction*(robot.limits[:,1]-robot.limits[:,0])
        reports.append(native_check(robot,[q],np.eye(4)))
    layers={layer.realPath:digest(Path(layer.realPath)) for layer in robot.source.GetUsedLayers() if layer.realPath}
    return dict(tcp_definition=robot.tcp_definition,pose_count=len(reports),data=reports,asset_layer_sha256=layers,
                mass_source="PhysX resolved link masses, including engine fallbacks; no vendor accuracy claim",
                auxiliary_policy="Non-arm DOFs held at initialization. For registered M900 reduced model, P2_01 disabled; native torque and finite-difference Jacobian verified.")

def run(args,robot_class,generate,verify,native_check,targets,noise):
    root=args.output.parent
    for key in ("data","scenes"):(args.output/key).mkdir(parents=True,exist_ok=True)
    registry_dir=args.plan.parents[2]
    impl=importlib.util.spec_from_file_location("physics_plan",registry_dir/"plan_generation.py")
    planner=importlib.util.module_from_spec(impl)
    impl.loader.exec_module(planner)
    registry=Path(__file__).with_name("registry.json")
    baseline=load(registry_dir.parent/"虚拟数据集样例_v4"/"robot_models.json")
    models=load(registry)["models"]
    if args.shard==0:
        assigned={m["key"]:m for m in models if m["key"] in ("comau_n220_27","fanuc_r2000ic_165f")}
    else:
        assigned={m["key"]:m for i,m in enumerate([m for m in models if m["key"] in baseline]) if i%2==args.shard-1}
    unique={}
    for file in [args.plan,registry_dir/"plans"/"standard_4300"/"scenes.jsonl"]:
        for line in file.read_text().splitlines():
            row=json.loads(line)
            if row["model_key"] in baseline and row["instance_index"]<=10 and not (root/"quarantine"/(row["physical_instance_id"]+".json")).exists():
                continue
            if row["model_key"] in assigned:unique.setdefault((row["model_key"],row["instance_index"]),row)
    work=sorted(unique.values(),key=lambda r:(r["instance_index"],r["brand"],r["family"],r["model_key"]))
    bad=set()
    code_hash=digest(Path(__file__).with_name("SHA256SUMS"))
    print("WORK",args.shard,len(work),list(assigned),flush=True)
    robot=None
    active=None
    try:
        for proposal in work:
            key=proposal["model_key"]
            if key in bad: continue
            model=assigned[key]
            qualification=root/"qualification"/f"{key}.json"
            policy=root/"policies"/f"{key}.json"
            try:
                if policy.exists():
                    model["synthetic_error_policy"]=load(policy)
                    rec=plan_record(proposal,model,planner)
                    if (root/"receipts"/(rec["physical_instance_id"]+".json")).exists():continue
                if active!=key:
                    if robot is not None:
                        robot.close()
                        robot=None
                    active=None
                    robot=robot_class(model)
                    active=key
                if not policy.exists():
                    metadata=robot.metadata()
                    precheck=audit(robot,native_check)
                    publish(root/"qualification"/f"{key}.precheck.json",precheck)
                    publish(policy,model["synthetic_error_policy"] if key in baseline else policy_for(model,metadata,baseline,targets,noise))
                model["synthetic_error_policy"]=load(policy)
                targets[key]=model["synthetic_error_policy"]["model_mean_error_target_mm"]
                rec=plan_record(proposal,model,planner)
            except Exception as error:
                traceback.print_exc()
                publish(root/"quarantine"/f"{key}.admission.json",dict(model=key,error=repr(error),traceback=traceback.format_exc()))
                bad.add(key)
                continue
            fid=rec["physical_instance_id"]
            try:
                print("START",fid,key,rec["instance_index"],flush=True)
                output,metadata=generate(robot,rec)
                native=verify(robot,output,metadata)
                scene=args.output/"scenes"/(fid+".json")
                table=args.output/output["csv"]
                if digest(table)!=output["sha256"]:raise ValueError("CSV fingerprint mismatch")
                if not qualification.exists():
                    publish(qualification,dict(model=key,status="full_generation_and_replay_passed",
                            physical_id=fid,source_hash=output["sha256"],physics=native,precheck=f"{key}.precheck.json",version="v006"))
                rec.update(production_ready=True,admission_missing=[],qualification=str(qualification.relative_to(root)))
                metadata["synthetic_error_policy"]=model["synthetic_error_policy"]
                publish(root/"models"/f"{key}.json",metadata)
                os.replace(table,root/output["csv"])
                os.replace(scene,root/"scenes"/scene.name)
                receipt=dict(plan=rec,dataset=output,verification=native,version="v006",code_manifest_sha256=code_hash,
                             source_registry_sha256=digest(registry),scene_sha256=digest(root/"scenes"/scene.name),
                             completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                publish(root/"receipts"/(fid+".json"),receipt)
                print("PUBLISHED",fid,key,output["rows"],flush=True)
            except Exception as error:
                traceback.print_exc()
                publish(root/"quarantine"/(fid+".json"),dict(plan=rec,error=repr(error),traceback=traceback.format_exc()))
    finally:
        if robot is not None:robot.close()
