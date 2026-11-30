"""Small independent PhysX gravity witness. Run with Isaac Sim python."""
import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument("asset_root",type=Path)
p.add_argument("snapshot",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()

from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"width":64,"height":64,"multi_gpu":False,
                   "disable_viewport_updates":True,"active_gpu":0,"physics_gpu":0,
                   "limit_cpu_threads":3,"extra_args":["--/app/enableTelemetry=false",
                   "--/app/extensions/registryEnabled=false","--/app/asyncRendering=false"]})
import numpy as np
import omni.usd
import omni.physics.tensors as tensors
from omni.physx import get_physx_simulation_interface
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(model):
    source=args.asset_root/model["path"]
    assert digest(source)==model["audit"]["sha"]
    for path,h in model["audit"]["layers"].items():
        assert digest(args.asset_root/path)==h
    src=Usd.Stage.Open(str(source))
    stage_context=omni.usd.get_context()
    stage_context.new_stage()
    stage=stage_context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1)
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.Xform.Define(stage,"/World")
    scene=UsdPhysics.Scene.Define(stage,"/World/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    stage.DefinePrim("/World/robot","Xform").GetReferences().AddReference(str(source))
    while instances:=[p for p in stage.Traverse() if p.IsInstance()]:
        for p in instances:
            p.SetInstanceable(False)
    stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    phys=get_physx_simulation_interface()
    phys.attach_stage(stage_id)
    sim=None
    try:
        phys.simulate(1/60,0);phys.fetch_results()
        sim=tensors.create_simulation_view("numpy",stage_id=stage_id)
        sim.set_subspace_roots("/")
        articulation=next(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
        rt=sim.create_articulation_view(articulation)
        assert rt.count==1 and rt.shared_metatype.fixed_base
        names=list(rt.shared_metatype.dof_names)
        links=list(rt.shared_metatype.link_names)
        primary=[names.index(x["name"]) for x in model["usd"]["axes"]]
        idx=np.array([0],np.uint32)
        limits=rt.get_dof_limits()[0,primary]
        initial=rt.get_dof_positions().copy()
        masses=rt.get_masses().copy()
        coms=rt.get_coms()[0,:,:3].astype(float)
        accessory=next((k for k,x in enumerate(links) if x=="onrobot_rg6_base_link"),None)
        cases=[]
        for factor in (.27,.34,.42,.49,.55,.67,.73,.86):
            q=initial.copy()
            q[0,primary]=limits[:,0]+(limits[:,1]-limits[:,0])*np.mod(factor+np.arange(6)*.29,1)
            rt.set_dof_positions(q,idx);sim.update_articulations_kinematic()
            actual=rt.get_dof_positions()[0].astype(float)
            t=rt.get_link_transforms()[0].astype(float)
            g=-rt.get_gravity_compensation_forces()[0,primary].astype(float)
            row=dict(q=actual[primary].tolist(),all_q=actual.tolist(),torques_Nm=g.tolist(),transforms_xyzw=t.tolist())
            if accessory is not None:
                varied=masses.copy()
                varied[0,accessory]+=.75
                rt.set_masses(varied,idx)
                delta=-rt.get_gravity_compensation_forces()[0,primary].astype(float)-g
                rt.set_masses(masses,idx)
                row["accessory_delta_Nm"]=delta.tolist()
            cases.append(row)
        return dict(model=model["label"],sha256=model["audit"]["sha"],path=model["path"],engine="Isaac Sim 6.0 PhysX",
                    articulation=articulation, joint_names=names,link_names=links,masses_kg=masses[0].astype(float).tolist(),
                    coms_local_m=coms.tolist(),accessory_link=links[accessory] if accessory is not None else None,
                    accessory_delta_mass_kg=.75 if accessory is not None else None,cases=cases)
    finally:
        if sim is not None:
            sim.invalidate()
        phys.detach_stage()


try:
    with gzip.open(args.snapshot,"rt",encoding="utf8") as f:
        models=json.load(f)["models"]
    result=[]
    for tag in ("UR5e","M-710iC/50","R-2000iC/165F","COBOTTA PRO 1300"):
        m=next(m for m in models if m["label"]==tag)
        try:
            result.append(read(m))
        except Exception as error:
            import traceback
            traceback.print_exc()
            result.append(dict(model=tag,status="BLOCKED",reason=str(error).replace(str(args.asset_root),"<asset-root>")))
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
finally:
    app.close()

