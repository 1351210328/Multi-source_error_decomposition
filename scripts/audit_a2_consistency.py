"""Reproduce each held structure and check public inference against its cached Train descriptor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from src.model_competition import a2_validation as cv
from src.model_competition.gp_structure_fit import energies, whiten
from src.model_competition.panels import partition
from src.model_competition.training import record
from src.models.ger_probability.crossfit import kernel_for
from src.models.ger_probability.geometry import amplitude, effective_span, size_features
from src.models.ger_v0.data import BUDGETS, Production, digest, json_read
from src.models.ger_v0.model import Model
from src.models.ger_v0.public import Robot
from src.models.ger_v0.train import revision


def position_case(i):
    from scripts.a2_position_audit import measure
    return measure(i,cv.DATA,*cv.LAWS["visible"],cv.TARGET[i,0],cv.UNITS)


def audit(spec, previous, folder):
    from scripts.a2_position_audit import NAMES
    ref=json_read(cv.REFERENCE)
    cv.DATA=cv.load_data(folder)
    cv.OLD=np.load(previous/"scores.npy",mmap_mode="r")
    scores=np.load(folder/"a2_scores.npy",mmap_mode="r")
    report=json_read(folder/"a2_comparison_report.json")
    assert digest(folder/"a2_scores.npy")==report["scores_sha256"]
    catalog=json_read(folder/"catalog.json")
    clusters=np.asarray(catalog["structures"])
    cv.TARGET=np.zeros((len(clusters),2,2))
    pre=Path(spec["prerequisites"])
    old_pre=Path(spec["reuse"]["directory"])
    physics={}
    for scope in ("main","shadow0","shadow1","shadow2"):
        new,old=pre/scope,old_pre/scope
        with np.load(new/"graph.npz") as a,np.load(old/"graph.npz") as b:
            for key in ("mean","chol","shared","row"):
                np.testing.assert_array_equal(a[key],b[key])
        assert digest(new/"graph_stats.json")==digest(old/"graph_stats.json")
        base=Model.load(new/"inputs.npz")
        prior=Model.load(old/"inputs.npz")
        for name in ("visible_kernel","hidden_kernel"):
            np.testing.assert_array_equal(getattr(base,name).length,getattr(prior,name).length)
        physics[scope]=dict(old_inputs=digest(old/"inputs.npz"),new_inputs=digest(new/"inputs.npz"),
                            graph=digest(new/"graph.npz"),graph_statistics=digest(new/"graph_stats.json"))
    base=Model.load(pre/"main/inputs.npz")
    data=Production(Path(spec["dataset"]))
    rows=partition(data.records("Train"),-1)[0]
    assert [r.directory for r in rows]==catalog["ids"]
    max_replay=0.
    combinations=0
    projected=[]
    size_labels=[]
    for fold,groups in enumerate(ref["folds"]):
        ids=np.array([np.flatnonzero(clusters==g)[0] for g in groups])
        cv.LAWS={}
        for v,branch in enumerate(("visible","hidden")):
            law=ref["laws"][fold][branch]["K1"]
            fitted=json_read(folder/f"fold{fold}_{branch}_amplitude.json")
            assert fitted["held_groups"]==groups and fitted["fit"]+fitted["held"]==7419
            cv.LAWS[branch]=(law,fitted["rule"],np.asarray(fitted["population"]))
            span=(cv.DATA["limits"][ids] if not v else
                  effective_span(cv.DATA["extent"][ids],400,np.asarray(law["span_prior"])))
            cv.TARGET[ids,v]=np.sqrt(energies(cv.DATA["q"][ids]/span[:,None,:],
                                            whiten(cv.DATA["r"][ids]),law["length"]))
        old=ref["laws"][fold]["visible"]["K0"]["amplitudes"]["A0"]
        cv.UNITS=amplitude(old,old["mean"])
        with ProcessPoolExecutor(8,mp_context=mp.get_context("fork")) as pool:
            projected.extend(pool.map(position_case,ids))
        size_labels.extend(np.searchsorted(ref["size_thresholds_m"],cv.DATA["length"][ids]).tolist())
        for i in ids:
            _,again=cv.evaluate(i)
            np.testing.assert_allclose(again,scores[i],rtol=1e-11,atol=1e-12)
            max_replay=max(max_replay,float(np.max(np.abs(again-scores[i]))))
            grid=data.grid(rows[i])
            for vi,view in enumerate(cv.VIEWS):
                robot=Robot.from_public(grid.robot_view(view))
                feat=size_features(robot)
                cached=cv.DATA["canonical"][i,vi]
                if feat is None:
                    assert np.isnan(cached).all()
                else:
                    np.testing.assert_array_equal(feat,cached)
                cfg=base.geometry["hidden" if robot.limits is None else "visible"]
                expected=cfg["population_scale"] if feat is None else amplitude(cfg["amplitude"],feat)
                support=[SimpleNamespace(q=grid.q[j]) for j in cv.DATA["support"][i,0]]
                for n in BUDGETS:
                    kernel,_=kernel_for(base,SimpleNamespace(robot=robot,support=support[:n]))
                    np.testing.assert_array_equal(kernel.scale,expected)
                    combinations+=1
    projected=np.asarray(projected)
    size_labels=np.asarray(size_labels)
    position={}
    for idx,label in enumerate(("small","medium","large","all")):
        sample=projected[size_labels==idx] if idx<3 else projected
        position[label]=dict(structures=len(sample),results={
            name:{task:dict(zip(NAMES,sample[:,c,:,t].mean((0,1)).tolist(),strict=True))
                  for t,task in enumerate("AB")} for c,name in enumerate(cv.CANDIDATES)})
    return dict(position_only_first_order=position,status="PASS",commit=revision(),structures_replayed=sum(map(len,ref["folds"])),
                descriptor_checks=combinations,maximum_score_replay_difference=max_replay,
                physics_and_ard=physics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("prepare","previous","cv","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    record(a.output,audit(json_read(a.prepare),a.previous,a.cv))
