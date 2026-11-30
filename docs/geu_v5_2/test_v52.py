import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from validate import ROOT,V5
from geu_v5.physics import chart_exp
from geu_v5.tasks import BUDGETS,nested_order
from geu_v5.repeats import repetition_order
from observations import CATEGORIES, compose, labels, public_payload, recover
from production import require_production, ProductionBlocked, REQUIRED_CHECKS, EVIDENCE
from random_field import Field, coordinates, factor, kernel_matrix, sample, seed
from representatives import load_representatives


WINDOW=np.tile([-np.pi,np.pi],(6,1))
FINITE=("finite",)*6
MIXED=("periodic","multi_turn")+FINITE[2:]
SPEC=Field("matern32",(.25,)*6,tuple(map(tuple,np.eye(6))))
IDENTITY={"global_seed":2,"representative":"test","slot":0}


class RandomField(unittest.TestCase):
    def test_reproducible_full_set_reordering_and_new_sweep(self):
        q=np.random.default_rng(17).uniform(-2,2,(15,6))
        a=sample(q,WINDOW,FINITE,SPEC,**IDENTITY)
        self.assertTrue(np.array_equal(a,sample(q,WINDOW,FINITE,SPEC,**IDENTITY)))
        np.testing.assert_array_equal(a[::-1],sample(q[::-1],WINDOW,FINITE,SPEC,**IDENTITY))
        self.assertTrue(np.all(np.any(a[:,1:]!=a[:,:-1],axis=(0,2))))
        self.assertNotEqual(seed(2,"test",0,0),seed(2,"test",0,1))
        self.assertNotEqual(seed(2,"test",0,0),seed(2,"other",0,0))
        self.assertNotEqual(seed(2,"test",0,0),seed(2,"test",1,0))

    def test_wrapped_axis_and_unwrapped_multiturn(self):
        q=np.zeros((4,6))
        q[:,0]=[0,2*np.pi,-np.pi+.001,np.pi-.001]
        q[1,1]=2*np.pi
        bounds=WINDOW.copy()
        bounds[1]=[-2*np.pi,2*np.pi]
        u=coordinates(q,bounds,MIXED)
        k=kernel_matrix(u,MIXED,SPEC)
        self.assertGreater(k[2,3],.9999)
        self.assertLess(k[0,1],.3)
        q[1,1]=0
        a=sample(q,bounds,MIXED,SPEC,**IDENTITY)
        np.testing.assert_array_equal(a[0],a[1])

    def test_covariance_validation_and_psd_nugget_free(self):
        x=np.array([[1.,1.],[1.,1.]])
        l=factor(x)
        np.testing.assert_allclose(l@l.T,x,atol=1e-14)
        with self.assertRaises(ValueError):
            factor(np.array([[1,2],[2,1]]))
        with self.assertRaises(ValueError):
            Field("white",(.25,)*6,SPEC.covariance)
        with self.assertRaises(ValueError):
            Field("matern32",(0,)*6,SPEC.covariance)
        for kernel in ("matern32","matern52","rbf"):
            s=Field(kernel,SPEC.length,SPEC.covariance)
            u=coordinates(np.array([[0.]*6,[.1]*6,[2.]*6]),WINDOW,FINITE)
            k=kernel_matrix(u,FINITE,s)
            self.assertGreater(k[0,1],k[0,2])
            np.testing.assert_array_equal(np.diag(k),np.ones(3))

    def test_same_normalized_law_different_work_windows(self):
        u=np.random.default_rng(13).uniform(.1,.9,(12,6))
        bounds=[WINDOW,np.tile([-1.,7.],(6,1)),np.tile([-5.,4.],(6,1))]
        k=[]
        for window in bounds:
            x=window[:,0]+u*(window[:,1]-window[:,0])
            k.append(kernel_matrix(coordinates(x,window,FINITE),FINITE,SPEC))
        np.testing.assert_allclose(k,np.broadcast_to(k[0],(3,12,12)),atol=1e-14,rtol=0)


class ObservationContract(unittest.TestCase):
    def test_se3_once_and_load_sharing(self):
        rng=np.random.default_rng(94)
        t0=chart_exp(rng.normal(size=(5,6,6))*[10,10,10,.05,.05,.05])
        g=rng.normal(size=(5,6,6))*[1,1,1,.1,.1,.1]
        e=g*.2
        r=rng.normal(size=(5,3,6))*[.3,.4,.5,.01,.01,.01]
        truth,pose=labels(t0,g,e,r)
        self.assertEqual(set(truth),{"G","E","R","total"})
        np.testing.assert_array_equal(truth["total"],(g+e)[:,:,None]+r[:,None])
        np.testing.assert_allclose(recover(t0,pose),truth["total"],atol=1e-12)
        np.testing.assert_allclose(truth["total"]-(g+e)[:,:,None],np.repeat(r[:,None],6,axis=1),atol=1e-14)
        np.testing.assert_array_equal(compose(t0,g,e,np.zeros_like(r))[0],np.repeat((g+e)[:,:,None],3,axis=2))

    def test_whitelist_and_sweep_as_optional_local_metadata(self):
        visible={k:False for k in CATEGORIES};visible["nominal_geometry"]=True
        row={"q_cmd_rad":[0]*6,"nominal_tcp_xyz_mm":[0,0,0],"nominal_tcp_quat_wxyz":[1,0,0,0],
             "nominal_chain":[],"nominal_flange":[],"nominal_tcp":[],"obs_xyz_mm":[1,0,0],
             "episode_sweep":1,"R":[1,2,3],"field_seed":32,"latent":[1],"S":[6],"U":[10],
             "physical_profile_id":"private","representative":"private","repeat_covariance":[9]}
        other=dict(row,R=[9],field_seed=51,latent=[99],S=[],U=[],physical_profile_id="hidden",representative="hidden")
        for support in (True,False):
            self.assertEqual(public_payload([row],visible,support=support),public_payload([other],visible,support=support))
        query=json.loads(public_payload([row],visible,support=False))["rows"][0]
        self.assertEqual(query["episode_sweep"],1)
        self.assertNotIn("obs_xyz_mm",query)
        self.assertNotIn("repeat_covariance",query)
        with self.assertRaises(ValueError):
            public_payload([dict(row,episode_sweep=999)],visible,support=True)

    def test_repeat_prefixes_share_a_disjoint_query_pool(self):
        groups={i:[i] for i in range(200)}
        rows=[(i,l,r) for i in groups for l in range(6) for r in range(3)]
        query={(i,l,r) for i in range(200,400) for l in range(6) for r in range(3)}
        baseline=nested_order(groups,rows,11)
        for strategy in (1,2,3):
            ordering=repetition_order(groups,rows,11,strategy)
            prior=[]
            for size in BUDGETS:
                chosen=ordering[:size]
                self.assertEqual(len(set(chosen)),size)
                self.assertEqual(prior,chosen[:len(prior)])
                self.assertFalse(set(chosen)&query)
                self.assertFalse({i[0] for i in chosen}&{j[0] for j in query})
                self.assertEqual(len({i[:2] for i in chosen}),(size+strategy-1)//strategy)
                prior=chosen
        self.assertEqual(baseline[:512],repetition_order(groups,rows,11,1)[:512])


class Admission(unittest.TestCase):
    def test_registered_representatives_only(self):
        entries=load_representatives(V5/"split_manifest.json",V5/"evidence/usd_snapshot.json.gz")
        self.assertEqual(len(entries),79)
        self.assertEqual(len({g["structure"] for g,_ in entries}),71)
        self.assertEqual(sum(len(g["aliases"]) for g,_ in entries),17)
        self.assertEqual(sum(g["partition"]=="OOD" for g,_ in entries),16)
        self.assertTrue(all(g["path"]==m["path"] and m["path"] not in g["aliases"] for g,m in entries))

    def test_gate_blocks_missing_r_d_grade_and_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);release=root/"status.json";approval=root/"receipt.json"
            with self.assertRaises(ProductionBlocked):
                require_production(root,ROOT/"production_readiness.json",approval)
            state=dict(version="5.2",mode="production",gates={k:"PASS" for k in "ABC"},
                       checks={k:"PASS" for k in REQUIRED_CHECKS},
                       parameters={k:dict(grade="B",source="test",distribution="test") for k in ("G","E","R")})
            def reject(fragment):
                release.write_text(json.dumps(state))
                with self.assertRaisesRegex(ProductionBlocked,fragment):
                    require_production(root,release,approval)
            reject("Malformed")
            state["parameters"]["R"].update(kernel=SPEC.kernel,length=SPEC.length,covariance=SPEC.covariance,grade="D")
            reject("Unqualified")
            state["parameters"]["R"]["grade"]="B"
            models=json.loads((V5/"split_manifest.json").read_bytes())["models"]
            rows=[dict(nominal_fk=m["signature"],asset=m["path"],structure=m["structure"],partition=m["partition"],
                       evidence={k:"B" for k in EVIDENCE},eligible=True) for m in models]
            (root/"split_manifest.json").write_bytes((V5/"split_manifest.json").read_bytes())
            for f in ("parameter_evidence.csv","runner_manifest.json"):
                (root/f).write_text("test")
            def pin():
                (root/"representative_release.json").write_text(json.dumps(rows))
                names=("split_manifest.json","representative_release.json","parameter_evidence.csv","runner_manifest.json")
                state["file_sha256"]={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in names}
            original=rows[0]["asset"]
            rows[0]["asset"]=next(m["aliases"][0] for m in models if m["aliases"])
            pin()
            reject("invalid asset")
            rows[0]["asset"]=original
            pin()
            reject("Malformed")
            with patch("production.verify_owner_approval") as verify:
                release.write_text(json.dumps(state))
                self.assertEqual(len(require_production(root,release,approval)),79)
                self.assertEqual(verify.call_args.args[-1],"geu-v5.2-ger-full-production")


if __name__=="__main__":
    unittest.main()

