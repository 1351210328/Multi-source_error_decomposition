import copy
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import least_squares

from asset_catalog import analyze, compile_chain, read_snapshot
from geu_v5.fields import basis, coordinates, overlap, weighted_load_average
from geu_v5.physics import (
    absorb_base_and_zeros, chain_frames, chart_exp, chart_log,
    gravity_torques, labels_from_states, screw_fk, solve_static,
)
from geu_v5.tasks import BUDGETS, PUBLIC_CATEGORIES, axis_delta, configuration_groups, coverage, nested_order, public_payload, select_special, split_groups

ROOT = Path(__file__).resolve().parents[1]


class Physics(unittest.TestCase):
    def test_tcp_once_and_poe_gauge(self):
        rng=np.random.default_rng(54)
        rot=rng.normal(size=(6,3))
        rot/=np.linalg.norm(rot,axis=1,keepdims=True)
        screws=np.c_[-np.cross(rot,rng.normal(size=(6,3))*.1),rot]
        base=chart_exp(np.array([23,2,-3,.1,0,.07]))
        flange=chart_exp(np.array([201,-31,531,.1,-.22,.13]))
        tcp=chart_exp(np.array([10,20,90,.07,.08,.09]))
        zeros=rng.normal(size=6)*.04
        effective,home=absorb_base_and_zeros(screws,zeros,base,flange,tcp)
        for q in rng.uniform(-2,2,(30,6)):
            physical=base@screw_fk(screws,q+zeros,flange)@tcp
            np.testing.assert_allclose(screw_fk(effective,q,home),physical,atol=1e-12)
        self.assertGreater(np.linalg.norm(home@tcp-home),.05)

    def test_spatial_log_and_shapley(self):
        rng=np.random.default_rng(41)
        t00=chart_exp(np.array([375,-196,220,.3,.5,.29]))
        generator=rng.normal(size=(9,4,6))*np.array([1,1,1,.01,.01,.01])
        generator[:,0]=0
        states=chart_exp(generator)@t00
        v,g,e=labels_from_states(states)
        np.testing.assert_allclose(v,generator,atol=1e-11)
        np.testing.assert_allclose(g+e,v[:,3],atol=1e-12)
        np.testing.assert_allclose(chart_exp(v)@t00,states,atol=1e-12)
        reverse=chart_log(np.linalg.inv(t00)@states[:,3])
        self.assertGreater(np.linalg.norm(reverse-v[:,3]),1)
        pure_geometry=states[:,[0,1,0,1]]
        _,_,zero=labels_from_states(pure_geometry)
        np.testing.assert_allclose(zero,0,atol=1e-12)

    def test_static_self_payload_once_and_stability(self):
        transform=np.broadcast_to(np.eye(4),(6,4,4)).copy()
        directions=np.tile([0,1,0],(6,1))
        origins=np.zeros((6,3))
        mass=np.arange(1.,7.)
        com=np.array([[1.,0,0]]*6)
        q0=gravity_torques(transform,directions,origins,mass,com,np.eye(4),np.array(0.),np.array([.25,0,0]),[0,0,-9.81])
        q1=gravity_torques(transform,directions,origins,mass,com,np.eye(4),np.array(2.),np.array([.25,0,0]),[0,0,-9.81])
        np.testing.assert_allclose(q0,9.81*np.cumsum(mass[::-1])[::-1])
        np.testing.assert_allclose(q1-q0,9.81*.25*2)
        d,replay=solve_static(lambda v:q1-.2*v,np.eye(6)*4000,(6,))
        np.testing.assert_allclose(4000*d,q1-.2*d,atol=1e-7)
        self.assertGreater(replay["scaled_tangent_min_eigenvalue"],0)
        with self.assertRaises(ArithmeticError):
            solve_static(lambda v:2*v,np.eye(6),(6,))


class Fields(unittest.TestCase):
    def test_limits_and_periodic_coordinates(self):
        modes=("periodic","multi_turn","finite","finite","finite","finite")
        lo=np.array([-np.inf,-4*np.pi,0,-1,-1,-1])
        hi=np.array([np.inf,4*np.pi,2,1,1,1])
        a=np.array([.1,.4,.8,0,.1,.3])
        b=a.copy();b[0]+=2*np.pi
        c=b.copy();c[1]+=2*np.pi
        rows=coordinates(np.stack([a,b,c]),lo,hi,modes)
        expanded=basis(rows,modes,np.zeros((1,6)),.4)
        np.testing.assert_allclose(expanded[0],expanded[1],atol=1e-14)
        self.assertGreater(np.linalg.norm(expanded[1]-expanded[2]),.5)
        self.assertEqual(expanded.shape[1],24+60+1)
        with self.assertRaises(ValueError):
            coordinates(a,[0]*6,[1]*6,("unverified",)*6)

    def test_weighted_load_lift_and_projections(self):
        rng=np.random.default_rng(25)
        jac=rng.normal(size=(48,6,6,10))
        weights=np.array([.05,.1,.15,.2,.25,.25])
        avg=weighted_load_average(jac,weights)
        table=rng.normal(size=(48,13)); coef=rng.normal(size=(13,6))
        full=np.einsum("qldk,l,qd->k",jac,weights,table@coef)
        np.testing.assert_allclose(full,np.einsum("qdk,qd->k",avg,table@coef),atol=1e-12)
        result=overlap(avg,table,coef,avg.copy(),table.copy())
        centered=avg-avg.mean(axis=0)
        for p in ("point","coefficient"):
            ref=result[f"{p}_reference"]
            np.testing.assert_allclose(np.einsum("qdk,qd->k",centered,ref),0,atol=1e-10)
            np.testing.assert_allclose(ref.mean(axis=0),0,atol=1e-12)
            np.testing.assert_allclose(ref,result[f"{p}_query"],atol=1e-12)


class Tasks(unittest.TestCase):
    def test_full_budget_and_unbalanced_eligible_counts(self):
        groups={q//10:tuple(range(q-q%10,q-q%10+10)) for q in range(400)}
        rows=[(q,m,r) for q in range(400) for m in range(6) for r in range(3)]
        eligible={q:[x for x in rows if x[0]==q] for q in range(400)}
        a,b=split_groups(groups,eligible,91)
        for source,query in ((a,b),(b,a)):
            sg={g:groups[g] for g in source}
            qids={q for g in query for q in groups[g]}
            order=nested_order(sg,[x for x in rows if x[0] not in qids],273)
            self.assertEqual(len(order),3600)
            digest=sha256(repr(order).encode()).digest()
            ignored=list(order)
            self.assertEqual(digest,sha256(repr(ignored).encode()).digest())
            previous=[]
            for budget in BUDGETS:
                s=order[:budget]
                self.assertEqual(len(s),budget)
                self.assertEqual(s[:len(previous)],previous)
                self.assertFalse(qids & {q for q,_,_ in s})
                self.assertEqual(coverage(s)["conditions"],budget)
                self.assertEqual(coverage(s)["loads"],6)
                previous=s
        with self.assertRaises(ValueError):
            split_groups({"a":(0,),"b":(1,)},{0:list(range(511)),1:list(range(2000))},91)
        self.assertEqual(len(split_groups({"a":(0,),"b":(1,)},{0:list(range(512)),1:list(range(512))},91)),2)
        with self.assertRaises(ValueError):
            split_groups({"a":(0,),"b":(1,)},{0:[1]*512,1:list(range(512))},91)

    def test_configuration_group_wrap_limits_and_neighbors(self):
        q=np.zeros((5,6))
        q[1,0]=2*np.pi
        q[2,1]=.01
        q[3,1]=.025
        q[4,1]=2*np.pi
        pair={frozenset((3,4))}
        groups,equivalent,near=configuration_groups(q,("periodic","multi_turn","finite","finite","finite","finite"),
                                                     np.ones(6),pair)
        self.assertEqual(len(groups),1)
        self.assertEqual(equivalent[0],equivalent[1])
        self.assertNotEqual(equivalent[0],equivalent[4])
        self.assertIn(frozenset((1,2)),near)
        self.assertNotIn(frozenset((0,3)),near)
        self.assertTrue(select_special("local",[2],[3],equivalence=equivalent,near=near,inverse_pairs=pair))
        self.assertTrue(select_special("inverse",[3],[4],equivalence=equivalent,near=near,inverse_pairs=pair))

    def test_specialized_acceptance_and_regular_leak_prevention(self):
        equivalence={"a":1,"b":2,"c":3,"alias_a":1}
        inverse={frozenset(("a","b"))}
        near={frozenset(("a","c")),frozenset(("a","alias_a"))}
        self.assertTrue(select_special("inverse",["a"],["b"],equivalence=equivalence,near=near,inverse_pairs=inverse))
        self.assertTrue(select_special("local",["a"],["c"],equivalence=equivalence,near=near,inverse_pairs=inverse))
        for other in ("b","c","alias_a"):
            with self.assertRaises(ValueError):
                select_special("regular",["a"],[other],equivalence=equivalence,near=near,inverse_pairs=inverse)
        with self.assertRaises(ValueError):
            select_special("local",["a"],["alias_a"],equivalence=equivalence,near=near,inverse_pairs=inverse)

    def test_truth_mask_serialization(self):
        public={k:False for k in PUBLIC_CATEGORIES}
        public["nominal_geometry"]=True
        row={"q_cmd_rad":[0.]*6,"nominal_tcp_xyz_mm":[0.,0.,1.],"nominal_tcp_quat_wxyz":[1,0,0,0],
             "nominal_chain":[],"nominal_flange":[],"nominal_tcp":[],"obs_xyz_mm":[.02,0,1.],"obs_quat_wxyz":[1,0,0,0],
             "mass_kg":0.,"com_flange_m":[0,0,0],"inertia_flange_kg_m2":[0,0,0],"support_id":"do not leak",
             "seed":11,"e_U":[.1]*6,"is_ood":True}
        mutation=copy.deepcopy(row)
        mutation.update(seed=21,e_U=[.2]*6,mass_kg=66,com_flange_m=[12,12,12],obs_quat_wxyz=[0,1,0,0])
        for support in (True,False):
            a=public_payload([row],public,support=support)
            b=public_payload([mutation],public,support=support)
            self.assertEqual(sha256(a).digest(),sha256(b).digest())
            self.assertNotIn(b"support_id",a)
            self.assertNotIn(b"obs_quat_wxyz",a)
        full=public.copy(); full["load"]=True
        a=json.loads(public_payload([row],full,support=True))
        self.assertEqual(a["rows"][0]["mass_kg"],0.)
        row.pop("com_flange_m")
        with self.assertRaises(ValueError):
            public_payload([row],full,support=True)

    def test_inverse_pair_on_a_real_usd_chain(self):
        snapshot=read_snapshot(ROOT/"evidence"/"usd_snapshot.json.gz")
        robot=next(m for m in snapshot["models"] if m["label"]=="UR5e")
        c=compile_chain(robot)
        bounds=np.deg2rad(np.array(robot["audit"]["limits"],float))
        def fk(q):
            return chain_frames(q,c["before"],c["axes"],c["after"])[0][-1]@c["flange"]
        one=np.array([.2,-1.3,1.5,-1.1,.8,.3])
        target=np.linalg.inv(fk(one))
        fitting=lambda q: chart_log(fk(q)@target)/[1000,1000,1000,1,1,1]
        rng=np.random.default_rng(83)
        solutions=[]
        for guess in rng.uniform(-2.8,2.8,(12,6)):
            two=least_squares(fitting,guess,bounds=(bounds[:,0],bounds[:,1]),
                              max_nfev=140,ftol=1e-12,xtol=1e-12,gtol=1e-12).x
            fit=fitting(two)
            if np.linalg.norm(fit[:3])<.002 and np.linalg.norm(fit[3:])<np.deg2rad(.5):
                separation=np.linalg.norm(axis_delta(one,two,("multi_turn",)*6)/(bounds[:,1]-bounds[:,0]))
                if separation>.25:
                    solutions.append((two,fit));break
        self.assertTrue(solutions)
        self.assertTrue(select_special("inverse",["one"],["two"],equivalence={"one":1,"two":2},
                                       near=set(),inverse_pairs={frozenset(("one","two"))}))


class Assets(unittest.TestCase):
    def test_full_inventory_and_split(self):
        snapshot=read_snapshot(ROOT/"evidence"/"usd_snapshot.json.gz")
        groups,_=analyze(snapshot)
        self.assertEqual((len(groups[False]),len(groups[True])),(71,79))
        plan=json.loads((ROOT/"split_manifest.json").read_text(encoding="utf8"))
        id_keys={r["structure"] for r in plan["models"] if r["partition"]=="ID"}
        ood_keys={r["structure"] for r in plan["models"] if r["partition"]=="OOD"}
        self.assertFalse(id_keys&ood_keys)
        self.assertEqual(sum(plan["summary"]["observations_by_role"].values()),113760000)
        self.assertEqual(plan["summary"]["v4_limit_inclusive_groups"],80)
        self.assertEqual(plan["summary"]["unique_child_seeds"],126400)
        other=set()
        for model in plan["models"]:
            current={i for ids in model["installations_by_role"].values() for i in ids}
            self.assertEqual(len(current),200)
            for i in current:
                identity=(model["signature"],i)
                self.assertNotIn(identity,other)
                other.add(identity)


if __name__=="__main__":
    unittest.main()

