import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from copy import deepcopy
from hashlib import sha256
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from asset_catalog import read_snapshot,compile_chain
from geu_v5.mass import (MovingMass,aggregate_mass,explicit_torques,flange_point,
                         inspect_mass,potential_energy,require_complete_mass)
from geu_v5.physics import chain_frames,gravity_torques
from geu_v5.production import check_state,require_production,ProductionBlocked,FILES,CHECKS,EVIDENCE,PARAMETERS
from geu_v5.profiles import allocate
from geu_v5.repeats import repetition_order
from geu_v5.sampling import inverse_solution,fk
from geu_v5.tasks import BUDGETS,nested_order

HERE=Path(__file__).resolve().parents[1]
REVIEW=HERE.parent/"geu_v5_1"


class MassRegression(unittest.TestCase):
    def analytic_case(self):
        I=np.eye(4)
        before=np.repeat(I[None],6,axis=0)
        after=before.copy()
        axes=np.repeat([[0.,1.,0.]],6,axis=0)
        return before,axes,after

    def test_fixed_motion_and_aggregation_conserve_mass_com(self):
        before,axes,after=self.analytic_case()
        b,a,o=chain_frames(np.zeros(6),before,axes,after)
        g=np.array([0,0,-10.])
        parent=MovingMass("parent",0,2.,np.array([.5,0,0]))
        attached=MovingMass("fixed",0,3.,np.array([.9,0,0]))
        terms=[parent,attached]
        mass,com=aggregate_mass(terms)
        self.assertEqual(mass.sum(),5.)
        assert_allclose(mass[0]*com[0], [3.7,0,0], atol=1e-12)
        q=explicit_torques(b,a,o,terms,g)
        assert_allclose(q,[37,0,0,0,0,0],atol=1e-12)
        aggregate=gravity_torques(b,a,o,mass,com,b[-1],np.array(0.),np.zeros(3),g)
        assert_allclose(q,aggregate,atol=1e-12)
        h=np.array([1e-6,0,0,0,0,0])
        u1=potential_energy(chain_frames(h,before,axes,after)[0],terms,g)
        u0=potential_energy(chain_frames(-h,before,axes,after)[0],terms,g)
        self.assertAlmostEqual(-(u1-u0)/2e-6,37,places=7)
        with self.assertRaises(ValueError):
            aggregate_mass([parent,parent])

    def test_source_extra_and_missing_gate(self):
        ms=read_snapshot(HERE/"evidence/usd_snapshot.json.gz")["models"]
        novel=next(m for m in ms if m["label"]=="COBOTTA PRO 1300")
        t={x["path"]:x for x in map(json.loads,(REVIEW/"stage_mass.jsonl").read_text().splitlines())}
        rows,terms=inspect_mass(novel,t[novel["path"]])
        addon=next(q for q in rows if q["path"].endswith("onrobot_rg6_base_link"))
        self.assertTrue(addon["fixed_satellite"])
        self.assertEqual(addon["affected_joints"], list(range(1,7)))
        self.assertGreater(addon["mass_kg"],0)
        self.assertEqual(len(terms),7)
        self.assertEqual(sum(r["decision"]=="blocked_attachment_state" for r in rows),6)
        self.assertEqual(sum(r["decision"]=="excluded_static_base" for r in rows),2)
        with self.assertRaises(ValueError):
            require_complete_mass(rows,terms)
        ur=next(m for m in ms if m["label"]=="UR5e")
        rows,terms=inspect_mass(ur,t[ur["path"]])
        self.assertEqual(len(terms),6)
        self.assertGreater(require_complete_mass(rows,terms)[0].sum(),16)
        with self.assertRaises(ValueError):
            require_complete_mass(*inspect_mass(ur))

    def test_stage_meters_kg_inertia_and_tool_are_separate(self):
        m=next(m for m in read_snapshot(HERE/"evidence/usd_snapshot.json.gz")["models"] if m["label"]=="UR5e")
        c=compile_chain(m);m=deepcopy(m)
        m["usd"]["meters_per_unit"]=.01
        s={"kilograms_per_unit":2, "bodies":{r["path"]:{} for r in m["body_properties"]}}
        rows,terms=inspect_mass(m,s)
        self.assertAlmostEqual(aggregate_mass(terms)[0].sum(),33.9877995253,places=7)
        tool=flange_point("external tool",.5,[.01,0,0],c["flange"])
        self.assertAlmostEqual(aggregate_mass([*terms,tool])[0].sum()-aggregate_mass(terms)[0].sum(),.5)
        self.assertEqual(tool.owner,5)
        terminal=next(p for p in m["body_properties"] if p["path"]==m["usd"]["tip"])
        terminal["DiagonalInertia"]=None
        self.assertAlmostEqual(require_complete_mass(*inspect_mass(m,s))[0].sum(),33.9877995253,places=7)
        terminal["CenterOfMass"]=None
        with self.assertRaises(ValueError):
            require_complete_mass(*inspect_mass(m,s))


class RepeatProfileRegression(unittest.TestCase):
    def test_repeat_order_coverage_and_baseline_isolation(self):
        group={i:[i] for i in range(200)}
        rows=[(i,l,r) for i in group for l in range(6) for r in range(3)]
        main=nested_order(group,rows,71)
        for repeat in (1,2,3):
            a=repetition_order(group,rows,71,repeat)
            b=repetition_order(group,list(reversed(rows)),71,repeat)
            self.assertEqual(a,b)
            self.assertEqual(len(a),1200*repeat)
            previous=[]
            for budget in BUDGETS:
                q=a[:budget]
                self.assertEqual(q[:len(previous)],previous)
                self.assertEqual(len(set(q)),budget)
                self.assertEqual(len({x[:2] for x in q}),math.ceil(budget/repeat))
                self.assertEqual(sum(x[0]>=200 for x in q),0)
                previous=q
        self.assertEqual(main,nested_order(group,rows,71))
        self.assertEqual(main[:512],repetition_order(group,rows,71,1)[:512])

    def test_scoped_profile_allocation(self):
        plan=json.loads((HERE/"split_manifest.json").read_text(encoding="utf8"))
        model=next(m for m in plan["models"] if m["partition"]=="ID")
        common=dict(kinematic_model_id=model["signature"],structural_cluster_id=model["structure"],
                    partition=model["partition"],production_eligible=True)
        a=dict(common,physical_profile_id="a");b=dict(common,physical_profile_id="b")
        self.assertEqual(allocate(model,[]),{})
        x=allocate(model,[a,b])
        self.assertEqual(x,allocate(model,[b,a]))
        self.assertEqual(len(x),200)
        for role,slots in model["installations_by_role"].items():
            self.assertLessEqual(abs(sum(x[i]=="a" for i in slots)-sum(x[i]=="b" for i in slots)),1,role)
        with self.assertRaises(ValueError):
            allocate(model,[a,dict(b,partition="OOD")])


class Admission(unittest.TestCase):
    def example(self):
        return dict(mode="production",diagnostic_parameters=False,
            gates={x:"PASS" for x in "ABC"},
            parameters={p:{"value":{"bound":1.},"grade":"A","record":"verified"} for p in PARAMETERS},
            checks={p:"PASS" for p in CHECKS},
            approved_profiles=[dict(kinematic_model_id="fk",structural_cluster_id="structure",partition="ID",
                production_eligible=True,physical_profile_id="p",evidence={e:"B" for e in EVIDENCE})],
            file_sha256={f:"wrong digest" for f in FILES})

    def test_missing_null_fixture_leak_and_regression_deny(self):
        c=self.example()
        self.assertEqual(check_state(c),[])
        for key in PARAMETERS:
            trial=deepcopy(c)
            trial["parameters"][key]["value"]=None
            self.assertTrue(check_state(trial))
            trial["parameters"][key].update(value=17,grade="D")
            self.assertTrue(check_state(trial))
        for key in CHECKS:
            trial=deepcopy(c);trial["checks"][key]="FAIL"
            self.assertTrue(check_state(trial))
        trial=deepcopy(c)
        trial["approved_profiles"].append(dict(trial["approved_profiles"][0],partition="OOD",physical_profile_id="p2"))
        self.assertTrue(any("crosses" in x for x in check_state(trial)))

    def test_current_release_deny_and_digest_tampering(self):
        real=REVIEW/"production_readiness.json"
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            with self.assertRaisesRegex(ProductionBlocked,"gate B"):
                require_production(d,real,d/"no-owner-approval")
            proof=d/"proof"
            proof.write_text(json.dumps(self.example()))
            for f in FILES:
                (d/f).write_text("fake")
            with self.assertRaisesRegex(ProductionBlocked,"hash mismatch"):
                require_production(d,proof,d/"no-owner-approval")
            proof.write_text('{"wrong": NaN}')
            with self.assertRaisesRegex(ProductionBlocked,"Malformed"):
                require_production(d,proof,d/"no-owner-approval")

    def test_positive_technical_fixture_still_needs_trusted_owner(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp);proof=d/"proof"; auth=d/"approval"
            state=self.example()
            for f in FILES:
                (d/f).write_text("{}")
            (d/"split_manifest.json").write_text(json.dumps({"models":[{"signature":"fk","structure":"structure",
                "partition":"ID","installations_by_role":{"Train":[0]}}]}))
            (d/"physical_profile_mapping.csv").write_text("kinematic_model_id,structural_cluster_id,partition,physical_profile_id,production_eligible\nfk,structure,ID,p,True\n")
            state["file_sha256"]={f:sha256((d/f).read_bytes()).hexdigest() for f in FILES}
            proof.write_text(json.dumps(state))
            auth.write_text(json.dumps({"owner_key":"self-declared",
                "assertion":{"scope":"geu-v5.1-full-production","valid_until":"2100-01-01T00:00:00+00:00",
                "readiness_sha256":sha256(proof.read_bytes()).hexdigest()},"signature":"c2VsZg=="}))
            with self.assertRaisesRegex(ProductionBlocked,"frozen v5"):
                require_production(d,proof,auth)
            with patch("geu_v5.production.FROZEN_SPLIT_SHA256",state["file_sha256"]["split_manifest.json"]):
                with self.assertRaisesRegex(ProductionBlocked,"signed project-owner"):
                    require_production(d,proof,auth)

if __name__=="__main__":
    unittest.main()

