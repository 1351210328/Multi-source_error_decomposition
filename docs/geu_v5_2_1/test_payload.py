import json
import unittest
from collections import Counter
from copy import deepcopy

import numpy as np
from field_cases import models, ROOT
from payload_supplement import candidate_rating
from elastic_ranges import candidate_ranges


class SupplementalPayloadTests(unittest.TestCase):
    def test_all_79_resolve_through_candidate_entry(self):
        rows=list(candidate_ranges())
        self.assertEqual(len({r["fk"] for r in rows}),79)
        self.assertEqual(Counter(r["status"] for r in rows),{"PASS":65,"BLOCKED":14})
        for row in rows:
            if row["status"] == "PASS":
                t=np.array(json.loads(row["T_bound_Nm"]))
                self.assertTrue(len(t)==6 and np.all(t>0))
                for level,angle in (("low",.003),("mid",.001),("high",.0003)):
                    for which,factor in (("lower",1/1.4),("center",1.),("upper",1.4)):
                        np.testing.assert_allclose(json.loads(row[f"{level}_K_{which}_Nm_per_rad"]),factor*t/angle)
            else:
                self.assertTrue(row["reason"])
                self.assertFalse(row["mid_K_center_Nm_per_rad"])

    def test_alias_forged_digest_and_fk_rejected(self):
        group,model = next((g,m) for g,m in models() if m["label"]=="Syncro 5")
        stage={"source_sha256":model["asset_sha256"],"path":model["path"]}
        self.assertEqual(candidate_rating(model,group,stage),5.)
        with self.assertRaisesRegex(ValueError,"Missing historical"):
            candidate_rating(model,group,stage,historical_only=True)
        clone=deepcopy(model)
        clone["asset_sha256"]="0"*64
        clone["audit"]["sha"]=clone["asset_sha256"]
        with self.assertRaisesRegex(ValueError,"pinned"):
            candidate_rating(clone,group,dict(stage,source_sha256=clone["asset_sha256"]))
        with self.assertRaisesRegex(ValueError,"pinned"):
            candidate_rating(model,dict(group,signature="forged"),stage)
        alias_group = next(g for g,_ in models() if g["aliases"])
        alias = next(p for p in alias_group["all_members"] if p!=alias_group["path"])
        with self.assertRaisesRegex(ValueError,"pinned"):
            candidate_rating(dict(model,path=alias),dict(group,path=alias),dict(stage,path=alias))

