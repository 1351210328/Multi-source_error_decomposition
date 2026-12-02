import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from parameter_review import REQUIRED, ROOT, ProductionBlocked, make_protocol, reviewed_state
from assemble_inventory import inventory, registry


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for name in REQUIRED:
            source=ROOT/name
            if name=="regression_test_report.md" and not source.exists():
                (self.root/name).write_text("test receipt",encoding="utf8")
            else:
                shutil.copyfile(source,self.root/name)
        self.config=self.root/"proposal.json"
        self.config.write_text(json.dumps(make_protocol(self.root)),encoding="utf8")

    def test_review_without_owner(self):
        self.assertEqual(reviewed_state(self.config),"TECHNICALLY_VALIDATED")
        with self.assertRaises(ProductionBlocked):
            reviewed_state(self.config,self.root/"absent.json")

    def test_status_and_parameter_tamper(self):
        for key,value in (("parameter_status","SYNTHETIC_APPROVED"),("parameters",{}),
                          ("full_production","PASS")):
            state=make_protocol(self.root)
            state[key]=value
            self.config.write_text(json.dumps(state),encoding="utf8")
            with self.assertRaises(ProductionBlocked):
                reviewed_state(self.config)

    def test_modified_output_digest_blocks(self):
        with (self.root/"parameter_inventory.csv").open("ab") as f:
            f.write(b"\n")
        with self.assertRaises(ProductionBlocked):
            reviewed_state(self.config)

    def test_non_passing_numerics_fail_even_on_reissue(self):
        p=self.root/"ard_axis_metrics.csv"
        p.write_bytes(p.read_bytes().replace(b"PASS",b"FAIL",1))
        with self.assertRaises(ValueError):
            make_protocol(self.root)

    def test_registry_referential_integrity(self):
        data=inventory()
        ids={r["id"] for r in registry()}
        self.assertEqual(len({r["id"] for r in data}),len(data))
        for r in data:
            self.assertTrue(set(r["evidence_ids"].split("/"))<=ids,r["id"])
            self.assertTrue(all(str(v) for v in r.values()))

