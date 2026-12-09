"""Factual-report regression tests; synthetic summaries only."""
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_production_completion_report import completion_decision, render_report


class CompletionReportTests(unittest.TestCase):
    def fixture(self):
        audit = dict(status="PASS", completeness_status="PASS", mode="full_checksums_and_npz_readback",
                     missing_count=0, failure_count=0, extra_count=0, run_identity_errors=[],
                     valid_installations=13000, expected_installations=13000,
                     actual_conditions=31200000, expected_conditions=31200000,
                     actual_observations=93600000, expected_observations=93600000,
                     source_gates=dict(G_mean=True, R_mean=True, R_cap=True, all_65_models=True),
                     code_commit="abc", protocol_sha256="p")
        finish = dict(status="PASS", returncode=0, git_commit="abc",
                      started_at_utc="2026-12-02T09:00:00Z", ended_at_utc="2026-12-02T10:00:00Z")
        return audit, dict(passed=13000, failed=[], elapsed_s=3597, workers=48), finish

    def test_missing_installation_blocks_full_success_even_when_sources_pass(self):
        audit, run, finish = self.fixture()
        self.assertEqual(completion_decision(audit, run, finish)[0], "PASS")
        audit.update(missing_count=1, valid_installations=12999,
                     actual_conditions=31197600, actual_observations=93592800)
        self.assertEqual(completion_decision(audit, run, finish)[0], "INCOMPLETE")
        # Also reject a failed primary attempt even if supplied audit totals claim success.
        audit, run, finish = self.fixture()
        run["failed"] = [dict(model="synthetic", slot=30, error="quota")]
        self.assertEqual(completion_decision(audit, run, finish)[0], "INCOMPLETE")

    def test_report_numbers_come_from_supplied_evidence(self):
        audit, run, finish = self.fixture()
        audit.update(missing_count=1, valid_installations=12999,
                     actual_conditions=31197600, actual_observations=93592800)
        protocol = dict(parameters=dict(alpha=.00061875, beta_rad=.000225, dref_rad=.002065))
        evidence = {"protocol": dict(path="approved.json", sha256="p")}
        diagnostic = dict(protocol_sha256="p", dataset_shards_written=False)
        text, status = render_report(audit, run, finish, protocol, {}, diagnostic, evidence)
        self.assertEqual(status, "INCOMPLETE")
        self.assertIn("93,592,800", text)
        self.assertIn("12,999", text)
        self.assertIn("主批结束不等于正式全量成功", text)
        self.assertIn("3,597", text)
        self.assertIn("3600", text)
        self.assertNotIn("正式全量验收状态：**PASS**", text)


if __name__ == "__main__":
    unittest.main()
