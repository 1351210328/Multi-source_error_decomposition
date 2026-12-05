"""Small JSON fixtures only. No arrays, weights, installation data or model imports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import export_pilot_choices as export
from scripts.summarize_neural_readiness import config_hash, sha, write


class ChoiceExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.plan = self.root / "plan.json"
        self.run = self.root / "run"
        paths = {kind:{stage:f"{stage}{kind}/result.json" for stage in ("screen", "refine", "loo")}
                 for kind in "BEGF"}
        write(self.plan, dict(run="run", choices=paths, gate="gate/result.json"))
        self.protocol = export.load(export.PROTOCOL)
        self.values = list(range(196))

    def result(self, name, value, **extra):
        parent = self.run / name
        parent.mkdir(parents=True)
        write(parent / "result.json", value)
        receipt = dict(result_sha256=sha(parent / "result.json"), commit="test", fingerprint="mock",
                       protocol=sha(export.PROTOCOL), seed=17, status="complete")
        receipt.update(extra)
        write(parent / "receipt.json", receipt)
        return receipt["result_sha256"]

    def decisions(self, kind, manual=False):
        stages = {}
        for n in (3, 6):
            configs = [dict(model=kind, epochs=n, hidden=64+i) for i in range(4)]
            keys = [config_hash(cfg) for cfg in configs]
            for cfg, key in zip(configs, keys, strict=True):
                directory = self.run / "trials" / key
                directory.mkdir(parents=True)
                write(directory / "config.json", dict(config=cfg, seed=17, commit="test"))
            stages[n] = dict(selected=keys[:2 if n == 3 else 1], review=[],
                             evidence=[dict(scores={k:self.values for k in keys})])
        self.result("screen" + kind, dict(decision=stages[3], next=configs))
        final = dict(decision=stages[6], candidate=configs[0])
        meta = {}
        if manual:
            raw = dict(stages[6], selected=[], review=keys)
            original = self.result("original" + kind, dict(decision=raw, next=[]))
            meta.update(approval_sha256="digest", original_sha256=original)
            final.update(resolution=dict(original=f"original{kind}/result.json", approval_sha256="digest",
                                         approval="private_attestation"))
        selection = self.result("refine" + kind, final, **meta)
        return keys[0], selection

    def trajectory(self, key, epochs=6):
        root = self.run / "trials" / key
        for n in range(1, epochs+1):
            folder = root / f"epoch_{n:03}_abc"
            folder.mkdir()
            report = dict(train_probe=1/n, monitor=self.values, monitor_seconds=7, count=424)
            if n == 6:
                report.update(full=self.values, full_seconds=33, count=2120, params=101,
                              median_latency=[.01]*13, cross=dict(count=424, monitor=self.values,
                                                                 monitor_seconds=8))
            write(folder / "report.json", report)
            files = {"report.json":sha(folder / "report.json"), "full.npz":"opaque"}
            for mode in ("X6a", "X6b"):
                (folder / mode).mkdir()
                ledger = folder / mode / "ledger.json"
                write(ledger, dict(installations=212, requests=5512, seconds=12, status="complete"))
                files[f"{mode}/ledger.json"] = sha(ledger)
                files[f"{mode}/stats.json"] = "opaque"
            for branch in export.FOLDS:
                files[branch + ".pt"] = "opaque"
                path = folder / (branch + ".json")
                write(path, dict(epoch=n, failed=0, invalid=0, tasks=dict(full=424), sha256="opaque",
                                 losses=dict(loss=1/n), update_count=53, learning_rate=.0001,
                                 gradient_norm=.3, parameter_change=.2, elapsed_s=10, gpu_peak_bytes=45))
                files[path.name] = sha(path)
            write(root / f"completed_{n:03}.json", dict(path=folder.name, files=files))
        return files

    def test_manual_choice_and_paired_summary(self):
        key, selection = self.decisions("B", manual=True)
        files = self.trajectory(key)
        panel = dict(installations=53, total_complement_fits=[233, 789], total_center_worker_s=[2, 8],
                     loo_minus_five=[[i, 1.] for i in range(13)])
        self.result("looB", dict(model="B", methods=["five_fold","leave_one_command_out"],
                                 budgets=self.protocol["budgets"], loo_per_model=1, checkpoints=files,
                                 seconds=22, workers=3, paired_sha256="digest", columns=["folds","center_s"],
                                 Train=panel, Validation=panel, keys=["private_install"]), selection=selection)
        out = self.root / "out" / export.FILENAME
        snapshot = export.export(self.plan, out)
        model = snapshot["families"]["B"]
        self.assertEqual(model["status"], "COMPLETE", model)
        self.assertEqual(model["refine"]["approval_sha256"], "digest")
        self.assertEqual(model["full"], list(range(14)))
        self.assertEqual(model["main_total_s"], 60)
        self.assertEqual(model["shadows_total_s"], 180)
        self.assertEqual(model["loo"]["Validation"]["mean_loo_minus_five"], [6., 1.])
        self.assertEqual(model["formal"]["config"]["epochs"], 60)
        self.assertEqual(model["formal"]["seeds"], [17, 29, 43])
        self.assertNotIn("private", out.read_text())
        self.assertEqual(snapshot["families"]["E"]["status"], "PENDING")
        with self.assertRaises(FileExistsError):
            export.export(self.plan, out.parent)

    def test_exit_partial_and_tamper(self):
        key, selection = self.decisions("F")
        self.trajectory(key)
        comparison = dict(checkpoint="opaque", promote=False, kl_per_dim=[.01]*3, loading=[.1]*3,
                          improved=False, harmed=True, require_F7=False)
        self.result("gate", dict(candidate_sha256=key, status="exit", missing=[], comparisons=[comparison]),
                    selection=selection, status="exit")
        partial, _ = self.decisions("E")
        self.trajectory(partial, 2)
        damaged, _ = self.decisions("G")
        self.trajectory(damaged, 3)
        (self.run / "trials" / damaged / "epoch_002_abc/main.json").write_text("{}")
        families = export.export(self.plan, self.root / "reports")["families"]
        self.assertEqual(families["F"]["status"], "EXIT")
        self.assertNotIn("formal", families["F"])
        self.assertEqual(families["E"]["status"], "PENDING")
        self.assertEqual(len(families["E"]["trajectory"]), 2)
        self.assertEqual(families["G"]["status"], "INVALID")

    def test_unresolved_front(self):
        keys = [str(i)*64 for i in range(4)]
        decision = dict(selected=[], review=keys, evidence=[dict(scores={k:self.values for k in keys})])
        self.result("screenB", dict(decision=decision))
        model = export.export(self.plan, self.root / "reports")["families"]["B"]
        self.assertEqual(model["screen"]["status"], "OWNER_REVIEW")
        self.assertEqual(model["status"], "PENDING")
        self.assertNotIn("formal", model)
