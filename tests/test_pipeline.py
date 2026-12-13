import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pipeline import stages
from pipeline.quality import dataset, decision, score
from router.files import check_id, home, read, sha, write
from router.model import check_text, load_release, predict, train


class ModelTests(unittest.TestCase):
    def test_contract(self):
        for value in (None, 34, {}, "0 1 ?", "", "  ", "д" * 501, "раз\x00два", "а\u200bб"):
            with self.assertRaises(ValueError):
                check_text(value)
        self.assertEqual(len(check_text("а" * 500)), 500)
        for execution in ("../other", "", "a/b", "/absolute", "a" * 65):
            with self.assertRaises(ValueError):
                check_id(execution)

    def test_reproducibility(self):
        data, cases = dataset()
        self.assertEqual((len(data), len(cases)), (80, 20))
        reports = [score(train(data, "candidate"), cases) for _ in range(2)]
        answers = [[(r["id"], r["label"], r["confidence"]) for r in x["predictions"]] for x in reports]
        self.assertEqual(answers[0], answers[1])
        self.assertEqual(reports[0]["total"], 16)
        self.assertTrue(decision(reports[0])["passed"])

    def test_gate_thresholds(self):
        data, cases = dataset()
        report = score(train(data, "baseline"), cases)
        self.assertEqual(report["correct"], 13)
        self.assertTrue(decision(report)["passed"])
        self.assertFalse(decision({**report, "accuracy": 12 / 16})["passed"])
        self.assertFalse(decision({**report, "invalid_rejection": 0.75})["passed"])
        report["recall"]["order"] = 0.25
        self.assertFalse(decision(report)["passed"])


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"ROUTER_HOME": root}))

    def test_blocked_run_cannot_publish(self):
        stages.run("stable", "good")
        old = sha(home() / "active.json")
        with self.assertRaises(stages.Blocked):
            stages.run("regression", "bad")
        with self.assertRaises(stages.Blocked):
            stages.publish("regression", "bad")
        self.assertFalse((home() / "releases/bad").exists())
        self.assertEqual(old, sha(home() / "active.json"))

    def test_no_skip_or_reuse_of_id(self):
        stages.prepare("candidate", "new")
        with self.assertRaises(ValueError):
            stages.prepare("stable", "new")
        stages.evaluate("candidate", "new")
        with self.assertRaises(FileNotFoundError):
            stages.publish("candidate", "new")
        self.assertFalse((home() / "active.json").exists())

    def test_replay_and_rollback(self):
        before = stages.run("stable", "backup")
        after = stages.run("candidate", "current")
        self.assertEqual(after, stages.run("candidate", "current"))
        self.assertEqual(before, stages.publish("stable", "backup"))
        self.assertEqual(load_release()[1], after)
        stages.activate("backup")
        model, meta = load_release()
        self.assertEqual(meta, before)
        self.assertEqual(predict(model, "Хочу вернуть деньги за курс")["label"], "refund")
        with self.assertRaises(FileNotFoundError):
            stages.activate("unknown")
        self.assertEqual(load_release()[1], before)

    def test_changed_report_before_validation(self):
        stages.prepare("regression", "bad")
        stages.evaluate("regression", "bad")
        path = home() / "runs/bad/report.json"
        report = read(path)
        report["accuracy"] = 1.0
        report["recall"] = dict.fromkeys(report["recall"], 1.0)
        write(path, report)
        with self.assertRaises(ValueError):
            stages.validate("regression", "bad")
        self.assertFalse((home() / "runs/bad/gate.json").exists())

    def test_changed_report_after_validation(self):
        stages.prepare("candidate", "test")
        stages.evaluate("candidate", "test")
        stages.validate("candidate", "test")
        path = home() / "runs/test/report.json"
        write(path, {**read(path), "accuracy": 1})
        with self.assertRaises(stages.Blocked):
            stages.publish("candidate", "test")

    def test_corrupt_published_files(self):
        stages.run("candidate", "test")
        folder = home() / "releases/test"
        path = folder / "release.json"
        original = read(path)
        write(path, {**original, "version": "another"})
        with self.assertRaises(ValueError):
            stages.activate("test")
        write(path, original)
        (folder / "model.joblib").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            load_release()
