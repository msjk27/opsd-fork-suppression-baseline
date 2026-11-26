import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.teacher_context_report import IncompleteEvaluation, make_report, read_rollouts


class TeacherContextReportTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan_path = self.root / "plan.json"
        self.runs = [
            {"run_id": name, "context": context, "mask": mask, "model": str(self.root / name / "model")}
            for name, context, mask in (
                ("base", "base", "base"), ("vanilla", "full", "vanilla"),
                ("matched", "full", "decision_matched"), ("paragraph", "full", "decision"),
            )
        ]
        self.settings = {
            "datasets": ["aime24", "aime25"], "expected_questions": {"aime24": 1, "aime25": 2},
            "seeds": [1, 2], "num_generation": 2, "max_tokens": 8,
            "output_root": str(self.root / "eval"),
        }
        self.plan_path.write_text(json.dumps({"eval": self.settings, "runs": self.runs}), encoding="utf-8")

    def write_seed(self, run, dataset, seed, labels):
        path = self.root / "eval" / run["run_id"] / dataset / f"seed-{seed}" / f"{dataset}-temp_0.6-top_p_0.95.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as output:
            for index, label in enumerate(labels):
                qid, sid = divmod(index, self.settings["num_generation"])
                row = {
                    "question_id": qid, "generation_id": sid, "question": f"{dataset} question {qid}",
                    "is_correct": label, "dataset": dataset, "seed": seed, "model_name": run["model"],
                }
                if seed == 2:
                    row["sample_id"] = sid
                output.write(json.dumps(row) + "\n")
        return path

    def write_state(self, run, dropped_frac, dropped_loss_share):
        checkpoint = Path(run["model"])
        checkpoint.mkdir(parents=True)
        log = {
            "mask/dropped_frac": dropped_frac, "mask/dropped_loss_share": dropped_loss_share,
            "mask/decision_frac": 0.02, "mask/decision_loss_share": 0.06,
        }
        (checkpoint / "trainer_state.json").write_text(json.dumps({"log_history": [log]}), encoding="utf-8")

    def test_per_problem_seed_pool_and_paired_differences(self):
        for run in self.runs:
            for seed in self.settings["seeds"]:
                self.write_seed(run, "aime24", seed, [True, seed == 1])
                correct = run["run_id"] in {"matched", "paragraph"}
                self.write_seed(run, "aime25", seed, [correct, correct, False, False])
        self.write_state(self.runs[2], 0.02, 0.057)
        self.write_state(self.runs[3], 0.02, 0.06)
        report = make_report(self.plan_path, bootstrap_draws=20)
        self.assertTrue(report["complete"])
        pooled = {row["run_id"]: row for row in report["rows"] if row["dataset"] == "pooled"}
        self.assertEqual(pooled["base"]["accuracy_pct"], 25)
        self.assertEqual(pooled["matched"]["samples"], 12)
        self.assertAlmostEqual(pooled["matched"]["delta_base_pp"], 100 / 3)
        self.assertAlmostEqual(pooled["matched"]["delta_vanilla_pp"], 100 / 3)
        matched = report["mask_diagnostics"]["runs"]["matched"]
        self.assertTrue(matched["vs_paragraph_run"]["within_10_percent"])
        self.assertAlmostEqual(matched["vs_own_paragraph_targets"]["relative_loss_residual"], -0.05)

    def test_partial_reporting_requires_every_seed_in_a_cell(self):
        self.write_seed(self.runs[0], "aime24", 1, [True, False])
        self.write_seed(self.runs[0], "aime24", 2, [True, False])
        self.write_seed(self.runs[0], "aime25", 1, [True, False])
        with self.assertRaisesRegex(IncompleteEvaluation, "Expected 4 graded samples, found 2"):
            make_report(self.plan_path, bootstrap_draws=20)
        report = make_report(self.plan_path, allow_partial=True, bootstrap_draws=20)
        self.assertFalse(report["complete"])
        self.assertEqual([(row["run_id"], row["dataset"]) for row in report["rows"]], [("base", "aime24")])

    def test_duplicate_samples_are_rejected(self):
        path = self.write_seed(self.runs[0], "aime24", 1, [True, False])
        path.write_text(path.read_text(encoding="utf-8") * 2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate question/sample ID"):
            read_rollouts(path, "aime24", 1, 1, 2, self.runs[0]["model"])


if __name__ == "__main__":
    unittest.main()
