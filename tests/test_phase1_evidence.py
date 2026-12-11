from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_phase1_evidence as evidence
import summarize_seed_robustness as robustness


class Phase1EvidenceTests(unittest.TestCase):
    def setUp(self):
        workspace = self.enterContext(TemporaryDirectory())
        self.root = Path(workspace) / "evidence"
        copytree(evidence.EVIDENCE, self.root)
        self.enterContext(patch.object(evidence, "EVIDENCE", self.root))

    def test_rejects_missing_noise_condition_even_if_trial_coverage_matches(self):
        path = self.root / "model-comparison/noise_validation.json"
        noisy = json.loads(path.read_text(encoding="utf-8"))
        level = noisy["snr_db"].pop()
        for key in ("trials", "summary"):
            noisy[key] = [row for row in noisy[key] if row["snr_db"] != level]
        path.write_text(json.dumps(noisy), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Wrong frozen noise conditions"):
            evidence.verify()

    def test_rejects_wrong_validation_patient_support(self):
        path = self.root / "split/support.csv"
        content = path.read_text(encoding="utf-8")
        path.write_text(content.replace("validation,class,Q,6,2", "validation,class,Q,6,3"),
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Wrong audited class support for validation"):
            evidence.verify()

    def test_rejects_changed_source_audit(self):
        path = self.root / "audit/records.csv"
        with path.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Audit hash mismatch"):
            evidence.verify()

    def test_rejects_changed_training_seed_summary(self):
        path = self.root / "model-comparison/training-seed-summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["noise_trial_wins"]["cnn"] -= 1
        path.write_text(json.dumps(summary), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Training-seed summary differs"):
            evidence.verify()

    def test_seed_summary_recomputes_source_macro_f1(self):
        path = self.root / "model-comparison/linux-cpu/noise_validation.json"
        noise = json.loads(path.read_text(encoding="utf-8"))
        noise["trials"][0]["macro_f1"] += 0.01
        path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Wrong noise macro-F1"):
            evidence.verify()

    def test_seed_summary_recomputes_all_source_metrics(self):
        path = self.root / "model-comparison/linux-cpu/noise_validation.json"
        noise = json.loads(path.read_text(encoding="utf-8"))
        noise["trials"][0]["accuracy"] += 0.01
        path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Wrong noise accuracy"):
            evidence.verify()

    def test_seed_summary_links_clean_and_noise_metadata(self):
        directory = self.root / "model-comparison/linux-cpu"
        clean_path = directory / "validation.json"
        clean = json.loads(clean_path.read_text(encoding="utf-8"))
        clean["manifest_sha256"] = "0" * 64
        clean_path.write_text(json.dumps(clean), encoding="utf-8")
        noise_path = directory / "noise_validation.json"
        noise = json.loads(noise_path.read_text(encoding="utf-8"))
        noise["reference_sha256"] = sha256(clean_path.read_bytes()).hexdigest()
        noise_path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Clean and noise differ in manifest_sha256"):
            evidence.verify()

    def test_seed_summary_rejects_changed_validation_support(self):
        path = self.root / "model-comparison/linux-cpu/noise_validation.json"
        noise = json.loads(path.read_text(encoding="utf-8"))
        trial = noise["trials"][0]
        trial["confusion"][0][0] += 1
        metrics, _ = robustness.matrix_metrics(trial["confusion"])
        trial.update(metrics)
        path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different validation support"):
            evidence.verify()

    def test_seed_summary_rejects_a_duplicate_paired_trial(self):
        path = self.root / "model-comparison/linux-cpu/noise_validation.json"
        noise = json.loads(path.read_text(encoding="utf-8"))
        noise["trials"].append(noise["trials"][0].copy())
        path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate paired trial"):
            evidence.verify()

    def test_seed_summary_rejects_an_unexpected_noise_condition(self):
        path = self.root / "model-comparison/linux-cpu/noise_validation.json"
        noise = json.loads(path.read_text(encoding="utf-8"))
        noise["trials"][0]["snr_db"] = 99
        path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Incomplete paired trial coverage"):
            evidence.verify()

    def test_reproduction_uses_trial_keys_and_ignores_serialization_details(self):
        run_dir = self.root.parent / "rerun"
        copytree(self.root / "model-comparison", run_dir)
        path = run_dir / "noise_validation.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        run["trials"].reverse()
        run["checkpoint_sha256"]["cnn"] = "different serialization"
        path.write_text(json.dumps(run), encoding="utf-8")
        evidence.verify(run_dir)

        row = run["trials"][0]["confusion"][0]
        row[0] += 1
        row[1] -= 1
        path.write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Noise rerun matrix differs"):
            evidence.verify(run_dir)

    def test_reproduction_rejects_training_augmentation_mismatch(self):
        run_dir = self.root.parent / "rerun"
        run_dir.mkdir()
        run = evidence.read_json("model-comparison/validation.json")
        run["training_augmentation"] = {"enabled": True, "probability": 0.5, "snr_db": [0, 6, 12, 24]}
        (run_dir / "validation.json").write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs in training augmentation"):
            evidence.verify(run_dir)

    def test_reports_clean_mismatch_before_requiring_noise_results(self):
        run_dir = self.root.parent / "rerun"
        run_dir.mkdir()
        run = evidence.read_json("model-comparison/validation.json")
        run["models"]["cnn"]["confusion"][0][0] -= 1
        (run_dir / "validation.json").write_text(json.dumps(run), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Clean rerun matrix differs for cnn"):
            evidence.verify(run_dir)

    def test_replay_can_compare_against_an_alternate_run_with_a_new_clean_file(self):
        archived = self.root / "model-comparison/linux-cpu-seed-20261128"
        recreated = self.root.parent / "rerun"
        copytree(archived, recreated)
        clean_path = recreated / "validation.json"
        clean = json.loads(clean_path.read_text(encoding="utf-8"))
        clean["models"]["cnn"]["median_ms"] *= 2
        clean["models"]["cnn"]["checkpoint_sha256"] = "0" * 64
        clean_path.write_text(json.dumps(clean), encoding="utf-8")
        noise_path = recreated / "noise_validation.json"
        noise = json.loads(noise_path.read_text(encoding="utf-8"))
        noise["reference_sha256"] = sha256(clean_path.read_bytes()).hexdigest()
        noise["checkpoint_sha256"]["cnn"] = "0" * 64
        noise_path.write_text(json.dumps(noise), encoding="utf-8")
        evidence.verify(recreated, audit_dir=archived)

        noise["checkpoint_sha256"]["cnn"] = "1" * 64
        noise_path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cnn: clean and noise checkpoints differ"):
            evidence.verify(recreated, audit_dir=archived)

        noise["reference_sha256"] = "2" * 64
        noise_path.write_text(json.dumps(noise), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Noise rerun references neither clean result"):
            evidence.verify(recreated, audit_dir=archived)

    def test_independent_audit_requires_the_hash_of_its_own_clean_run(self):
        run_dir = self.root.parent / "rerun"
        copytree(self.root / "model-comparison", run_dir)
        clean_path = run_dir / "validation.json"
        clean = json.loads(clean_path.read_text(encoding="utf-8"))
        clean["platform"] = "different CPU environment"
        clean_path.write_text(json.dumps(clean), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Noise evidence references a different clean run"):
            evidence.verify(audit_dir=run_dir)

        noise_path = run_dir / "noise_validation.json"
        noisy = json.loads(noise_path.read_text(encoding="utf-8"))
        noisy["reference_sha256"] = sha256(clean_path.read_bytes()).hexdigest()
        noise_path.write_text(json.dumps(noisy), encoding="utf-8")
        evidence.verify(audit_dir=run_dir)

    def test_rejects_noise_from_different_weights_when_clean_hash_is_known(self):
        run_dir = self.root / "model-comparison"
        clean_path = run_dir / "validation.json"
        clean = json.loads(clean_path.read_text(encoding="utf-8"))
        clean["models"]["cnn"]["checkpoint_sha256"] = "0" * 64
        clean_path.write_text(json.dumps(clean), encoding="utf-8")
        noise_path = run_dir / "noise_validation.json"
        noisy = json.loads(noise_path.read_text(encoding="utf-8"))
        noisy["reference_sha256"] = sha256(clean_path.read_bytes()).hexdigest()
        noise_path.write_text(json.dumps(noisy), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "cnn: clean and noise checkpoints differ"):
            evidence.verify()


if __name__ == "__main__":
    unittest.main()
