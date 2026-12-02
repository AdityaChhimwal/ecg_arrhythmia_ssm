import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import verify_phase1_evidence as evidence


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


if __name__ == "__main__":
    unittest.main()
