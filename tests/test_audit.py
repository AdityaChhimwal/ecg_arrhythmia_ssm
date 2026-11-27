import unittest

from audit_mitbih import channel_indices, disposition, patient_id


class AuditTests(unittest.TestCase):
    def test_lead_names_and_reversed_source_order(self):
        self.assertEqual(channel_indices(["MLII", "V1"]), (0, 1))
        self.assertEqual(channel_indices(["V1", "MLII"]), (1, 0))
        self.assertIsNone(channel_indices(["MLII", "V5"]))

    def test_patient_group_for_shared_records(self):
        self.assertEqual(patient_id("201"), patient_id("202"))
        self.assertNotEqual(patient_id("200"), patient_id("202"))

    def test_paced_beats_and_non_beats_are_distinguished(self):
        self.assertEqual(disposition("/", 200, 500), ("Q", "included"))
        self.assertEqual(disposition("f", 200, 500), ("Q", "included"))
        self.assertEqual(disposition("+", 200, 500), ("", "non_beat"))
        self.assertEqual(disposition('"', 200, 500), ("", "non_beat"))
        self.assertEqual(disposition("?", 200, 500), ("", "unmapped_symbol"))

    def test_exact_bounds(self):
        self.assertEqual(disposition("A", 72, 500), ("S", "included"))
        self.assertEqual(disposition("A", 356, 500), ("S", "included"))
        self.assertEqual(disposition("A", 71, 500), ("S", "incomplete_window"))
        self.assertEqual(disposition("A", 357, 500), ("S", "incomplete_window"))
