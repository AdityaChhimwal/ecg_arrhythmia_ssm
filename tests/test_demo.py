import unittest
from pathlib import Path
import numpy as np

from demo import MAPPING, crop_beat, read_minute, reference_annotations


class CropTests(unittest.TestCase):
    def setUp(self):
        self.signal = np.arange(2 * 500).reshape(2, 500)

    def test_inclusive_annotation_exclusive_stop(self):
        beat = crop_beat(self.signal, 100)
        self.assertEqual(beat.shape, (2, 216))
        np.testing.assert_array_equal(beat[:, [0, 72, -1]], self.signal[:, [28, 100, 243]])

    def test_complete_boundary_windows(self):
        for index in (72, 356):
            self.assertEqual(crop_beat(self.signal, index).shape, (2, 216))

    def test_partial_window_rejected(self):
        for index in (71, 357):
            with self.assertRaises(ValueError):
                crop_beat(self.signal, index)

    @unittest.skipUnless(all((Path("data/demo") / f"100s.{ext}").exists() for ext in ("hea", "atr", "dat")),
                         "Run python demo.py once for the verified real-data fixture")
    def test_real_premature_beat(self):
        _, fs, leads, signal, marks = read_minute(Path("data/demo"))
        self.assertEqual((fs, leads, signal.shape), (360, ["MLII", "V5"], (2, 21600)))
        self.assertEqual((marks[2044], MAPPING[marks[2044]]), ("A", "S"))
        self.assertEqual(marks[18], "+")
        np.testing.assert_allclose(crop_beat(signal, 2044)[:, 72], [0.845, 0.500])

    def test_annotation_intervals_and_aux_padding(self):
        def word(code, value):
            return (1024 * code + value).to_bytes(2, "little")
        stream = word(28, 18) + word(63, 3) + b"(N\0\0" + word(1, 59) + word(8, 100) + b"\0\0"
        self.assertEqual(list(reference_annotations(stream)), [(18, "+"), (77, "N"), (177, "A")])


if __name__ == "__main__":
    unittest.main()
