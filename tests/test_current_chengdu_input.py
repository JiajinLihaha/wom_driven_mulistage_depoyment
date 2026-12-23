import tempfile
import unittest
from pathlib import Path

import numpy as np

import load_data as ld


class CurrentDemandTests(unittest.TestCase):
    def test_live_and_restored_inputs_are_identical_to_g5(self):
        with tempfile.TemporaryDirectory() as folder:
            recreated = Path(folder) / "recreated.npz"
            data = ld.generate_data(recreated)
            self.assertEqual(ld.verify_current_demand(), ld.verify_current_demand(recreated))
            self.assertEqual(recreated.read_bytes(), Path(ld.DATA_PATH).read_bytes())
            self.assertEqual(data["M"].shape, (10, 10, 64))
            self.assertEqual(data["M"].sum(), 280001)
            self.assertTrue(np.array_equal(data["tau"], ld.load_data()["tau"]))

    def test_unknown_existing_input_is_never_silently_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "real_data.npz"
            path.write_bytes(b"another scenario")
            with self.assertRaises(ValueError):
                ld.generate_data(path)
            self.assertEqual(path.read_bytes(), b"another scenario")
