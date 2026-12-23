import io
import pickle
import unittest

import numpy as np

from scripts.export_adp_prices import HistoricalUnpickler


class PriceExportNumpyCompatibilityTests(unittest.TestCase):
    def test_saved_arrays_and_scalars_round_trip_both_protocols(self):
        original = {"prices": np.arange(24, dtype=np.float64).reshape(2, 3, 4),
                    "od": np.arange(24, dtype=np.int64).reshape(2, 3, 4),
                    "profit": np.float64(123.45)}
        for protocol in (4, 5):
            with self.subTest(protocol=protocol):
                restored = HistoricalUnpickler(io.BytesIO(pickle.dumps(original, protocol=protocol))).load()
                np.testing.assert_array_equal(restored["prices"], original["prices"])
                np.testing.assert_array_equal(restored["od"], original["od"])
                self.assertEqual(restored["profit"], original["profit"])

    def test_old_and_new_core_names_use_same_allowed_runtime_functions(self):
        reader = HistoricalUnpickler(io.BytesIO())
        for suffix, names in (("multiarray", ("scalar", "_reconstruct")), ("numeric", ("_frombuffer",))):
            for name in names:
                with self.subTest(suffix=suffix, name=name):
                    self.assertIs(reader.find_class("numpy.core." + suffix, name),
                                  reader.find_class("numpy._core." + suffix, name))

    def test_unlisted_types_remain_rejected(self):
        reader = HistoricalUnpickler(io.BytesIO())
        for module, name in (("os", "system"), ("numpy", "load"), ("numpy.core.multiarray", "unknown")):
            with self.subTest(module=module, name=name):
                with self.assertRaises(pickle.UnpicklingError):
                    reader.find_class(module, name)


if __name__ == "__main__":
    unittest.main()
