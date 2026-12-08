"""Repeat limits and immutable plan compatibility."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from graph_configuration import choose_repeats, load_plan, parse_repeats, save_plan


class GraphConfigurationTests(unittest.TestCase):
    def test_selection_limits_large_and_small_cases_and_gpu_memory(self):
        d = choose_repeats([10., 10., 11.], 1000., 100, 1024**2, 1024**3, 3)
        self.assertEqual(d["desired_repeats"], 100)
        self.assertEqual(d["graph_repeats"], 4)
        self.assertTrue(d["memory_capped"])
        self.assertEqual(choose_repeats([2000.], 1000., 100, 1, 1000, 3)["graph_repeats"], 1)
        self.assertEqual(choose_repeats([1.], 1000., 100, 1024**2, 2*1024**2, 8192)["graph_repeats"], 2)

    def test_plan_reuse_rejects_incompatible_case_and_concurrent_different_k(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "plan.json"
            config = {"max_repeats": 100, "case_id": "case-a", "gpu_uuid": "gpu-a"}
            save_plan(p, config, {"graph_repeats": 10})
            original = p.read_bytes()
            self.assertEqual(load_plan(p, config)["graph_repeats"], 10)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                load_plan(p, {**config, "case_id": "case-b"})
            with self.assertRaisesRegex(ValueError, "different K"):
                save_plan(p, config, {"graph_repeats": 20})
            self.assertEqual(p.read_bytes(), original)

    def test_arguments_and_invalid_calibration_samples(self):
        self.assertEqual(parse_repeats("auto"), "auto")
        self.assertEqual(parse_repeats("10"), 10)
        for value in ("0", "-1", "1.5", "oops"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_repeats(value)
        for values in ([0], [-1], [float("nan")], []):
            with self.assertRaises(ValueError):
                choose_repeats(values, 1000, 100, 1000, 100000, 100)


if __name__ == "__main__":
    unittest.main()
