"""Check cross-round classification and exclusion of incompatible results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run_stability_experiment as experiment


class StatisticsTests(unittest.TestCase):
    def test_cv_only_and_incompatible_case_is_not_classified_as_variable(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ops = [{"operator": f"Op{i:03d}", "case_id": f"case{i}",
                    "test_group": "previously_variable" if i < 5 else "stable_control"} for i in range(100)]
            experiment.save(root / "stability_100_selection.json", {"operators": ops})
            experiment.save(root / "k_map.json", {o["operator"]: {"selected_k": 10} for o in ops})
            for group in experiment.GROUPS:
                for op in ops:
                    for i, value in enumerate([100, 100, 100, 100, 106], 1):
                        result = {"status": "success", "case_id": op["case_id"], "dtype": "float32",
                                  "with_backward": True, "timing_method": "cuda_event", "timing_scope": group,
                                  "execution_mode": "cuda_graph", "graph_repeats": 1 if group in ("A", "C") else 10,
                                  "warmup": 20, "warmup_seconds": experiment.GROUPS[group][1], "iterations": 100,
                                  "seed": 42, "torch_version": "test", "cuda_version": "test", "sample_unit": "test",
                                  "graph_buffer_layout": "test", "warmup_actual_replays": 20,
                                  "warmup_device_seconds": 0.5, "warmup_wall_seconds": 0.6,
                                  "metrics": {"mean_time_us": value, "p95_time_us": value},
                                  "samples": {"device_elapsed_us": [value] * 100}}
                        if group == "B" and op["operator"] == "Op000" and i == 5:
                            result["case_id"] = "wrong-case"
                        experiment.save(root / "main" / f"round_{i:02d}" / group / op["operator"] / "result.json", result)
            result = experiment.analyze(root)
            self.assertEqual(result["configurations"]["A"]["all"], {"stable": 100})
            self.assertEqual(result["configurations"]["B"]["all"], {"failed_or_incomparable": 1, "stable": 99})
            self.assertEqual(result["main_result_rows"], 400)
            self.assertEqual(result["round_metric_rows"], 2000)


if __name__ == "__main__":
    unittest.main()
