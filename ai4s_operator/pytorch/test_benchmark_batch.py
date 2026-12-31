"""Orchestration checks with synthetic JSON and mocked subprocesses; no AI4S runs."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark_batch import accuracy_ready, main, read_json, run_child, select_operators, write_json


class BatchTests(unittest.TestCase):

    def test_fixed_graph_tables_are_separate(self):
        from fixed_graph import load_fixed_graph_table

        with TemporaryDirectory() as tmp:
            backward = Path(tmp) / "backward.json"
            forward = Path(tmp) / "forward.json"
            write_json(backward, {"profile": {"with_backward": True}})
            write_json(forward, {"profile": {"with_backward": False}})
            with (patch("fixed_graph.TABLE_PATH", backward),
                  patch("fixed_graph.FORWARD_TABLE_PATH", forward)):
                self.assertTrue(load_fixed_graph_table()["profile"]["with_backward"])
                self.assertFalse(load_fixed_graph_table(False)["profile"]["with_backward"])

    def test_validate_keeps_timing_only_in_accuracy_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            operators = root / "operators"
            operators.mkdir()
            (operators / "Example.py").write_text("import torch\n")
            output = root / "results"
            timing = {"execution_mode": "cuda_graph", "metrics": {"mean_time_us": 10}}

            def validate_child(command, path, log, mode, op, args):
                self.assertEqual(mode, "validate")
                self.assertNotIn("--keep-timing-samples", command)
                write_json(path, {"status": "success", "timing": timing})
                return {"op": op.stem, "mode": mode, "status": "success"}

            argv = ["benchmark_batch.py", "--mode", "validate", "--operator-dir", str(operators),
                    "--output-dir", str(output), "--device", "cuda", "--execution-mode", "cuda_graph"]
            with (patch("sys.argv", argv), patch("benchmark_batch.golden_ready", return_value=True),
                  patch("benchmark_batch.run_child", side_effect=validate_child),
                  patch("benchmark_batch.subprocess.run") as summarize, redirect_stdout(io.StringIO())):
                self.assertEqual(main(), 0)

            scope = output / "forward"
            accuracy = scope / "accuracy/cuda/fp32/Example.json"
            self.assertEqual(read_json(accuracy)["timing"], timing)
            self.assertFalse((scope / "perf").exists())
            summary = read_json(scope / "reports/cuda/fp32/validate.summary.json")
            self.assertEqual([row["mode"] for row in summary["outcomes"]], ["validate"])
            self.assertIn(str(accuracy), summarize.call_args.args[0])
            self.assertFalse(any("/perf/" in arg for arg in summarize.call_args.args[0]))

    def test_combined_eager_retains_full_timing_samples(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            operators = root / "operators"
            operators.mkdir()
            (operators / "Example.py").write_text("import torch\n")
            output = root / "results"
            timing = {"execution_mode": "eager", "iterations": 100, "metrics": {"mean_time_us": 10}}

            def validate_child(command, path, log, mode, op, args):
                self.assertEqual(mode, "validate")
                self.assertIn("--keep-timing-samples", command)
                write_json(path, {"status": "success", "timing": timing})
                return {"op": op.stem, "mode": mode, "status": "success"}

            argv = ["benchmark_batch.py", "--mode", "all", "--skip-golden",
                    "--operator-dir", str(operators), "--output-dir", str(output),
                    "--device", "cuda", "--execution-mode", "eager",
                    "--accuracy-repeat", "100", "--iterations", "100"]
            with (patch("sys.argv", argv), patch("benchmark_batch.golden_ready", return_value=True),
                  patch("benchmark_batch.run_child", side_effect=validate_child),
                  patch("benchmark_batch.subprocess.run"), redirect_stdout(io.StringIO())):
                self.assertEqual(main(), 0)

            performance = output / "forward/perf/cuda/fp32/eager/Example.json"
            self.assertEqual(read_json(performance)["iterations"], 100)

    def test_unsupported_graph_status_survives_child_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(dry_run=False, timeout=None, dtype="fp32", device="cuda")
            def child(command, **kwargs):
                write_json(Path(command[-1]), {"status": "unsupported_cuda_graph", "error": "host scalar",
                                              "requested_execution_mode": "cuda_graph", "execution_mode": None})
                return SimpleNamespace(returncode=1)
            with patch("benchmark_batch.subprocess.run", side_effect=child):
                with redirect_stdout(io.StringIO()):
                    outcome = run_child(["python", "dummy.py"], root / "perf.json", root / "run.log",
                                        "performance", Path("Example.py"), args)
            self.assertEqual(outcome["status"], "unsupported_cuda_graph")
            self.assertEqual(read_json(root / "perf.json")["requested_execution_mode"], "cuda_graph")

    def test_operator_list_preserves_order_and_accepts_stems(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "First.py").write_text("import torch\n")
            (root / "Second.py").write_text("import torch\n")
            operator_list = root / "selected.txt"
            operator_list.write_text("# selected cases\nSecond\n\nFirst.py\n")
            selected = select_operators(root, operator_list)
            self.assertEqual([path.name for path in selected], ["Second.py", "First.py"])

    def test_operator_list_rejects_duplicate_and_jax_entries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "TorchOp.py").write_text("import torch\n")
            (root / "JaxOp.py").write_text("import jax\n")
            operator_list = root / "selected.txt"
            operator_list.write_text("TorchOp.py\nTorchOp.py\n")
            with self.assertRaisesRegex(ValueError, "duplicate operator"):
                select_operators(root, operator_list)
            operator_list.write_text("JaxOp.py\n")
            with self.assertRaisesRegex(ValueError, "JAX operator"):
                select_operators(root, operator_list)

    def test_grade_gate_and_configuration_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            golden, result = root / "golden", root / "accuracy.json"
            args = SimpleNamespace(dtype="fp32", device="cuda", with_backward=True,
                                   accept_grade="S", transcendental_factor=1)
            write_json(golden / "meta.json", {"case_id": "case-1"})
            row = {"status": "success", "op": "Example", "dtype": "float32", "device": "cuda",
                   "mode": "validate", "with_backward": True, "case_id": "case-1",
                   "policy_version": "test", "transcendental_factor": 1, "accuracy_grade": "A"}
            write_json(result, row)
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            args.accept_grade = "B"
            self.assertTrue(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            args.with_backward = False
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))

    def test_failed_retry_replaces_stale_success(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "accuracy.json"
            write_json(output, {"status": "success", "accuracy_grade": "S"})
            args = SimpleNamespace(dry_run=False, timeout=None, dtype="fp32", device="cuda")
            with patch("benchmark_batch.subprocess.run", return_value=SimpleNamespace(returncode=1)):
                with redirect_stdout(io.StringIO()):
                    outcome = run_child(["python", "dummy.py"], output, root / "run.log", "validate", Path("Example.py"), args)
            self.assertEqual(outcome["status"], "error")
            self.assertEqual(read_json(output)["status"], "error")
            self.assertIsNone(read_json(output)["accuracy_grade"])

    def test_golden_missing_payload_is_recorded(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "golden"
            args = SimpleNamespace(dry_run=False, timeout=None, dtype="fp32", device="cuda")
            with patch("benchmark_batch.subprocess.run", return_value=SimpleNamespace(returncode=0)):
                with redirect_stdout(io.StringIO()):
                    outcome = run_child(["python", "dummy.py"], output, root / "run.log", "golden",
                                        Path("Example.py"), args)
            self.assertEqual(outcome["status"], "error")
            self.assertEqual(read_json(output / "error.json")["status"], "error")

    def test_dry_run_does_not_start_process_or_write(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("benchmark_batch.subprocess.run") as run:
                with redirect_stdout(io.StringIO()):
                    outcome = run_child(["python", "dummy.py"], root / "result.json", root / "run.log", "validate",
                                        Path("Example.py"), SimpleNamespace(dry_run=True))
                run.assert_not_called()
            self.assertEqual(outcome["status"], "dry_run")
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
