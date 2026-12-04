"""Orchestration checks with synthetic JSON and mocked subprocesses; no AI4S runs."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark_batch import accuracy_ready, read_json, run_child, select_operators, write_json


class BatchTests(unittest.TestCase):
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
