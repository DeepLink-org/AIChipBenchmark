"""Orchestration checks with synthetic JSON and mocked subprocesses; no AI4S runs."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark_batch import accuracy_matches, accuracy_ready, golden_ready, main, read_json, run_child, select_operators, write_json
from golden_io import file_hash
from operator_adapters import ADAPTER_VERSION


class BatchTests(unittest.TestCase):
    def test_operator_list_preserves_order_and_accepts_stems(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "First.py").write_text("import jax\n")
            (root / "Second.py").write_text("import jax\n")
            operator_list = root / "selected.txt"
            operator_list.write_text("# selected cases\nSecond\n\nFirst.py\n")
            selected = select_operators(root, operator_list)
            self.assertEqual([path.name for path in selected], ["Second.py", "First.py"])

    def test_operator_list_rejects_duplicate_and_non_jax_entries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "JaxOp.py").write_text("import jax\n")
            (root / "TorchOp.py").write_text("import torch\n")
            operator_list = root / "selected.txt"
            operator_list.write_text("JaxOp.py\nJaxOp.py\n")
            with self.assertRaisesRegex(ValueError, "duplicate operator"):
                select_operators(root, operator_list)
            operator_list.write_text("TorchOp.py\n")
            with self.assertRaisesRegex(ValueError, "non-JAX operator"):
                select_operators(root, operator_list)

    def test_grade_gate_and_configuration_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            golden, result = root / "golden", root / "accuracy.json"
            write_json(root / "policy.json", {"version": "test"})
            args = SimpleNamespace(profile="small", policy=root / "policy.json", dtype="fp32", device="cuda", with_backward=True,
                                   accept_grade="S", transcendental_factor=1)
            write_json(golden / "meta.json", {"case_id": "case-1"})
            row = {"status": "success", "op": "Example", "dtype": "float32", "device": "cuda",
                   "mode": "validate", "with_backward": True, "case_id": "case-1",
                   "policy_version": "test", "transcendental_factor": 1, "accuracy_grade": "A", "framework": "jax",
                   "profile": "small", "adapter_version": ADAPTER_VERSION, "policy_sha256": file_hash(args.policy)}
            write_json(result, row)
            self.assertTrue(accuracy_matches(result, golden, Path("Example.py"), args, {"version": "test"}))
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            args.accept_grade = "B"
            self.assertTrue(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            write_json(args.policy, {"version": "test", "changed": True})
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            write_json(args.policy, {"version": "test"})
            args.profile = "canonical"
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))
            args.profile = "small"
            args.with_backward = False
            self.assertFalse(accuracy_ready(result, golden, Path("Example.py"), args, {"version": "test"}))

    def test_failed_retry_replaces_stale_success(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "accuracy.json"
            write_json(output, {"status": "success", "accuracy_grade": "S"})
            args = SimpleNamespace(dry_run=False, timeout=None, dtype="fp32", device="gpu", profile="small", with_backward=False)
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
            args = SimpleNamespace(dry_run=False, timeout=None, dtype="fp32", device="gpu", profile="small",
                                   with_backward=False)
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

    def test_skip_accuracy_gate_runs_performance_without_accuracy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            operators = root / "operators"
            operators.mkdir()
            (operators / "Example.py").write_text("import jax\n")
            argv = ["benchmark_batch.py", "--operator-dir", str(operators), "--mode", "performance",
                    "--skip-accuracy-gate", "--output-dir", str(root / "results")]
            outcome = {"op": "Example", "mode": "performance", "status": "success"}
            with patch("benchmark_batch.sys.argv", argv), \
                    patch("benchmark_batch.golden_ready", return_value=True), \
                    patch("benchmark_batch.accuracy_ready") as gate, \
                    patch("benchmark_batch.run_child", return_value=outcome) as child, \
                    patch("benchmark_batch.subprocess.run"):
                with redirect_stdout(io.StringIO()):
                    code = main()
            self.assertEqual(code, 0)
            gate.assert_not_called()
            self.assertEqual(child.call_args.args[3], "performance")


if __name__ == "__main__":
    unittest.main()
