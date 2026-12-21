"""Execution-mode, report isolation and real CUDA replay regression checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is not installed in this interpreter") from exc

import benchmark_operator as runner
from accuracy_grading import tensor_leaves
from cuda_graph_runner import GraphExecution, GraphUnsupported
from summarize_results import collect


class ExecutionTests(unittest.TestCase):
    def test_report_does_not_merge_different_k_or_warmup(self):
        with TemporaryDirectory() as tmp:
            paths=[]
            for i,(k,seconds) in enumerate([(4,0.0),(8,0.0),(8,0.5)]):
                row={"framework":"pytorch","op":"Example","dtype":"float32","case_id":"same",
                     "status":"success","mode":"performance","execution_mode":"cuda_graph",
                     "requested_execution_mode":"cuda_graph","timing_method":"cuda_event",
                     "timing_scope":"same","graph_repeats":k,"warmup_seconds":seconds,"metrics":{}}
                path=Path(tmp)/f'{i}.json';path.write_text(json.dumps(row));paths.append(path)
            rows=collect(paths)
            self.assertEqual(len(rows),3)
            self.assertEqual({(r['graph_repeats'],r['warmup_seconds']) for r in rows},
                             {(4,0.0),(8,0.0),(8,0.5)})

    def test_raw_samples_and_cpu_default(self):
        args = SimpleNamespace(file=Path("Example.py"), mode="performance", dtype="fp32", seed=42,
                               warmup=0, iterations=3, with_backward=False,
                               execution_mode="cuda_graph", graph_fallback="error", baseline_result=None)
        with patch.object(runner, "prepare", return_value=(torch.nn.Identity(), [torch.ones(4)], {}, None)):
            result = runner.run_performance(args, torch.device("cpu"), {"version": "test"}, {})
        self.assertEqual(result["execution_mode"], "eager")
        self.assertEqual(len(result["samples"]["wall_us"]), 3)
        self.assertEqual(result["metrics"]["wall_mean_time_us"], result["metrics"]["mean_time_us"])

    def test_no_silent_fallback_and_no_oom_fallback(self):
        args = SimpleNamespace(graph_fallback="error", baseline_result=None)
        with patch.object(runner, "_run_graph_performance", side_effect=GraphUnsupported("unsupported")), \
                patch.object(runner, "_run_eager_performance") as eager:
            with self.assertRaises(GraphUnsupported):
                runner._dispatch_performance(args, torch.device("cuda"), {}, {}, "cuda_graph")
            eager.assert_not_called()
        args.graph_fallback = "eager"
        with patch.object(runner, "_run_graph_performance", side_effect=torch.cuda.OutOfMemoryError("oom")), \
                patch.object(runner, "_run_eager_performance") as eager:
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                runner._dispatch_performance(args, torch.device("cuda"), {}, {}, "cuda_graph")
            eager.assert_not_called()

    def test_explicit_fallback_is_labelled(self):
        args = SimpleNamespace(graph_fallback="eager", baseline_result=None)
        with patch.object(runner, "_run_graph_performance", side_effect=GraphUnsupported("reason")), \
                patch.object(runner, "synchronize"), \
                patch.object(runner, "_run_eager_performance", return_value={"execution_mode": "eager"}):
            result = runner._dispatch_performance(args, torch.device("cuda"), {}, {}, "cuda_graph")
        self.assertEqual(result["requested_execution_mode"], "cuda_graph")
        self.assertEqual(result["execution_mode"], "eager")
        self.assertEqual(result["fallback_reason"], "reason")

    def test_reports_keep_modes_separate_and_attach_accuracy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = {"op": "Example", "dtype": "float32", "case_id": "same", "status": "success"}
            paths = []
            for mode, execution in (("validate", None), ("performance", "eager"), ("performance", "cuda_graph")):
                row = {**base, "mode": mode, "metrics": {}}
                if mode == "validate":
                    row.update(accuracy_grade="B", passed=False)
                else:
                    row.update(execution_mode=execution, requested_execution_mode=execution,
                               timing_method="cuda_event", timing_scope=execution,
                               metrics={"mean_time_us": 10 if execution == "cuda_graph" else 100})
                path = root / f"{mode}_{execution}.json"
                path.write_text(json.dumps(row)); paths.append(path)
            rows = collect(paths)
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["execution_mode"] for r in rows}, {"eager", "cuda_graph"})
            self.assertTrue(all(r["accuracy_grade"] == "B" for r in rows))
            self.assertEqual({r["metrics"]["mean_time_us"] for r in rows}, {10, 100})
            with self.assertRaisesRegex(ValueError, "duplicate performance"):
                collect(paths + [paths[-1]])

    def test_baseline_cannot_mix_eager_and_graph(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            row = {"op": "Example", "dtype": "float32", "case_id": "same", "with_backward": True,
                   "timing_method": "cuda_event", "timing_scope": "same", "grad_enabled": True,
                   "status": "success", "metrics": {"kernel_time_us": 10}}
            path.write_text(json.dumps({**row, "execution_mode": "eager"}))
            args = SimpleNamespace(graph_fallback="error", baseline_result=path)
            with patch.object(runner, "_run_graph_performance", return_value={**row, "execution_mode": "cuda_graph"}):
                with self.assertRaisesRegex(ValueError, "execution_mode"):
                    runner._dispatch_performance(args, torch.device("cuda"), {}, {}, "cuda_graph")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CUDAReplayTests(unittest.TestCase):
    def test_auto_calibration_restores_mutable_state_and_reuses_fixed_plan(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2., device="cuda"))
                self.register_buffer("offset", torch.tensor(3., device="cuda"))
            def forward(self, x):
                x.add_(1)
                self.offset.add_(1)
                return x * self.weight + self.offset
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(file=Path("Example.py"), mode="performance", dtype="fp32", seed=42,
                                   warmup=2, warmup_seconds=0.0, iterations=4, with_backward=True,
                                   graph_repeats="auto", graph_target_us=100000.0, graph_max_repeats=4,
                                   graph_memory_budget_mib=1024.0, graph_plan=Path(tmp)/"plan.json",
                                   execution_mode="cuda_graph", graph_fallback="error", baseline_result=None)
            def preparation(*_):
                return Model(), [torch.arange(8., device="cuda")], {}, {"case_id": "fixed", "seed": 42,
                                                                       "source_sha256": "fixture"}
            with patch.object(runner, "prepare", side_effect=preparation):
                first = runner.run_performance(args, torch.device("cuda"), {"version": "test"}, {})
                second = runner.run_performance(args, torch.device("cuda"), {"version": "test"}, {})
            self.assertEqual(first["graph_repeats"], 4)
            self.assertFalse(first["graph_calibration"]["plan_reused"])
            self.assertTrue(second["graph_calibration"]["plan_reused"])
            self.assertEqual(second["graph_repeats"], 4)
            self.assertEqual(first["graph_check"]["status"], "passed")

    def test_group_graph_has_independent_mutable_inputs_state_and_gradients(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2., device="cuda"))
                self.register_buffer("offset", torch.tensor(3., device="cuda"))
            def forward(self, x):
                x.add_(1)
                self.offset.add_(1)
                return x * self.weight + self.offset
        inputs = [torch.arange(8., device="cuda")]
        graph = GraphExecution(Model(), inputs, True, True, runner.fresh_inputs, tensor_leaves,
                               repeats=4)
        self.assertEqual(len({slot.leaves[0].data_ptr() for slot in graph.slots}), 4)
        self.assertEqual(len({slot.model.weight.data_ptr() for slot in graph.slots}), 4)
        for _ in range(3):
            with torch.cuda.stream(graph.stream):
                graph.reset(); graph.replay()
            graph.stream.synchronize()
            for slot in graph.slots:
                torch.testing.assert_close(slot.output, (inputs[0] + 1) * 2 + 4)
                torch.testing.assert_close(slot.leaves[0].grad, torch.full_like(inputs[0], 2))
                torch.testing.assert_close(slot.model.weight.grad, (inputs[0] + 1).sum())

    def test_group_normalization_and_gpu_duration_warmup(self):
        args = SimpleNamespace(file=Path("Example.py"), mode="performance", dtype="fp32", seed=42,
                               warmup=3, warmup_seconds=0.001, iterations=6, with_backward=True,
                               graph_repeats=4, execution_mode="cuda_graph", graph_fallback="error",
                               baseline_result=None)
        with patch.object(runner, "prepare", return_value=(torch.nn.Linear(8, 4).cuda(),
                                                         [torch.randn(2, 8, device="cuda")], {}, None)):
            result = runner.run_performance(args, torch.device("cuda"), {"version": "test"}, {})
        self.assertGreaterEqual(result["warmup_actual_replays"], 3)
        self.assertGreaterEqual(result["warmup_device_seconds"], 0.001)
        samples = result["samples"]
        self.assertEqual(len(samples["device_elapsed_us"]), 6)
        self.assertEqual(samples["device_elapsed_us"], [x / 4 for x in samples["group_device_elapsed_us"]])
        self.assertEqual(result["sample_unit"], "group_average_per_execution")

    def test_inplace_saved_autograd_history_is_not_reused_before_capture(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                x[:, 0] = torch.tanh(x[:, 0])
                return x * x
        inputs = [torch.randn(8, 4, device="cuda")]
        model = Model()
        reference_leaf = inputs[0].detach().clone().requires_grad_()
        expected = model(reference_leaf.clone())
        expected.sum().backward()
        graph = GraphExecution(model, inputs, True, True, runner.fresh_inputs, tensor_leaves)
        for _ in range(3):
            with torch.cuda.stream(graph.stream):
                graph.reset(); graph.replay()
            graph.stream.synchronize()
            torch.testing.assert_close(graph.output, expected)
            torch.testing.assert_close(graph.leaves[0].grad, reference_leaf.grad)

    def test_inplace_inputs_buffer_reset_and_gradients_do_not_accumulate(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(2., device="cuda"))
                self.register_buffer("offset", torch.tensor(3., device="cuda"))
            def forward(self, x):
                x.add_(1)
                self.offset.add_(1)
                return x * self.weight + self.offset
        model = Model()
        inputs = [torch.arange(8., device="cuda")]
        graph = GraphExecution(model, inputs, True, True, runner.fresh_inputs, tensor_leaves)
        for _ in range(4):
            with torch.cuda.stream(graph.stream):
                graph.reset(); graph.replay()
            graph.stream.synchronize()
            torch.testing.assert_close(graph.output, (inputs[0]+1)*2+4)
            torch.testing.assert_close(graph.leaves[0].grad, torch.full_like(inputs[0], 2))
            torch.testing.assert_close(model.weight.grad, (inputs[0]+1).sum())

    def test_forward_only_and_python_state_rejection(self):
        with patch.object(torch, "allclose", side_effect=AssertionError("unexpected numerical comparison")):
            graph = GraphExecution(torch.nn.ReLU().cuda(), [torch.randn(8, device="cuda")], False, False,
                                   runner.fresh_inputs, tensor_leaves)
        self.assertEqual(graph.check["status"], "passed")
        self.assertEqual(graph.check["scope"], "capture_and_replay")
        class Stateful(torch.nn.Module):
            def __init__(self):
                super().__init__(); self._count = 0
            def forward(self, x):
                self._count += 1
                return x * self._count
        with self.assertRaisesRegex(GraphUnsupported, "Python state"):
            GraphExecution(Stateful(), [torch.randn(8, device="cuda")], False, False,
                           runner.fresh_inputs, tensor_leaves)


if __name__ == "__main__":
    unittest.main()
