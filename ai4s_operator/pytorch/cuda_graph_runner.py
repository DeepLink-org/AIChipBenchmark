"""Fixed-buffer CUDA Graph execution; preparation and checks are not timed."""
from __future__ import annotations

import copy
import time
import torch


class GraphUnsupported(RuntimeError):
    """This operator cannot safely use the generic graph runner."""


class GraphExecution:
    def _init_slot(self, model, inputs, backward, grad_enabled, tensor_leaves):
        self.model, self.inputs = model, inputs
        self.backward, self.grad_enabled = backward, grad_enabled
        self.tensor_leaves = tensor_leaves
        # Ignore nn.Module bookkeeping, but inspect user-defined private state
        # too (e.g. _step_count / _cached_tensor), not just public attributes.
        self._module_fields = set(vars(torch.nn.Module())) - {"training"}
        if any(hasattr(m, "previous_re") for m in model.modules()):
            raise GraphUnsupported("Python recurrent state previous_re needs a graph-specific adapter")
        if any(t.device.type != "cuda" for t in tensor_leaves(inputs).values()):
            raise GraphUnsupported("graph inputs must all be CUDA tensors")
        self._state = self._model_tensors()
        self._initial = {k: t.detach().clone() for k, t in self._state.items()}
        self._python = self._python_state()

    def __init__(self, model, inputs, backward, grad_enabled, fresh_inputs, tensor_leaves,
                 repeats=1):
        if repeats < 1:
            raise ValueError("graph repeats must be positive")
        self._init_slot(model, inputs, backward, grad_enabled, tensor_leaves)
        self.stream = torch.cuda.Stream(device=next(iter(tensor_leaves(inputs).values())).device)
        self.stream.wait_stream(torch.cuda.current_stream())
        self.graph = None
        started = time.perf_counter()
        self.repeats = repeats
        self.slots = [self]
        references = []
        # Independent replicas keep every execution's inputs, mutable model state
        # and gradient destinations separate. All restoration remains OUTSIDE the
        # measured graph. K>1 therefore changes the working set; it measures a
        # group-average cost, not the distribution of isolated-call latencies.
        with torch.cuda.stream(self.stream):
            for _ in range(repeats - 1):
                slot = GraphExecution.__new__(GraphExecution)
                slot._init_slot(copy.deepcopy(model), inputs, backward, grad_enabled, tensor_leaves)
                self.slots.append(slot)
        # All forward/backward preparation uses the capture stream, including
        # non-leaf input copies, to avoid autograd cross-stream dependencies.
        with torch.cuda.stream(self.stream), torch.set_grad_enabled(grad_enabled):
            for slot in self.slots:
                for _ in range(3):
                    slot.leaves, slot.arguments = fresh_inputs(inputs, backward)
                    slot._reset_slot(capturing=True)
                    slot.output = slot._step()
                    slot._check_state()
                slot.leaves, slot.arguments = fresh_inputs(inputs, backward)
                slot._reset_slot(capturing=True)
                slot.output = slot._step()
                references.append(slot._snapshot())
                # A fresh history is required after an in-place/backward pass.
                slot.leaves, slot.arguments = fresh_inputs(inputs, backward)
                slot._reset_slot(capturing=True)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        capture_started = time.perf_counter()
        with torch.cuda.graph(self.graph, stream=self.stream), torch.set_grad_enabled(grad_enabled):
            for slot in self.slots:
                slot.output = slot._step()
        self.stream.synchronize()
        self.capture_time_ms = (time.perf_counter() - capture_started) * 1000
        for slot in self.slots:
            slot._check_state()
        # Check two independent replays: catches accumulating gradients, modified
        # inputs/buffers and incorrect reuse that a single replay can miss.
        dtype = next((t.dtype for t in tensor_leaves(self.output).values() if t.is_floating_point()), torch.float32)
        atol, rtol = {torch.float64: (1e-9, 1e-7), torch.float16: (1e-3, 1e-2),
                      torch.bfloat16: (1e-2, 5e-2)}.get(dtype, (1e-5, 1e-4))
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.reset()
                self.graph.replay()
                for index, (slot, reference) in enumerate(zip(self.slots, references)):
                    actual = slot._snapshot()
                    if actual.keys() != reference.keys():
                        raise GraphUnsupported("graph/eager output or gradient structure differs")
                    for key, expected in reference.items():
                        observed = actual[key]
                        if observed.shape != expected.shape or observed.dtype != expected.dtype:
                            raise GraphUnsupported(f"graph/eager tensor metadata differs: {index}:{key}")
                        if expected.is_floating_point() or expected.is_complex():
                            matches = torch.allclose(observed, expected, atol=atol, rtol=rtol, equal_nan=False)
                        else:
                            matches = torch.equal(observed, expected)
                        if not matches:
                            raise GraphUnsupported(f"graph/eager output or gradient check failed: {index}:{key}")
        self.stream.synchronize()
        self.setup_time_ms = (time.perf_counter() - started) * 1000
        self.check = {"status": "passed", "replays": 2, "executions_per_replay": repeats,
                      "independent_replicas": repeats > 1, "atol": atol, "rtol": rtol,
                      "reference": "same-device eager (not CPU FP64 accuracy grading)"}

    def _model_tensors(self):
        tensors = dict(self.model.named_parameters())
        tensors.update({"buffer:" + k: v for k, v in self.model.named_buffers()})
        for name, module in self.model.named_modules():
            for key, value in vars(module).items():
                if key not in self._module_fields:
                    tensors.update({f"attr:{name}:{key}:{k}": v
                                    for k, v in self.tensor_leaves(value).items()})
        return tensors

    def _python_state(self):
        return {(name, key): repr(value) for name, module in self.model.named_modules()
                for key, value in vars(module).items()
                if key not in self._module_fields and not self.tensor_leaves(value)}

    def _check_state(self):
        current = self._model_tensors()
        if current.keys() != self._state.keys() or any(current[k] is not v for k, v in self._state.items()):
            raise GraphUnsupported("model replaces tensor state; a graph-specific adapter is required")
        if self._python_state() != self._python:
            raise GraphUnsupported("model mutates Python state; a graph-specific adapter is required")

    def reset(self, capturing=False):
        for slot in self.slots:
            slot._reset_slot(capturing=capturing)

    def _reset_slot(self, capturing=False):
        # Restore in-place inputs and model buffers BEFORE the timed region.
        # Never set captured grad references to None after capture: the graph
        # writes fixed gradient buffers allocated by its first backward pass.
        with torch.no_grad():
            source = list(self.tensor_leaves(self.inputs).values())
            for target_tree in (self.leaves, self.arguments):
                for dst, src in zip(self.tensor_leaves(target_tree).values(), source):
                    dst.copy_(src)
            for key, dst in self._state.items():
                dst.copy_(self._initial[key])
            for t in list(self.tensor_leaves(self.leaves).values()) + list(self.model.parameters()):
                if capturing:
                    t.grad = None
                elif t.grad is not None:
                    t.grad.zero_()

    def _step(self):
        output = self.model(*self.arguments)
        if self.backward:
            tensors = [t for t in self.tensor_leaves(output).values() if t.requires_grad]
            if not tensors:
                raise GraphUnsupported("backward requested without differentiable outputs")
            torch.autograd.backward(tensors, [torch.ones_like(t) for t in tensors])
        return output

    def _snapshot(self):
        values = {"output:" + k: v for k, v in self.tensor_leaves(self.output).items()}
        if self.backward:
            for prefix, tensors in (("input:", self.tensor_leaves(self.leaves)),
                                    ("parameter:", dict(self.model.named_parameters()))):
                values.update({prefix + k: t.grad for k, t in tensors.items() if t.grad is not None})
        return {k: t.detach().clone() for k, t in values.items()}

    def replay(self):
        self.graph.replay()
