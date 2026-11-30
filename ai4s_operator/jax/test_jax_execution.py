"""Optional CPU integration checks on a tiny synthetic function, never the AI4S sources."""
import importlib.util
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import benchmark_operator
from golden_io import load_tree

HAS_JAX = importlib.util.find_spec("jax") is not None
TOY = '''
import jax.numpy as jnp
class Model:
    def __init__(self, seed=0):
        self.params = {"w": jnp.array([[1., 2.], [3., 4.]])}
def get_init_inputs():
    return []
def get_inputs():
    return [jnp.arange(6.).reshape(3,2), jnp.ones((3,2)), jnp.arange(3,dtype=jnp.int32), jnp.arange(3,dtype=jnp.int32)]
def mesh_interaction_step(params, node, edge, senders, receivers):
    return node @ params["w"] + edge, edge * 2
'''


@unittest.skipUnless(HAS_JAX, "JAX is not installed; runtime/JIT/VJP checks require the user's JAX environment")
class JaxExecutionTests(unittest.TestCase):
    def invoke(self, argv):
        with patch("sys.argv", ["benchmark_operator.py", *argv]), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return benchmark_operator.main()

    def test_cpu_golden_gradients_validate_and_performance(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"MeshInteraction.py"
            source.write_text(TOY)
            common=["--file",str(source),"--device","cpu","--profile","small","--with-backward"]
            golden=root/"golden"
            self.assertEqual(self.invoke(common+["--mode","golden","--output",str(golden)]),0)
            grads=load_tree(golden/"gradients.npz")
            np.testing.assert_allclose(grads["parameters"]["w"], np.arange(6.).reshape(3,2).T @ np.ones((3,2)))
            np.testing.assert_allclose(grads["inputs"][0], np.tile([3.,7.],(3,1)))
            np.testing.assert_allclose(grads["inputs"][1], np.full((3,2),3.))
            for mode in ("validate","performance"):
                output=root/(mode+".json")
                argv=common+["--mode",mode,"--golden",str(golden),"--dtype","fp32","--output",str(output),"--warmup","0","--iterations","2","--accept-grade","S"]
                self.assertEqual(self.invoke(argv),0)
                result=json.loads(output.read_text())
                self.assertEqual(result["framework"],"jax")
                if mode=="validate": self.assertEqual(result["accuracy_grade"],"S")
                else:
                    self.assertGreater(result["metrics"]["kernel_time_us"],0)
                    self.assertEqual(result["timing_scope"],"forward_backward")
            # Replaying a modified source must fail instead of using stale goldens.
            source.write_text(TOY+"\n# changed source\n")
            self.assertEqual(self.invoke(common+["--mode","validate","--golden",str(golden),"--output",str(root/"stale.json")]),1)


if __name__ == "__main__": unittest.main()
