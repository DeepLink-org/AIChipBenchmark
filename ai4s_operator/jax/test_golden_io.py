"""Golden archives and adapter wiring tested without importing JAX operators."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from golden_io import file_hash, load_tree, save_tree
from operator_adapters import ATTRIBUTE_PARAMS, CORES, bind_forward, configure_profile, create_case


class GoldenTests(unittest.TestCase):
    def test_roundtrip_without_pickle(self):
        tree={"params":{"w":np.array([1.+2.j])},"values":(np.arange(3.),),"indices":[np.array([2**60],dtype=np.int64)],"static":{"eps":1e-5,"unused":None}}
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"case.npz"
            save_tree(p,tree)
            restored=load_tree(p)
            self.assertIsInstance(restored["values"],tuple)
            self.assertIsInstance(restored["indices"],list)
            np.testing.assert_array_equal(restored["params"]["w"],tree["params"]["w"])
            np.testing.assert_array_equal(restored["indices"][0],tree["indices"][0])
            self.assertEqual(restored["static"],tree["static"])
            digest=file_hash(p)
            save_tree(p,tree)
            self.assertEqual(file_hash(p),digest)
            with np.load(p,allow_pickle=False) as data: self.assertIn("__tree__",data)

    def test_reject_object_arrays(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError): save_tree(Path(tmp)/"x.npz",np.array([object()]))

    def test_dict_adapters_pass_all_dynamic_arguments(self):
        for name,core in CORES.items():
            if name=="MeshMessagePassingEdgeNodeUpdate": continue
            mock=Mock(return_value="result")
            mod=SimpleNamespace(**{core:mock})
            fn=bind_forward(mod,name,{})
            self.assertEqual(fn({"w":1},(2,3),(4,5)),"result")
            mock.assert_called_once_with({"w":1},2,3,4,5)

    def test_attribute_adapter_and_profile(self):
        name="MeshMessagePassingEdgeNodeUpdate"
        params={key:i for i,key in enumerate(ATTRIBUTE_PARAMS)}
        mock=Mock(return_value="result")
        mod=SimpleNamespace(NUM_NODES=40962,LATENT=512,**{CORES[name]:mock})
        configure_profile(mod,name,"small")
        self.assertEqual((mod.NUM_NODES,mod.LATENT),(64,16))
        fn=bind_forward(mod,name,{"eps":1e-5})
        fn(params,("nodes","edges"),("senders","receivers"))
        mock.assert_called_once_with("nodes","edges","senders","receivers",*range(12),eps=1e-5)
        model=SimpleNamespace(**params,senders="s",receivers="r",eps=1e-5)
        mod.Model=Mock(return_value=model)
        mod.get_init_inputs=lambda:[64,256,1,16]
        mod.get_inputs=lambda:["n","e"]
        case=create_case(mod,name,17)
        self.assertEqual(case["params"],params)
        self.assertEqual(case["indices"],("s","r"))
        mod.Model.assert_called_once_with(64,256,1,16,seed=17)


if __name__ == "__main__": unittest.main()
