"""Small synthetic policy checks; never load or execute the 95 AI4S operators."""
import unittest

from accuracy_grading import compare_tensor, effective_thresholds, load_policy, select_grade, worst_grade

try:
    import torch
except ImportError:
    torch = None


class PolicyTests(unittest.TestCase):
    def test_exact_99_9_percent_boundary(self):
        self.assertEqual(select_grade({"S": 999, "A": 1000, "B": 1000}, 1000), "S")
        self.assertEqual(select_grade({"S": 998, "A": 999, "B": 1000}, 1000), "A")
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 999}, 1000), "B")
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 998}, 1000), "C")

    def test_small_tensors_do_not_allow_one_outlier(self):
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 998}, 999), "C")

    def test_missing_and_fatal_are_distinct(self):
        self.assertIsNone(select_grade({}, 0))
        self.assertEqual(select_grade({}, 0, fatal=True), "F")
        self.assertEqual(worst_grade(["S", None, "B"]), "B")

    def test_relaxation_does_not_change_S(self):
        policy = load_policy()
        normal = effective_thresholds(policy, "fp64")
        relaxed = effective_thresholds(policy, "fp64", 3)
        self.assertEqual(normal["S"], relaxed["S"])
        self.assertEqual(relaxed["A"], [3 * v for v in normal["A"]])


@unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
class TensorTests(unittest.TestCase):
    def compare(self, a, b, dtype="fp32"):
        return compare_tensor(a, b, dtype, load_policy())

    def test_rare_outlier_is_allowed(self):
        reference = torch.ones(1000, dtype=torch.float64)
        actual = reference.clone()
        actual[0] = 10
        self.assertEqual(self.compare(actual, reference)["accuracy_grade"], "S")
        actual[1] = 10
        self.assertEqual(self.compare(actual, reference)["accuracy_grade"], "C")

    def test_zero_reference_and_legitimate_infinite_mask(self):
        ref = torch.tensor([0., 0., float("-inf")], dtype=torch.float64)
        result = self.compare(ref, ref)
        self.assertEqual(result["accuracy_grade"], "S")
        self.assertIsNone(result["metrics"]["cosine_similarity"])

    def test_unexpected_nan_is_fatal(self):
        self.assertEqual(self.compare(torch.tensor([float("nan")]), torch.ones(1))["accuracy_grade"], "F")

    def test_nonzero_reference_collapsing_to_zero_is_fatal(self):
        self.assertEqual(self.compare(torch.zeros(2), torch.ones(2))["accuracy_grade"], "F")

    def test_small_ftz_is_not_fatal(self):
        result = self.compare(torch.zeros(2), torch.full((2,), 1e-40, dtype=torch.float64))
        self.assertIn(result["accuracy_grade"], ("S", "A"))

    def test_fp64_error_is_not_erased_by_fp32_cast(self):
        result = self.compare(torch.tensor([1. + 1e-8], dtype=torch.float64),
                              torch.tensor([1.], dtype=torch.float64), "fp64")
        self.assertEqual(result["accuracy_grade"], "C")
        self.assertGreater(result["metrics"]["max_atol"], 1e-9)

    def test_int64_indices_remain_exact(self):
        result = self.compare(torch.tensor([2**60 + 1]), torch.tensor([2**60]))
        self.assertEqual(result["accuracy_grade"], "C")

    def test_complex_imaginary_error_is_not_discarded(self):
        result = self.compare(torch.tensor([1.+1.j]), torch.tensor([1.+0.j]))
        self.assertEqual(result["accuracy_grade"], "C")


if __name__ == "__main__":
    unittest.main()
