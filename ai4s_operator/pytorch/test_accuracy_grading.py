"""Small synthetic policy checks; never load or execute the AI4S operators."""
import json
import unittest
from pathlib import Path

from accuracy_grading import (compare_tensor, grade_cfg, grade_threshold, grade_window_settled, is_pass,
                              load_policy, select_grade, select_validation_result, worst_grade)

try:
    import torch
except ImportError:
    torch = None

HERE = Path(__file__).resolve().parent


def _cfg():
    return grade_cfg(load_policy())


def _gf(*grades, fraction=0.999):
    return {g: fraction for g in grades}


class PolicyTests(unittest.TestCase):
    def test_grade_window_stops_after_consecutive_matching_samples(self):
        cfg = _cfg()
        self.assertFalse(grade_window_settled(["A"] * 9, 10, cfg))
        self.assertTrue(grade_window_settled(["A"] * 10, 10, cfg))
        self.assertFalse(grade_window_settled(["S"] + ["A"] * 9, 10, cfg))
        self.assertTrue(grade_window_settled(["S"] + ["A"] * 10, 10, cfg))
        self.assertFalse(grade_window_settled(["A", "B"] * 50, 10, cfg))

    def test_grade_window_overrides_historical_median_and_agreement(self):
        cfg = _cfg()
        grades = ["A", "S"] * 10 + ["B"] * 10
        runs = [{"accuracy_grade": grade, "metrics": {"cosine_similarity": 0.99}}
                for grade in grades]
        self.assertTrue(grade_window_settled(grades, 10, cfg))
        result = select_validation_result(runs, 10, cfg)
        self.assertEqual(result["accuracy_grade"], "B")
        self.assertAlmostEqual(result["grade_agreement"], 1 / 3)
        self.assertFalse(result.get("undetermined", False))

    def test_unsettled_window_uses_existing_median_and_agreement_fallback(self):
        cfg = _cfg()
        runs = [{"accuracy_grade": grade} for grade in ["A", "A", "B", "B", "B"] * 20]
        result = select_validation_result(runs, 10, cfg)
        self.assertEqual(result["accuracy_grade"], "B")
        self.assertEqual(result["grade_agreement"], 0.6)
        self.assertFalse(result.get("undetermined", False))
        runs = [{"accuracy_grade": grade, "forward_grade": grade}
                for grade in ["A", "B"] * 50]
        result = select_validation_result(runs, 10, cfg)
        self.assertEqual(result["accuracy_grade"], "B")
        self.assertEqual(result["forward_grade"], "B")
        self.assertEqual(result["grade_agreement"], 0.5)
        self.assertTrue(result["undetermined"])
        self.assertEqual([r["accuracy_grade"] for r in runs], ["A", "B"] * 50)

    def test_exact_99_9_percent_boundary(self):
        cfg, gf = _cfg(), _gf("S", "A", "B")
        self.assertEqual(select_grade({"S": 999, "A": 1000, "B": 1000}, 1000, gf, False, cfg), "S")
        self.assertEqual(select_grade({"S": 998, "A": 999, "B": 1000}, 1000, gf, False, cfg), "A")
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 999}, 1000, gf, False, cfg), "B")
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 998}, 1000, gf, False, cfg), "C")

    def test_small_tensors_do_not_allow_one_outlier(self):
        self.assertEqual(select_grade({"S": 998, "A": 998, "B": 998}, 999, _gf("S", "A", "B"), False, _cfg()), "C")

    def test_missing_and_fatal_are_distinct(self):
        cfg, gf = _cfg(), _gf("S", "A", "B")
        self.assertIsNone(select_grade({}, 0, gf, False, cfg))
        self.assertEqual(select_grade({}, 0, gf, True, cfg), "F")
        self.assertEqual(worst_grade(["S", None, "B"], cfg), "B")

    def test_relaxation_does_not_change_S(self):
        policy, cfg = load_policy(), _cfg()
        s1 = grade_threshold(policy, "fp64", "S", 1, cfg)[:2]
        s3 = grade_threshold(policy, "fp64", "S", 3, cfg)[:2]
        a1 = grade_threshold(policy, "fp64", "A", 1, cfg)[:2]
        a3 = grade_threshold(policy, "fp64", "A", 3, cfg)[:2]
        self.assertEqual(s1, s3)
        self.assertEqual(list(a3), [3 * v for v in a1])

    def test_per_grade_fraction_is_independent(self):
        cfg = _cfg()
        gf = {"S": 0.999, "A": 0.99, "B": 0.95}
        # S misses 0.999 but A meets its own looser 0.99 gate.
        self.assertEqual(select_grade({"S": 995, "A": 995, "B": 1000}, 1000, gf, False, cfg), "A")

    def test_is_pass_uses_config_order(self):
        policy = load_policy()
        self.assertTrue(is_pass(policy, "S", "B"))
        self.assertTrue(is_pass(policy, "B", "B"))
        self.assertFalse(is_pass(policy, "C", "B"))
        self.assertFalse(is_pass(policy, None, "B"))


class PassFailPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads((HERE.parent / "accuracy_policy_passfail.json").read_text())

    def test_pass_fail_ladder(self):
        cfg = grade_cfg(self.policy)
        self.assertEqual(cfg["tolerance_grades"], ["pass"])
        self.assertEqual(cfg["fail_grade"], "fail")
        self.assertEqual(select_grade({"pass": 1000}, 1000, {"pass": 1.0}, False, cfg), "pass")
        self.assertEqual(select_grade({"pass": 999}, 1000, {"pass": 1.0}, False, cfg), "fail")
        self.assertTrue(is_pass(self.policy, "pass"))
        self.assertFalse(is_pass(self.policy, "fail"))

    @unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
    def test_single_outlier_fails_under_passfail(self):
        ref = torch.ones(1000, dtype=torch.float64)
        act = ref.clone()
        act[0] = 10  # 0.1% outlier: multi-grade allows (S), pass/fail fraction 1.0 rejects
        self.assertEqual(compare_tensor(act, ref, "fp32", self.policy)["accuracy_grade"], "fail")


class CustomGradeTests(unittest.TestCase):
    def test_added_grade_is_used(self):
        policy = load_policy()
        policy["grades"]["order"] = ["S", "A+", "A", "B", "C", "F"]
        policy["grades"]["tolerance_grades"] = ["S", "A+", "A", "B"]
        policy["thresholds"]["fp32"]["A+"] = {"atol": 5e-8, "rtol": 5e-6, "fraction": 0.99}
        cfg = grade_cfg(policy)
        gf = {g: policy["thresholds"]["fp32"][g]["fraction"] for g in cfg["tolerance_grades"]}
        # S gate (0.999) missed at 995/1000, A+ gate (0.99) met -> A+.
        self.assertEqual(select_grade({"S": 995, "A+": 995, "A": 1000, "B": 1000}, 1000, gf, False, cfg), "A+")
        self.assertEqual(cfg["rank"]["A+"], 1)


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
