"""Synthetic numerical policy checks; no supplied AI4S operator is executed."""
import unittest
import numpy as np
from accuracy_grading import compare_outputs, compare_tensor, effective_thresholds, load_policy, select_grade


class GradingTests(unittest.TestCase):
    def compare(self, x, y, dtype="fp32"):
        return compare_tensor(np.asarray(x), np.asarray(y), dtype, load_policy())

    def test_exact_boundary(self):
        self.assertEqual(select_grade({"S":999,"A":1000,"B":1000},1000),"S")
        self.assertEqual(select_grade({"S":998,"A":998,"B":998},999),"C")

    def test_all_grades(self):
        for delta, grade in ((0.,"S"),(5e-6,"A"),(5e-5,"B"),(1e-2,"C")):
            self.assertEqual(self.compare([1.+delta],[1.])["accuracy_grade"],grade)

    def test_rare_outlier(self):
        x, y = np.ones(1000), np.ones(1000)
        x[0] = 10
        self.assertEqual(self.compare(x,y)["accuracy_grade"],"S")
        x[1] = 10
        self.assertEqual(self.compare(x,y)["accuracy_grade"],"C")

    def test_nonfinite_masks_and_zero(self):
        r = self.compare([0.,-np.inf],[0.,-np.inf])
        self.assertEqual(r["accuracy_grade"],"S")
        self.assertIsNone(r["metrics"]["cosine_similarity"])
        self.assertEqual(self.compare([np.nan],[1.])["accuracy_grade"],"F")
        self.assertEqual(self.compare([np.inf],[-np.inf])["accuracy_grade"],"F")
        self.assertEqual(self.compare([0.],[1.])["accuracy_grade"],"F")
        with self.assertRaises(ValueError): self.compare([1.],[np.nan])

    def test_ftz_and_fp64(self):
        self.assertIn(self.compare([0.],[1e-40])["accuracy_grade"],("S","A"))
        self.assertEqual(self.compare([1.+1e-8],[1.],"fp64")["accuracy_grade"],"C")

    def test_integer_complex_shape(self):
        self.assertEqual(self.compare([2**60+1],[2**60])["accuracy_grade"],"C")
        self.assertEqual(self.compare([1.+1.j],[1.+0.j])["accuracy_grade"],"C")
        with self.assertRaises(ValueError): self.compare([1.],[[1.]])

    def test_empty_and_multiple_outputs(self):
        self.assertIsNone(self.compare([],[])["accuracy_grade"])
        result=compare_outputs((np.ones(2),np.array([2.])),(np.ones(2),np.array([1.])),"fp32",load_policy())
        self.assertEqual(result["accuracy_grade"],"C")
        self.assertAlmostEqual(result["metrics"]["mean_atol"],1/3)

    def test_factor_and_cosine(self):
        policy=load_policy()
        self.assertEqual(effective_thresholds(policy, "fp32", 3)["S"],
                         effective_thresholds(policy, "fp32", 1)["S"])
        self.assertAlmostEqual(self.compare([1e200,2e200],[1e200,2e200])["metrics"]["cosine_similarity"],1.)


if __name__ == "__main__": unittest.main()
