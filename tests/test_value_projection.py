"""不等宽、自适应断点下的凹性投影验收，不启动场景实验。"""
import unittest

from value_function import PiecewiseLinearVF


class WidthWeightedProjectionTests(unittest.TestCase):
    def test_pooled_interval_preserves_its_total_value_increment(self):
        vf = PiecewiseLinearVF([0, 1, 10], [0.0, 10.0], intercept=7.0)
        end_value = vf.evaluate(10)
        vf._project_concave()
        self.assertEqual(vf.slopes, [9.0, 9.0])
        self.assertEqual(vf.evaluate(10), end_value)
        # 投影仍会改变内部点，日志必须保留这类拟合失真。
        self.assertEqual(vf.evaluate(1), 16.0)

    def test_subdivision_does_not_change_projection_weight(self):
        coarse = PiecewiseLinearVF([0, 1, 10, 20], [0.0, 10.0, -5.0])
        refined = PiecewiseLinearVF([0, 1, 4, 10, 20], [0.0, 10.0, 10.0, -5.0])
        coarse._project_concave()
        refined._project_concave()
        for fleet in [0, 1, 2, 4, 7, 10, 15, 20, 25]:
            self.assertAlmostEqual(coarse.evaluate(fleet), refined.evaluate(fleet))
        self.assertEqual(coarse.slopes[-1], -5.0)

    def test_concave_slopes_and_counts_are_unchanged(self):
        vf = PiecewiseLinearVF([0, 3, 10, 11], [20.0, 5.0, -2.0])
        vf.visit_counts = [2, 7, 3]
        vf._project_concave()
        self.assertEqual(vf.slopes, [20.0, 5.0, -2.0])
        self.assertEqual(vf.visit_counts, [2, 7, 3])

    def test_only_observed_segments_increment_counts_even_when_projection_spreads(self):
        vf = PiecewiseLinearVF([0, 1, 10], [10.0, 9.0], alpha_init=0.5)
        vf.update_slopes([0.0, 0.0], [True, False])
        self.assertEqual(vf.visit_counts, [2, 1])
        self.assertAlmostEqual(vf.slopes[0], 8.85)
        self.assertAlmostEqual(vf.slopes[1], 8.85)

    def test_invalid_breakpoints_are_rejected_before_weighted_projection(self):
        for points in ([0, 0, 10], [0, 10, 5], [0, float('inf')]):
            with self.assertRaises(ValueError):
                PiecewiseLinearVF(points)


if __name__ == '__main__':
    unittest.main()
