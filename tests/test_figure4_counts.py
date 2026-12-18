"""Regression tests for the fixed 81-region Figure 4 counts."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest

import pandas as pd

from scripts.reproduce_four_category_figure import RHO, STEM, bar_counts, report_counts


class Figure4Counts(unittest.TestCase):
    def test_paper_bars(self):
        path = Path(__file__).resolve().parents[1] / "results/rq1" / (STEM + "_regions.csv")
        rows = pd.read_csv(path, float_precision="round_trip")
        counts, totals = bar_counts(rows)
        expected = {
            "Control flow": (28, [21, 21, 21, 21]),
            "Calls / returns": (24, [18, 18, 18, 18]),
            "Array expressions": (12, [10, 9, 9, 9]),
            "Scalar / other": (17, [14, 13, 13, 13]),
        }
        self.assertEqual(totals.sum(), 81)
        for group, (size, values) in expected.items():
            self.assertEqual(totals[group], size)
            self.assertEqual(counts.loc[group, RHO].tolist(), values)
        log = StringIO()
        with redirect_stdout(log):
            report_counts(rows)
        self.assertIn("75.0%–83.3%", log.getvalue())
        self.assertIn("11 at 75%, 5 above 75%", log.getvalue())
        self.assertIn("Control flow: gaze_qwen 21/28 (75.0%)", log.getvalue())

    def test_below_at_and_above_target_are_all_counted(self):
        rows = pd.DataFrame(dict(region_id=range(4), alternative_section=["X"] * 4))
        rows[RHO[0]] = [0, -0.5, 0.1, 0.2]
        rows[RHO[1]] = [0.01, 0.02, 0.03, 0]
        rows[RHO[2]] = [0.75] * 4
        rows[RHO[3]] = [-0.1] * 4
        before = rows.copy()
        log = StringIO()
        with redirect_stdout(log):
            counts, totals = report_counts(rows)
        self.assertEqual(counts.loc["X"].tolist(), [2, 3, 4, 0])
        self.assertEqual(totals["X"], 4)
        self.assertIn("2 below 75%, 1 at 75%, 1 above 75%", log.getvalue())
        self.assertIn("0/4 regions have ρ > 0.75", log.getvalue())
        pd.testing.assert_frame_equal(rows, before)

    def test_fixed_region_set_contains_all_324_correlations(self):
        path = Path(__file__).resolve().parents[1] / "results/rq1" / (STEM + "_regions.csv")
        rows = pd.read_csv(path, float_precision="round_trip")
        self.assertEqual(rows[RHO].shape, (81, 4))
        self.assertTrue(rows[RHO].notna().all().all())
        self.assertEqual(rows[RHO].size, 324)
        for removed in ["was_in_previous75", "previous_category", "added_region",
                        "category_changed", "included", "exclusion_reason"]:
            self.assertNotIn(removed, rows.columns)

    def test_80_bar_segments(self):
        path = Path(__file__).resolve().parents[1] / "results/rq1" / (STEM + "_percentages.csv")
        percentages = pd.read_csv(path, float_precision="round_trip")
        self.assertEqual(len(percentages), 80)
        self.assertFalse(percentages.duplicated(["panel", "section", "band"]).any())
        self.assertEqual(set(percentages.groupby(["panel", "section"]).size()), {5})


if __name__ == "__main__":
    unittest.main()
