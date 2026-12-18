"""Small regression checks for the review helpers."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from cogadapt.depth_control import select_blocks
from cogadapt.selection_qwen import METRIC_WEIGHTS
from scripts.summarize_regions import COLUMNS, summarize
from scripts.verify_artifact import exact_mcnemar


class ControlTests(unittest.TestCase):
    def test_six_saved_masks(self):
        path = Path(__file__).resolve().parents[1] / "results/rq3/selection_examples.json"
        examples = json.loads(path.read_text())
        self.assertEqual(len(examples), 6)
        for row in examples:
            args = row["model"], row["metrics"], row["difficulty_z"]
            self.assertEqual(select_blocks(*args), row["active_blocks"])
            self.assertEqual(len(select_blocks(*args, with_prior=False)), row["width"])

    def test_depth_free_ranking_and_thresholds(self):
        for model, n, anchor in [("qwen", 48, 39), ("glm", 47, 38)]:
            # Highest model-only scores are at the first blocks, far from the prior.
            metrics = {k: -np.arange(n, dtype=float) for k in METRIC_WEIGHTS}
            for z, k in [(-0.51, 4), (-0.5, 6), (0.5, 6), (0.51, 10)]:
                self.assertEqual(select_blocks(model, metrics, z, with_prior=False), list(range(k)))
                self.assertEqual(len(select_blocks(model, metrics, z)), k)
            self.assertIn(anchor, select_blocks(model, metrics, 1))
            self.assertNotIn(anchor, select_blocks(model, metrics, 1, with_prior=False))
            tied = {name: np.zeros(n) for name in METRIC_WEIGHTS}
            self.assertEqual(select_blocks(model, tied, 0, with_prior=False), list(range(n-6, n)))

    def test_all_signs_are_retained(self):
        rows = pd.DataFrame(dict(region_id=range(5), program_id=[1, 1, 2, 3, 4],
                                 n_common_tokens=[5, 6, 8, 4, 5]))
        for col in COLUMNS:
            rows[col] = [-0.5, 0, 0.8, 0.9, 0.4]
        rows.loc[4, COLUMNS[0]] = np.nan
        result = summarize(rows, draws=50)
        self.assertTrue((result.eligible == 3).all())
        self.assertTrue((result.positive == 1).all())
        self.assertTrue((result["median"] == 0).all())
        self.assertTrue((result.programs == 2).all())
        with self.assertRaises(ValueError):
            summarize(pd.concat([rows, rows]))

    def test_exact_p(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(12, 1), 0.00341796875)
        self.assertEqual(exact_mcnemar(1, 12), exact_mcnemar(12, 1))
        self.assertAlmostEqual(exact_mcnemar(21, 2), 0.00006604194641113281)
