"""Fast offline checks. The synthetic tensors only exercise code paths."""
import unittest

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.benchmark import metrics
from src.models import fit_mlp, score, select_threshold, positive_weight
from src.prepare import balanced_indices, check_overlap


class PipelineTests(unittest.TestCase):
    def test_exact_ratios_with_order(self):
        picks = balanced_indices([1400002, 310000, 300003])
        self.assertEqual(list(map(len, picks)), [1400000, 300000, 300000])
        for indices in picks:
            self.assertTrue(np.all(np.diff(indices) > 0))

    def test_group_or_vector_reuse_is_rejected(self):
        meta = pd.DataFrame(dict(split=["train", "validation", "test"],
                                 capture=["A", "B", "C"]))
        check_overlap(meta, np.array([4, 5, 6]))
        with self.assertRaises(ValueError):
            check_overlap(meta, np.array([4, 5, 4]))
        meta.loc[2, "capture"] = "B"
        with self.assertRaises(ValueError):
            check_overlap(meta, np.array([4, 5, 6]))

    def test_budget_and_ties(self):
        y = np.array([1, 0, 1, 0, 0])
        p = np.array([.97, .92, .92, .1, .05])
        t, fpr, rec = select_threshold(y, p)
        self.assertEqual((t, fpr, rec), (.97, 0., .5))
        self.assertEqual(positive_weight(y), 1.5)
        # A locked threshold can exceed the FPR budget after distribution shift.
        self.assertAlmostEqual(metrics(y, p + .06, t)["fpr"], 1/3)

    def test_best_validation_weights_are_restored(self):
        torch.set_num_threads(1)
        x = np.random.default_rng(7).normal(size=(160, 5)).astype("float32")
        y = (x[:, 0] > 0).astype(int)
        model, _, history, epoch = fit_mlp(x[:100], y[:100], x[100:], y[100:],
                                           42, 0.001, 0.01, epochs=5, patience=2)
        ap = average_precision_score(y[100:], score(model, x[100:]))
        self.assertAlmostEqual(ap, max(h["val_ap"] for h in history))
        self.assertEqual(epoch, np.argmax([h["val_ap"] for h in history]) + 1)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
