"""Consistency checks on the saved experiment. No training data are required."""
import json
import unittest
import numpy as np
import pandas as pd
from src.prepare import OUT


class SavedExperimentTests(unittest.TestCase):
    def test_three_seeds_per_model(self):
        """Each detector must have one final result per planned random seed."""
        runs = pd.read_csv(OUT / "runs.csv")
        # Grid search can repeat seed 42. Only the selected fits count here.
        selected = pd.read_csv(OUT / "validation.csv").query("selected")
        models = {"Logistic", "HistGB", "MLP"}
        # Check both sides of the handoff so a missing seed cannot be hidden by a duplicate.
        for source, table in [("test", runs), ("validation", selected)]:
            self.assertEqual(set(table["model"]), models, source)
            for model in sorted(models):
                with self.subTest(source=source, model=model):
                    seeds = table.loc[table["model"] == model, "seed"].tolist()
                    # Row order is irrelevant, but missing or duplicate seeds fail.
                    self.assertCountEqual(seeds, [42, 1024, 2026])

    def test_accounting(self):
        a = json.loads((OUT / "audit.json").read_text())
        support = pd.read_csv(OUT / "classes.csv", index_col=0)
        # Raw duplicates are already included in repeated feature keys. Count them only once.
        self.assertEqual(a["raw_rows"], a["repeated_feature_keys"] +
                         a["post_scale_exclusions"] + a["ratio_exclusions"] + a["rows"])
        self.assertEqual(support.sum().tolist(), [a[k] for k in support])
        self.assertEqual((100 * support.sum()).tolist(), [s * a["rows"] for s in (70, 15, 15)])
        overlap = pd.read_csv(OUT / "overlap.csv")
        self.assertEqual(len(overlap), 3)
        self.assertEqual(overlap[["shared_captures", "shared_vectors"]].to_numpy().sum(), 0)
        manifest = pd.read_csv(OUT / "captures.csv")
        self.assertTrue(manifest.file.is_unique)
        self.assertEqual(manifest.used.sum(), a["rows"])

    def test_locked_thresholds_and_metrics(self):
        key = ["model", "seed"]
        selected = pd.read_csv(OUT / "validation.csv").query("selected").set_index(key)
        self.assertTrue((selected.val_fpr <= .01).all())
        all_runs = pd.read_csv(OUT / "runs.csv").set_index(key)
        self.assertEqual(len(all_runs), 9)
        self.assertTrue(all_runs.index.is_unique)
        # Compare by model and seed so CSV row order cannot mask a changed cutoff.
        np.testing.assert_array_equal(all_runs.threshold, selected.loc[all_runs.index].threshold)
        counts = ["tn", "fp", "fn", "tp"]
        slices = pd.read_csv(OUT / "slices.csv")
        # The two Friday afternoon files must reconstruct every cell of the full test matrix.
        totals = slices.groupby(key)[counts].sum()
        np.testing.assert_array_equal(totals.loc[all_runs.index], all_runs[counts])
        for row in all_runs.itertuples():
            self.assertAlmostEqual(row.recall, row.tp / (row.tp + row.fn))
            self.assertAlmostEqual(row.fpr, row.fp / (row.fp + row.tn))
            self.assertAlmostEqual(row.precision, row.tp / max(1, row.tp + row.fp))
            # Treat each class in turn as positive. Weight the two F1 values by support for weighted F1.
            attack_f1 = 2 * row.tp / (2 * row.tp + row.fp + row.fn)
            benign_f1 = 2 * row.tn / (2 * row.tn + row.fp + row.fn)
            self.assertAlmostEqual(row.macro_f1, (attack_f1 + benign_f1) / 2)
            self.assertAlmostEqual(row.weighted_f1, attack_f1 * row.prevalence +
                                   benign_f1 * (1 - row.prevalence))
        self.assertGreaterEqual(len(pd.read_csv(OUT / "cases.csv")), 3)


if __name__ == "__main__":
    unittest.main()
