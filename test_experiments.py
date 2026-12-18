import csv
import unittest

import numpy as np

from scripts.common import (FOLD_FILE, N_FOLDS, best_threshold, f1_mcc, inner_group_folds,
                            signed_log1p)


class HelperTests(unittest.TestCase):
    def test_f1_mcc_match_sklearn(self):
        from sklearn.metrics import f1_score, matthews_corrcoef
        rng = np.random.RandomState(0)
        for _ in range(20):
            y = rng.randint(0, 2, 200)
            pred = rng.randint(0, 2, 200)
            f1, mcc = f1_mcc(y, pred)
            self.assertAlmostEqual(f1, f1_score(y, pred), places=12)
            self.assertAlmostEqual(mcc, matthews_corrcoef(y, pred), places=12)
        self.assertEqual(f1_mcc([0, 0, 1], [0, 0, 0]), (0.0, 0.0))

    def test_group_folds_keep_groups_whole_and_balanced(self):
        groups = np.array(["a"] * 50 + ["b"] * 30 + ["c"] * 20 + ["d"] * 20 + ["e"] * 10)
        folds = inner_group_folds(groups, 3)
        for g in set(groups):
            self.assertEqual(len(set(folds[groups == g])), 1)
        self.assertEqual(sorted(np.bincount(folds)), [40, 40, 50])
        np.testing.assert_array_equal(folds, inner_group_folds(groups[::-1], 3)[::-1])

    def test_threshold_separates_clean_scores(self):
        y = np.array([0] * 80 + [1] * 20)
        prob = np.concatenate([np.linspace(0, 0.4, 80), np.linspace(0.6, 1, 20)])
        t = best_threshold(y, prob)
        self.assertEqual(f1_mcc(y, prob >= t), (1.0, 1.0))

    def test_signed_log(self):
        np.testing.assert_allclose(signed_log1p(np.array([-3.0, 0.0, 3.0])),
                                   [-np.log(4), 0.0, np.log(4)])


class StatisticsTests(unittest.TestCase):
    def test_holm_and_effect_size(self):
        from scripts.analyze import holm, paired_test
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        a = np.arange(10) + 1.0
        p, r = paired_test(a, np.zeros(10))
        self.assertEqual(r, 1.0)
        self.assertLess(p, 0.01)
        p, r = paired_test(np.zeros(10), a)
        self.assertEqual(r, -1.0)


class FoldFileTests(unittest.TestCase):
    def test_saved_split(self):
        with FOLD_FILE.open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(int(r["rows"]) for r in rows), 65278)
        self.assertEqual(sum(int(r["positives"]) for r in rows), 15824)
        fold_of_group = {}
        for r in rows:
            self.assertEqual(fold_of_group.setdefault(r["group"], r["fold"]), r["fold"])
        self.assertEqual(len({r["fold"] for r in rows}), N_FOLDS)
        eclipse = {r["project"] for r in rows if r["group"] == "eclipse"}
        self.assertEqual(eclipse, {"eclipse", "eclipse_jdt_core", "equinox", "pde_ui"})


if __name__ == "__main__":
    unittest.main()
