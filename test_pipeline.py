"""Small deterministic tests. No network, raw data or fitted estimator is needed."""
import unittest
import numpy as np
import pandas as pd
from signals import make_folds, subject, pair_events, features, RHYTHM, SHAPE
from run import evaluate, MODELS


class PipelineTests(unittest.TestCase):
    def test_split(self):
        lookup = make_folds()
        self.assertEqual(len(lookup), 44)
        self.assertEqual(len({subject(r) for r in lookup}), 43)
        self.assertEqual(lookup["201"], lookup["202"])
        self.assertEqual(set(lookup.values()), {1, 2, 3, 4, 5})
        self.assertTrue(set(lookup).isdisjoint({"102", "104", "107", "217"}))

    def test_greedy_pairing(self):
        det = np.array([50, 99, 354, 555])
        ref = np.array([100, 300, 500])
        match, taken = pair_events(det, ref)
        np.testing.assert_array_equal(match, [-1, 0, 1, -1])
        np.testing.assert_array_equal(taken, [True, True, False])

    def test_edge_and_timing(self):
        peaks = np.array([1, 361, 541, 1081, 1441])
        frame = features(np.sin(np.arange(1444) * .14), peaks)
        self.assertEqual(frame.shape, (5, 36))
        self.assertEqual(list(frame.columns), RHYTHM + SHAPE)
        self.assertAlmostEqual(frame.rr_pre.iloc[2], .5)
        self.assertAlmostEqual(frame.rr_post.iloc[2], 1.5)

    def test_misses_and_extra_calls(self):
        rows = pd.DataFrame(dict(record=["100"]*4, symbol=["V", "N", "unmatched", "V"]))
        for arm in MODELS:
            rows[arm] = [.5, .8, .6, .1]
        meta = pd.DataFrame([dict(record="100", subject="100", fold=1, pvc=3)])
        _, scores, _ = evaluate(rows, meta)
        # One undetected PVC, one misclassified PVC and two false alarms.
        for row in scores.itertuples():
            self.assertEqual((row.tp, row.fp, row.fn), (1, 2, 2))
            self.assertAlmostEqual(row.f1, 1/3)


if __name__ == "__main__":
    unittest.main()
