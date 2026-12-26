"""Recompute event counts from an existing run and compare to the bundled reference."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from download import ROOT


def verify(folder):
    read = lambda name: pd.read_csv(folder / name, float_precision="round_trip")
    records, results = read("records.csv"), read("scores.csv")
    pred = read("predictions.csv.gz")
    assert len(records) == 44 and records.subject.nunique() == 43
    assert records.groupby("subject").fold.nunique().max() == 1
    assert records.reference.sum() == 100733 and records.pvc.sum() == 6903
    assert len(pred) == records.detected.sum()
    assert pred.groupby("subject").fold.nunique().max() == 1
    assert not pred.duplicated(["record", "sample"]).any()
    matched = pred.ref_sample >= 0
    assert matched.equals(pred.symbol != "unmatched")
    assert not pred[matched].duplicated(["record", "ref_sample"]).any()
    assert (pred.loc[matched, "sample"] - pred.loc[matched, "ref_sample"]).abs().max() <= 54
    assert matched.sum() == records.matched.sum()
    pos = pred.symbol == "V"
    assert pos.sum() + records.missed_v.sum() == records.pvc.sum()
    for row in results.itertuples():
        alert = pred[row.model] >= .5
        hit = int(sum(alert & pos))
        extra = int(sum(alert)) - hit
        miss = 6903 - hit
        assert (hit, extra, miss) == (row.tp, row.fp, row.fn)
        np.testing.assert_allclose([hit/(hit+extra), hit/6903, 2*hit/(hit+6903+extra)],
                                   [row.precision, row.recall, row.f1], atol=1e-8)
    print("Independent event counts, reference pairing and subject split checks passed.")
    baseline = pd.read_csv(ROOT / "results" / "scores.csv")
    print("Largest absolute F1 difference from bundled scores:",
          (baseline.set_index("model").f1 - results.set_index("model").f1).abs().max())
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "results")
    verify(parser.parse_args().folder)
