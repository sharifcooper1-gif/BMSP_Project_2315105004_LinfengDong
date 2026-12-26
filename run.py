"""Offline, subject-disjoint PVC experiment. See README.md for the scoring definition."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from download import ROOT, RECORDS, prepare
from signals import RHYTHM, SHAPE, extract

MODELS = {"Timing": RHYTHM, "Shape": SHAPE, "Combined": SHAPE + RHYTHM}
SEED = 2026
THRESHOLD = 0.50


def collect():
    rows, meta = [], []
    for i, rec in enumerate(RECORDS, 1):
        block, info = extract(rec)
        rows.append(block)
        meta.append(info)
        print(f"{i:02d}/44  {rec}  {info['matched']}/{info['reference']} paired", flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(meta)


def cross_validate(data):
    cols = ["record", "subject", "fold", "sample", "ref_sample", "symbol"]
    out = data[cols].copy()
    y = (data.symbol == "V").astype(int)
    for name, features in MODELS.items():
        pred = np.full(len(data), np.nan)
        for f in range(1, 6):
            test = data.fold == f
            train = ~test & (data.symbol != "unmatched")
            assert set(data.subject[train]).isdisjoint(data.subject[test])
            model = HistGradientBoostingClassifier(
                max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
                learning_rate=0.08, l2_regularization=1.0, early_stopping=False,
                random_state=SEED)
            model.fit(data.loc[train, features], y[train],
                      sample_weight=np.where(y[train] == 1, 3.0, 1.0))
            pred[test] = model.predict_proba(data.loc[test, features])[:, 1]
            print(f"{name}  fold {f}  train={sum(train)}  test={sum(test)}", flush=True)
        assert np.isfinite(pred).all()
        out[name] = pred
    return out


def metrics(tp, fp, fn):
    def ratio(a, b):
        return a/b if b else np.nan
    return dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn))


def evaluate(pred, meta):
    records, summaries, folds = [], [], []
    for name in MODELS:
        for rec, block in pred.groupby("record"):
            label = block.symbol == "V"
            flag = block[name] >= THRESHOLD
            row = meta.loc[meta.record == rec].iloc[0]
            tp = int(sum(label & flag))
            fp = int(sum(~label & flag))
            fn = int(row.pvc - tp)  # includes missed detections
            records.append(dict(model=name, record=rec, subject=row.subject, fold=row.fold,
                                **metrics(tp, fp, fn)))
    detail = pd.DataFrame(records)
    for name, frame in detail.groupby("model", sort=False):
        counts = ["tp", "fp", "fn"]
        summaries.append(dict(model=name, **metrics(*frame[counts].sum())))
        for fold, single in frame.groupby("fold"):
            folds.append(dict(model=name, fold=fold, **metrics(*single[counts].sum())))
    return detail, pd.DataFrame(summaries), pd.DataFrame(folds)


def cluster_bootstrap(detail, draws=5000):
    """Reuse the same sampled subjects for both arms. Do not refit the classifiers."""
    groups = sorted(detail.subject.unique())
    take = np.random.default_rng(SEED).integers(len(groups), size=(draws, len(groups)))
    scores = {}
    for name in ["Combined", "Shape"]:
        tab = detail[detail.model == name].groupby("subject")[["tp", "fp", "fn"]].sum()
        tp, fp, fn = tab.loc[groups].to_numpy()[take].sum(axis=1).T
        scores[name] = 2 * tp / (2 * tp + fp + fn)
    scores["Combined minus Shape"] = scores["Combined"] - scores["Shape"]
    return pd.DataFrame([dict(comparison=k, low=np.quantile(v, .025), high=np.quantile(v, .975))
                         for k, v in scores.items()])


def write_results(folder, pred, meta):
    folder.mkdir(exist_ok=True, parents=True)
    detail, pooled, folds = evaluate(pred, meta)
    paired = pred.symbol != "unmatched"
    label = pred.symbol == "V"
    called = pred.Combined >= THRESHOLD
    assert len(pred) == meta.detected.sum() and paired.sum() == meta.matched.sum()
    assert label.sum() + meta.missed_v.sum() == meta.pvc.sum()
    assert (pooled.tp + pooled.fn == meta.pvc.sum()).all()
    errors = pred.loc[called & ~label].groupby(["symbol", "record"]).size().reset_index(name="fp")
    confusion = pd.crosstab(np.where(label[paired], "V", "other"),
                            np.where(called[paired], "V", "other"),
                            rownames=["reference"], colnames=["decision"])
    confusion.to_csv(folder / "matched_matrix.csv")
    for filename, frame in [("records", meta), ("scores", pooled), ("folds", folds),
                            ("per_record", detail), ("false_calls", errors),
                            ("bootstrap", cluster_bootstrap(detail))]:
        frame.to_csv(folder / (filename + ".csv"), index=False, float_format="%.9f")
    # Keep per-detection predictions local. Every decision can be reconstructed.
    pred.to_csv(folder / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(pooled.to_string(index=False), flush=True)
    return pooled, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Check local files without network access")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Output directory")
    args = parser.parse_args()
    prepare(args.offline)
    with threadpool_limits(limits=2):
        data, meta = collect()
        pred = cross_validate(data)
        pooled, folds = write_results(args.out, pred, meta)
        from plots import draw
        draw(args.out, pred, pooled, folds)
    print(f"Results written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
