"""Build features without reference labels, then pair detections with beat annotations."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import wfdb
from wfdb.processing import xqrs_detect
from download import DATA, RECORDS

FS = 360
TOL = 54  # 150 ms
BEATS = set("NLRBAaJSVrFejnE/fQ?")
RHYTHM = ["rr_pre", "rr_post", "pre_rel", "post_rel", "pre_post", "pair_rel"]
SHAPE = ["range_mv", "max_mv", "min_mv", "slope", "roughness", "abs_area",
         "energy_width", "central_frac", "pos_frac", "template_corr",
         "relative_range", "relative_width"] + [f"bin_{k:02d}" for k in range(18)]


def subject(rec):
    return "201" if str(rec) == "202" else str(rec)


def make_folds():
    # Interleave the sorted subjects, never separating records 201 and 202.
    groups = sorted({subject(r) for r in RECORDS})
    return {r: 1 + groups.index(subject(r)) % 5 for r in RECORDS}


def read_ecg(rec):
    record = wfdb.rdrecord(str(DATA / str(rec)))
    assert record.fs == FS and "MLII" in record.sig_name
    col = record.sig_name.index("MLII")
    assert record.units[col] == "mV"
    raw = record.p_signal[:, col].astype(float)
    assert np.isfinite(raw).all()
    sos = butter(3, [0.5, 40.0], fs=FS, btype="bandpass", output="sos")
    return raw, sosfiltfilt(sos, raw)


def reference(rec):
    annotation = wfdb.rdann(str(DATA / str(rec)), "atr")
    keep = np.array([s in BEATS for s in annotation.symbol])
    return annotation.sample[keep], np.asarray(annotation.symbol)[keep]


def pair_events(detections, refs, tolerance=TOL):
    """Closest pairs first, breaking ties by detection index then reference index."""
    lo = np.searchsorted(refs, detections - tolerance, side="left")
    hi = np.searchsorted(refs, detections + tolerance, side="right")
    candidates = [(abs(int(detections[i]) - int(refs[j])), i, j)
                  for i in range(len(detections)) for j in range(lo[i], hi[i])]
    match = np.full(len(detections), -1, dtype=int)
    taken = np.zeros(len(refs), dtype=bool)
    for _, i, j in sorted(candidates):
        if match[i] < 0 and not taken[j]:
            match[i], taken[j] = j, True
    return match, taken


def features(filtered, peaks):
    """One row per automatic detection. Each recording supplies its own unlabeled template."""
    eps = 1e-10
    rr = np.diff(peaks) / FS
    typical = np.median(rr)
    pre = np.r_[typical, rr]
    post = np.r_[rr, typical]
    local = pd.Series(pre).rolling(21, center=True, min_periods=1).median().to_numpy()
    timing = np.column_stack([pre, post, pre/local, post/local, pre/post, (pre+post)/local])

    # 180 points: [-200, +300) ms. Reflect boundary samples for the first/last beat.
    windows = np.pad(filtered, (72, 108), mode="reflect")[peaks[:, None] + np.arange(180)]
    windows -= np.median(windows[:, :25], axis=1, keepdims=True)
    core = windows[:, 36:108]  # [-100, 100) ms
    span = np.ptp(core, axis=1) + eps
    slope = np.abs(np.diff(core, axis=1))
    ab = np.abs(core)
    power = core**2
    total = power.sum(axis=1) + eps
    width = total / (power.max(axis=1) + eps) * 1000 / FS
    detrended = windows - windows.mean(axis=1, keepdims=True)
    template = np.median(windows, axis=0)
    template -= template.mean()
    corr = (detrended @ template) / (np.linalg.norm(detrended, axis=1) *
                                    np.linalg.norm(template) + eps)
    shape = np.column_stack([
        span, core.max(axis=1), core.min(axis=1), slope.max(axis=1) * FS,
        slope.sum(axis=1)/span, ab.sum(axis=1)/FS, width,
        power[:, 22:50].sum(axis=1)/total,
        np.maximum(core, 0).sum(axis=1)/(ab.sum(axis=1) + eps), corr,
        span/np.median(span), width/(np.median(width) + eps),
        windows.reshape(-1, 18, 10).mean(axis=2)/span[:, None]])
    matrix = np.column_stack([timing, shape])
    assert np.isfinite(matrix).all()
    return pd.DataFrame(matrix, columns=RHYTHM + SHAPE)


def extract(rec):
    raw, filtered = read_ecg(rec)
    peaks = xqrs_detect(sig=raw, fs=FS, verbose=False)
    assert len(peaks) > 2 and np.all(np.diff(peaks) > 0)
    result = features(filtered, peaks)
    # Annotation files are first used here, after signal processing.
    positions, symbols = reference(rec)
    paired, taken = pair_events(peaks, positions)
    ok = paired >= 0
    result["record"] = rec
    result["subject"] = subject(rec)
    result["fold"] = make_folds()[rec]
    result["sample"] = peaks
    result["symbol"] = np.where(ok, symbols[paired], "unmatched")
    result["ref_sample"] = np.where(ok, positions[paired], -1)
    meta = dict(record=rec, subject=subject(rec), fold=make_folds()[rec],
                reference=len(positions), pvc=int((symbols == "V").sum()),
                detected=len(peaks), matched=int(ok.sum()),
                missed_v=int((symbols[~taken] == "V").sum()))
    return result, meta
