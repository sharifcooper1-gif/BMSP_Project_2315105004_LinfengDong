"""Create report figures using the same out-of-fold predictions used in scoring."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from signals import read_ecg, FS

INK = "#142E45"
TEAL = "#00776F"
RED = "#BC4B29"
SOFT = "#547187"
GRID = "#DDE6E9"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlecolor": INK, "legend.frameon": False})


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def draw(folder, pred, pooled, folds):
    fig, ax = plt.subplots(figsize=(7.15, 2.65), layout="constrained")
    x = np.arange(5)
    for i, (method, color, marker) in enumerate(zip(
            ["Timing", "Shape", "Combined"], [SOFT, RED, TEAL], ["s", "D", "o"])):
        y = folds.loc[folds.model == method, "f1"].to_numpy()
        ax.scatter(x+(i-1)*.14, y, color=color, marker=marker, s=46,
                   label=method, zorder=3)
    ax.set_xticks(x, [f"Fold {i}" for i in range(1, 6)])
    ax.set(xlim=(-.5, 4.5), ylim=(0, 1.02), ylabel="PVC event F1")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    save(fig, folder, "folds")
    strip(folder, pred)
    examples(folder, pred)


def strip(folder, pred):
    rec = "119"
    block = pred[pred.record.astype(str) == rec]
    center = block.loc[(block.symbol == "V") & (block["sample"] > 3*FS), "sample"].iloc[0]
    raw, filtered = read_ecg(rec)
    lo, hi = int(center-2*FS), int(center+3*FS)
    ix = np.arange(lo, hi)
    fig, axes = plt.subplots(2, 1, figsize=(7.15, 3.3), sharex=True, layout="constrained")
    for ax, signal, title in zip(axes, [raw, filtered], ["Acquired MLII", "Filtered MLII and automatic detections"]):
        ax.plot(ix/FS, signal[ix], color=INK if ax == axes[0] else TEAL, lw=1)
        ax.set_ylabel("mV")
        ax.set_title(title, fontsize=10)
        ax.grid(color=GRID, linewidth=.55)
        ax.margins(x=0, y=.18)
    for _, row in block[block["sample"].between(lo, hi-1)].iterrows():
        p = row["sample"]
        color = RED if row.symbol == "V" else INK
        axes[1].axvline(p/FS, ymax=.86, color=color, ls=":", lw=1)
        axes[1].text(p/FS, .98, row.symbol, color=color, va="top", ha="center",
                     fontweight="bold", transform=axes[1].get_xaxis_transform())
    axes[1].set_xlabel("Time from start of record 119 (s)")
    save(fig, folder, "signal")


def examples(folder, pred):
    called = pred.Combined >= .5
    v = pred.symbol == "V"
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.35), layout="constrained", sharey=True)
    for ax, mask, name in zip(axes, [called & v, called & ~v, ~called & v],
                             ["True positive", "False positive", "False negative"]):
        # Use the most frequent source record per error type and the median score in it.
        subset = pred.loc[mask]
        rec = subset.record.value_counts().index[0]
        band = subset[subset.record == rec].sort_values("Combined")
        row = band.iloc[len(band)//2]
        filtered = read_ecg(rec)[1]
        p = int(row["sample"])
        ix = np.arange(max(p-144, 0), min(p+217, len(filtered)))
        ax.plot((ix-p)/FS, filtered[ix], color=TEAL if name.startswith("True") else RED, lw=1.2)
        ax.axvline(0, color=SOFT, ls=":", lw=.8)
        ax.set_title(f"{name}\n{rec}  /  {row.symbol}  /  {row.Combined:.3f}", fontsize=9)
        ax.set_xlabel("Time from QRS (s)")
        ax.grid(color=GRID, linewidth=.5)
    axes[0].set_ylabel("MLII (mV)")
    save(fig, folder, "examples")
