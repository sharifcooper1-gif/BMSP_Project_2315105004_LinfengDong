# BMSP_Project_2315105004_LinfengDong
BMSP_Project_2315105004_LinfengDong
# Premature ventricular contraction detection in single-lead ECG

Does adding six RR interval features to thirty waveform features improve premature ventricular contraction (PVC) detection in unseen subjects? This experiment uses modified lead II (MLII) from the MIT-BIH Arrhythmia Database v1.0.0. It scores individual events offline. It is a coursework experiment with no clinical validation.

## Reproduce the experiment

Download this repository as a ZIP and extract it, or clone it. Open a terminal in the folder containing `run.py`. Use 64-bit CPython 3.12. The reference run used Python 3.12.16 on Windows.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe run.py --out rerun
.\.venv\Scripts\python.exe verify.py rerun
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest -v
.venv/bin/python run.py --out rerun
.venv/bin/python verify.py rerun
```

If the Windows Python launcher is unavailable, use the path to Python 3.12 in place of `py -3.12`. Python commands below assume the virtual environment is active. Use the explicit interpreter paths above if it is inactive.

- First run needs internet access for Python dependencies and about 86 MB of data from [PhysioNet](https://physionet.org/content/mitdb/1.0.0/). No account or GPU is required.
- `python download.py` prefetches the inputs. Each run checks local files against the 132 entries copied from the [official hash list](https://physionet.org/files/mitdb/1.0.0/SHA256SUMS.txt). After an interrupted transfer, repeat the same command. Valid files are reused.
- `python run.py --offline --out rerun` uses a fully populated `data/` folder. If necessary, copy the 44 sets of .hea, .dat and .atr files from a verified cache. No raw files are bundled in this repository.
- `python run.py` uses `results/` and replaces the reference tables. Use a different output folder to preserve the included results. Verification expects a fresh run because the prediction file is excluded from version control.
- If a dependency fails to install, check the interpreter version, create a clean environment, and run `python -m pip check`. Use `python -m pip` from the same interpreter that runs the code.

## Dataset and task

The 48 two-channel ambulatory recordings come from 47 people. Excluding paced recordings 102, 104, 107 and 217 leaves 44 recordings from 43 subjects. The channels are identified by name. MLII is the second channel in record 114. Sampling is 360 Hz. Only beat annotations are eligible for pairing. The positive label is exactly WFDB symbol V. The other observed beat labels N, L, R, A, a, J, S, F, e, j, E and Q count as non-targets. Non-beat events such as rhythm changes are ignored. This binary definition differs from the AAMI ventricular ectopic class.

## Processing and evaluation

1. `signals.py` reads the raw MLII waveform in mV. WFDB XQRS uses its own detector filter. A separate zero-phase Butterworth band-pass (0.5-40 Hz, design parameter N=3) produces the waveform used for morphology.
2. At each automatic detection extract 180 samples from -200 ms to just before +300 ms. Reflect at boundaries and subtract the median of the first 25 samples. The 72-sample core spans -100 to +100 ms, excluding the upper endpoint.
3. Timing features use preceding and following RR intervals, each divided by a centered 21-interval rolling median in two further features, their ratio and their sum divided by that median. At the record ends the missing interval takes the within-record median. Shape features include amplitude, slope, normalized total variation, absolute area, energy measures, correlation with the recording's median beat, relative range and width, and 18 ten-sample means normalized by core range. See `RHYTHM`, `SHAPE` and `features()` for exact column order and formulas.
4. Pair references and detections once per record within 54 samples (150 ms) inclusive, in order of increasing absolute offset. Each detection and reference can appear in at most one pair. Features are computed before matching. Training uses matched detections. Test scoring includes every detection and all missed reference PVCs.
5. `run.py` assigns record 202 to subject 201 and distributes the sorted 43 unique subject IDs round-robin across five folds. Each subject is tested once. Models share the same folds, automatic peaks, score threshold and hyperparameters. Each fold fits histogram gradient boosting with 120 iterations, at most 15 leaves, at least 30 samples per leaf, learning rate 0.08, L2 penalty 1, no early stopping and seed 2026. PVC training rows receive weight 3, other rows weight 1. A weighted score of at least 0.50 triggers a PVC call. Scores are uncalibrated.
6. True positives are calls paired to V. False positives are other calls, including unpaired calls. False negatives equal all reference V events minus true positives. Pooled event F1 is 2 TP / (2 TP + FP + FN). The bootstrap resamples 43 subjects with replacement 5,000 times, reusing each draw for both arms. The percentile interval describes variation in fixed out-of-fold predictions, without refitting.

## Reference run

| Inputs | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Timing | 4,601 | 3,367 | 2,302 | 0.5774 | 0.6665 | 0.6188 |
| Shape | 5,968 | 1,786 | 935 | 0.7697 | 0.8646 | 0.8144 |
| Combined | 6,017 | 1,042 | 886 | 0.8524 | 0.8717 | 0.8619 |

Among 100,733 reference beats, 6,903 were V. XQRS paired with 6,335 of those PVCs. The combined system missed 568 at detection and 318 at classification. Adding timing features raised pooled F1 by 0.0476, with a paired subject bootstrap interval of 0.0075 to 0.1055. The experiment uses a future beat, zero-phase filtering and an unlabeled record-wide template. It cannot operate causally as implemented.

![Event F1 for the three feature sets in each held-out fold](results/folds.png)

## Output files and checks

| File in the output folder | Contents |
| --- | --- |
| records.csv | Subject, fold and detector counts per record |
| scores.csv, folds.csv, per_record.csv | Event metrics at three aggregation levels |
| matched_matrix.csv | Combined classifier on matched detections only, reference rows |
| false_calls.csv | Combined false calls grouped by reference symbol and record |
| bootstrap.csv | Paired subject bootstrap 2.5th and 97.5th percentiles |
| predictions.csv.gz | Locally generated sample indices, reference symbols and all three out-of-fold scores |
| signal.png, folds.png, examples.png | Raw and filtered ECG, fold comparison and selected decisions |

An empty per-record ratio means the denominator is zero. An unmatched prediction has reference sample -1. The plots are created by `plots.py`. The three waveform examples use the most frequent record for each outcome and the middle ranked score within it. The false negative shown is a detected beat classified below threshold.

`test_pipeline.py` tests grouping, one-to-one matching, edge padding, RR calculations and event counting using synthetic cases. `verify.py rerun` checks pairing, subject assignment and pooled metrics using freshly generated files. A nonzero F1 difference warrants checking versions and platforms. The code uses two numerical threads for fitting. Minor floating-point differences can affect tree splits.

## Sources

- Moody G, Mark R. [MIT-BIH Arrhythmia Database, v1.0.0](https://doi.org/10.13026/C2F305). PhysioNet, 2005. [Sampling, leads, subjects and paced recordings](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm).
- Moody GB, Mark RG. [The impact of the MIT-BIH Arrhythmia Database](https://pubmed.ncbi.nlm.nih.gov/11446209/). IEEE Engineering in Medicine and Biology Magazine. 2001, 20(3), 45-50.
- Pollard T et al. [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). Nature Health, 2026.
- de Chazal P, O'Dwyer M, Reilly RB. [Automatic classification of heartbeats using ECG morphology and heartbeat interval features](https://doi.org/10.1109/TBME.2004.827359). IEEE Transactions on Biomedical Engineering. 2004, 51(7), 1196-1206.
- PhysioNet. [WFDB annotation codes](https://physionet.org/physiotools/wpg/wpg_36.htm) and [XQRS implementation, WFDB Python 4.3.0](https://github.com/MIT-LCP/wfdb-python/blob/v4.3.0/wfdb/processing/qrs.py).

This project contains information from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) by Moody and Mark, made available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The plots include brief original and filtered excerpts. The source data are available directly from PhysioNet.
