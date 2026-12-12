# ECG Arrhythmia Wavelet Classifier

A from-scratch biosignal-processing pipeline that classifies synthetic ECG
beats into five classes — **Normal, PVC, PAC, LBBB, RBBB** — using
multi-resolution wavelet features and a multilayer perceptron (MLP)
implemented entirely in NumPy. No scikit-learn, no SciPy, no PyTorch, no
PyWavelets: the discrete wavelet transform, feature extraction, Adam
optimiser, backpropagation and every metric are written by hand.

> **⚠️ Synthetic-data disclaimer — read this first.**
> **All data in this project is synthetic.** Every beat is simulated from
> Gaussian wave-component templates with jitter and noise; no real patient
> data is used anywhere. This is a **research / education simulation only**
> and is **not a diagnostic device**. The metrics below measure how well the
> classifier separates *simulated* templates, not clinical performance, and
> must not be cited as medical accuracy.

## Results

Held-out test set: **1,200 synthetic beats** (Normal 480, PVC 180, PAC 180,
LBBB 180, RBBB 180), never used for training, early stopping or feature
standardisation. Full machine-readable output: [`docs/results.json`](docs/results.json).

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro AUC (one-vs-rest) |
|---|---|---|---|---|
| **MLP (79→128→64→5)** | **0.9283** | **0.9315** | **0.9286** | **0.9911** |
| Nearest-centroid baseline (same features) | 0.7800 | 0.8043 | 0.7867 | 0.9374 |
| Template-correlation reference (raw beats) | 0.8458 | 0.8469 | 0.8500 | 0.9699 |

Per-class test performance of the MLP (support = test beats in class):

| Class | Precision | Recall | F1 | AUC (one-vs-rest) | Support |
|---|---|---|---|---|---|
| Normal | 0.9207 | 0.9187 | 0.9197 | 0.9851 | 480 |
| PVC | 0.9943 | 0.9667 | 0.9803 | 0.9990 | 180 |
| PAC | 0.7869 | 0.8000 | 0.7934 | 0.9719 | 180 |
| LBBB | 0.9624 | 0.9944 | 0.9781 | 0.9995 | 180 |
| RBBB | 0.9944 | 0.9778 | 0.9860 | 0.9999 | 180 |

The hardest distinction is exactly the clinically intuitive one: **PAC vs
Normal**. A premature atrial contraction has a near-normal narrow QRS, so it
is separated mainly by its early abnormal P wave and short preceding RR
interval; 36 of 180 PAC beats were called Normal and 38 of 480 Normal beats
were called PAC. Wide-QRS classes (PVC, LBBB, RBBB) are much easier for
wavelet features and reach F1 0.978–0.986. Validation performance was
consistent with test (accuracy 0.9292, macro-F1 0.9323; best epoch 23 of 41
epochs run, early stopping on validation macro-F1).

### Figures (generated from the actual run)

![Synthetic example beats per class](docs/images/example_beats.png)

*Figure 1 — Simulated beat classes: individual example beats (grey), class
mean (blue) and ±1 SD band. Note the wide bizarre QRS and inverted T of PVC,
the broad monophasic R of LBBB, the rsR′ "rabbit ear" of RBBB, and how
similar PAC looks to Normal apart from its early P wave.*

![Test confusion matrix](docs/images/confusion_matrix.png)

*Figure 2 — MLP confusion matrix on the 1,200-beat synthetic test set
(counts and row percentages). Errors concentrate in the Normal ↔ PAC pair.*

![Training curves and per-class F1](docs/images/training_and_f1.png)

*Figure 3 — Left: training/validation loss and validation macro-F1, with the
early-stopping best epoch (23) marked. Right: per-class test F1 for the MLP
versus the nearest-centroid baseline in the same feature space.*

## How it works

### 1. Synthetic beat generation (`ecg_wavelet/data.py`)

Each class is a morphology template built from Gaussian P/Q/R/S/T wave
components at 250 Hz, in a 256-sample (~1.024 s) window centred on the R
peak:

- **Normal** — narrow QRS, upright P and T, regular RR intervals (~0.86 s).
- **PVC** — no P wave, wide QRS, discordant inverted T, premature
  (RR-pre ~0.58 s) with a compensatory pause (RR-post ~1.16 s).
- **PAC** — early abnormal P′, narrow QRS, premature (RR-pre ~0.64 s).
- **LBBB** — broad monophasic R, no septal Q, discordant T, regular RR.
- **RBBB** — rsR′ QRS with a wide terminal R′, regular RR.

Per beat, component amplitudes, widths and timings are jittered
(log-normal / Gaussian), P and T waves occasionally shrink or flip, and
baseline wander, coloured muscle noise and white sensor noise
(σ = 0.045) are added. 6,000 beats are generated with mild class imbalance
(Normal 2,400; each abnormal class 900) and split stratified 60/20/20 into
train (3,600) / validation (1,200) / test (1,200) with fixed seeds.

### 2. Wavelet + morphology + rhythm features (`ecg_wavelet/features.py`)

79 features per beat:

- **Haar DWT (5 levels)** and **Daubechies db2 DWT (4 levels)**, both
  implemented from scratch with periodised convolution
  (`ecg_wavelet/wavelet.py`, exact reconstruction and Parseval energy
  preservation are unit-tested). For each subband: relative energy, log
  energy, mean |coefficient|, coefficient SD and max |coefficient|. A
  narrow QRS concentrates energy in fine detail bands; a wide QRS shifts it
  to coarser bands — this scale signature is what separates bundle branch
  blocks and PVCs.
- **Morphology**: R amplitude, S depth, QRS width estimate, P/T window
  extrema and means, QRS/T areas, max slopes, zero crossings, peak offsets.
- **Rhythm**: preceding/following RR intervals, their ratio and difference —
  the key cue for premature beats.

Features are standardised using **training-set statistics only**.

### 3. Classifier (`ecg_wavelet/model.py`)

An MLP (79→128→64→5, 18,821 parameters) with He initialisation, ReLU
hidden layers, softmax output, cross-entropy loss with L2 weight decay,
mini-batch Adam (learning rate 5e-4, batch size 64) and early stopping on
validation macro-F1 with best-weight restoration. Forward and backward
passes are hand-written; gradients are verified against numerical finite
differences in the test suite.

Baselines (`ecg_wavelet/baseline.py`): nearest class centroid in the same
standardised feature space, and Pearson template correlation on raw beats.
Metrics (`ecg_wavelet/metrics.py`): accuracy, per-class
precision/recall/F1, macro/weighted F1, confusion matrix and one-vs-rest
ROC AUC (Mann–Whitney formulation with tie handling) — all from scratch.

## Project structure

```
ecg-arrhythmia-wavelet-classifier/
├── ecg_wavelet/
│   ├── __init__.py      # public API
│   ├── data.py          # synthetic beat generation + stratified split
│   ├── wavelet.py       # Haar / db2 DWT + inverse, from scratch
│   ├── features.py      # wavelet, morphology and RR features; scaler
│   ├── model.py         # MLP classifier (Adam, early stopping)
│   ├── baseline.py      # nearest-centroid + template-correlation
│   ├── metrics.py       # accuracy, F1, confusion matrix, AUC
│   └── plotting.py      # the three figures
├── scripts/
│   └── demo.py          # full end-to-end pipeline
├── tests/
│   ├── conftest.py
│   ├── test_wavelet_data.py
│   └── test_model_metrics.py
├── docs/
│   ├── results.json     # real metrics from the demo run
│   └── images/          # example_beats, confusion_matrix, training_and_f1
├── requirements.txt     # numpy, matplotlib only
├── LICENSE              # MIT
└── README.md
```

## How to run

Requires Python 3.10+ with NumPy and Matplotlib only.

```bash
pip install -r requirements.txt

# Full pipeline: generate data, train, evaluate, write docs/results.json
# and regenerate the three figures (fixed seeds, deterministic).
python3 scripts/demo.py

# Tests (30 tests). Written with unittest.TestCase, so they run under
# either runner:
python3 -m pytest tests -q
python3 -m unittest discover -s tests
```

The demo takes under a minute on a laptop CPU and prints the same metrics
that are written to `docs/results.json`.

## Limitations

- **Synthetic templates are well separated compared with real ECG**, so the
  scores above are optimistic. Real recordings add electrode artefacts,
  multi-lead variation, comorbid morphologies, fusion beats, paced rhythms
  and label noise, none of which are modelled here.
- Single-lead, R-peak-centred windows are assumed; there is no QRS
  detection, beat segmentation or record-level aggregation.
- The generative model is a hand-designed Gaussian template family, not a
  physiological simulator (no action-potential or torso modelling), and RR
  intervals are drawn per class rather than from a rhythm process.
- Class proportions are invented for the simulation and do not reflect any
  clinical prevalence.
- **Not a diagnostic device.** Nothing here should be used for patient care.

## Future work

- Evaluate the same feature pipeline on a public labelled dataset (e.g.
  MIT-BIH Arrhythmia Database) with patient-wise (inter-patient) splits.
- Add a 1-D CNN / ResNet baseline on raw beats and compare against wavelet
  features under identical splits.
- Wavelet scattering or continuous-wavelet scalograms as richer inputs.
- Calibration analysis and per-class threshold tuning for imbalanced
  deployment-like prevalence.
- Multi-beat context (previous/next beat morphology) for PAC/PVC rhythm
  patterns.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Abhinav Gupta.
