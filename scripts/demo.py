#!/usr/bin/env python3
"""Run the full synthetic ECG wavelet-classification pipeline.

Pipeline
--------
1. Generate 6,000 synthetic beats (5 classes, fixed seed).  All data
   is simulated -- no real patient data, no medical claims.
2. Stratified 60/20/20 train / validation / test split.
3. Extract Haar + db2 wavelet features, morphology and RR features.
4. Standardise with training statistics only.
5. Train an MLP (from scratch, Adam, early stopping on validation
   macro-F1) and a nearest-centroid baseline in the same feature
   space, plus a template-correlation reference on raw beats.
6. Evaluate on the held-out test set, write ``docs/results.json``
   with the real measured metrics, and draw exactly three figures
   into ``docs/images/`` from the actual run data.

Usage:
    python3 scripts/demo.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ecg_wavelet.baseline import (  # noqa: E402
    NearestCentroidClassifier,
    TemplateCorrelationClassifier,
)
from ecg_wavelet.data import (  # noqa: E402
    BEAT_LENGTH,
    CLASS_NAMES,
    SAMPLE_RATE_HZ,
    generate_dataset,
    stratified_split,
)
from ecg_wavelet.features import (  # noqa: E402
    StandardScaler,
    extract_features,
    feature_names,
)
from ecg_wavelet.metrics import classification_report_dict  # noqa: E402
from ecg_wavelet.model import MLPClassifier  # noqa: E402
from ecg_wavelet.plotting import (  # noqa: E402
    plot_confusion_matrix,
    plot_example_beats,
    plot_training_and_f1,
)

DATA_SEED = 42
SPLIT_SEED = 123
MODEL_SEED = 7
N_BEATS = 6000
NOISE_STD = 0.045


def _print_report(title: str, report: dict) -> None:
    print(f"\n{title}")
    print(f"  accuracy   : {report['accuracy']:.4f}")
    print(f"  macro-F1   : {report['macro_f1']:.4f}")
    print(f"  weighted-F1: {report['weighted_f1']:.4f}")
    if "macro_auc_ovr" in report:
        print(f"  macro AUC (one-vs-rest): {report['macro_auc_ovr']:.4f}")
    for name in CLASS_NAMES:
        row = report["per_class"][name]
        print(
            f"  {name:7s} P={row['precision']:.4f} R={row['recall']:.4f} "
            f"F1={row['f1']:.4f} support={row['support']}"
        )


def main() -> int:
    started = time.time()
    print("=" * 72)
    print("ECG arrhythmia wavelet classifier -- SYNTHETIC DATA SIMULATION")
    print("Research/education only. Not a diagnostic device.")
    print("=" * 72)

    # 1-2. Data ----------------------------------------------------------------
    dataset = generate_dataset(n_beats=N_BEATS, seed=DATA_SEED, noise_std=NOISE_STD)
    train, val, test = stratified_split(dataset, (0.60, 0.20, 0.20), seed=SPLIT_SEED)
    print(f"\nGenerated {len(dataset)} synthetic beats "
          f"({BEAT_LENGTH} samples @ {SAMPLE_RATE_HZ} Hz)")
    print(f"  class counts : {dataset.class_counts()}")
    print(f"  train/val/test: {len(train)} / {len(val)} / {len(test)}")

    # 3-4. Features -------------------------------------------------------------
    x_train_raw = extract_features(train.beats, train.rr_pre_s, train.rr_post_s)
    x_val_raw = extract_features(val.beats, val.rr_pre_s, val.rr_post_s)
    x_test_raw = extract_features(test.beats, test.rr_pre_s, test.rr_post_s)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train_raw)   # train statistics only
    x_val = scaler.transform(x_val_raw)
    x_test = scaler.transform(x_test_raw)
    names = feature_names()
    print(f"  features     : {x_train.shape[1]} per beat "
          f"(Haar + db2 wavelet, morphology, RR)")

    # 5. Models ------------------------------------------------------------------
    model = MLPClassifier(
        input_dim=x_train.shape[1],
        hidden_dims=(128, 64),
        n_classes=len(CLASS_NAMES),
        learning_rate=5e-4,
        weight_decay=1e-4,
        seed=MODEL_SEED,
    )
    print(f"\nTraining MLP {x_train.shape[1]}->128->64->{len(CLASS_NAMES)} "
          f"({model.n_parameters()} parameters, Adam, early stopping)...")
    history = model.fit(
        x_train, train.labels, x_val, val.labels,
        epochs=120, batch_size=64, patience=18,
    )
    print(f"  epochs run: {len(history.train_loss)}, "
          f"best epoch: {history.best_epoch + 1}, "
          f"best val macro-F1: {max(history.val_macro_f1):.4f}")

    baseline = NearestCentroidClassifier(n_classes=len(CLASS_NAMES))
    baseline.fit(x_train, train.labels)

    template_baseline = TemplateCorrelationClassifier(n_classes=len(CLASS_NAMES))
    template_baseline.fit(train.beats, train.labels)

    # 6. Evaluation ----------------------------------------------------------------
    mlp_probs = model.predict_proba(x_test)
    mlp_pred = np.argmax(mlp_probs, axis=1)
    mlp_report = classification_report_dict(test.labels, mlp_pred, CLASS_NAMES,
                                            probs=mlp_probs)

    base_probs = baseline.predict_proba(x_test)
    base_pred = baseline.predict(x_test)
    base_report = classification_report_dict(test.labels, base_pred, CLASS_NAMES,
                                             probs=base_probs)

    tmpl_probs = template_baseline.predict_proba(test.beats)
    tmpl_pred = template_baseline.predict(test.beats)
    tmpl_report = classification_report_dict(test.labels, tmpl_pred, CLASS_NAMES,
                                             probs=tmpl_probs)

    val_report = classification_report_dict(
        val.labels, model.predict(x_val), CLASS_NAMES,
        probs=model.predict_proba(x_val),
    )

    _print_report("MLP -- held-out TEST set (synthetic)", mlp_report)
    _print_report("Nearest-centroid baseline -- held-out TEST set (synthetic)",
                  base_report)
    _print_report("Template-correlation reference -- held-out TEST set (synthetic)",
                  tmpl_report)

    # Figures ----------------------------------------------------------------------
    images_dir = PROJECT_ROOT / "docs" / "images"
    fig1 = plot_example_beats(dataset.beats, dataset.labels,
                              images_dir / "example_beats.png", seed=DATA_SEED)
    fig2 = plot_confusion_matrix(np.array(mlp_report["confusion_matrix"]),
                                 images_dir / "confusion_matrix.png")
    fig3 = plot_training_and_f1(
        {
            "train_loss": history.train_loss,
            "val_loss": history.val_loss,
            "val_macro_f1": history.val_macro_f1,
            "best_epoch": history.best_epoch,
        },
        {n: mlp_report["per_class"][n]["f1"] for n in CLASS_NAMES},
        {n: base_report["per_class"][n]["f1"] for n in CLASS_NAMES},
        images_dir / "training_and_f1.png",
    )
    print(f"\nFigures written: {fig1.name}, {fig2.name}, {fig3.name}")

    # Results file -------------------------------------------------------------------
    results = {
        "synthetic_data": True,
        "disclaimer": (
            "All data is synthetic (simulated Gaussian-template beats). "
            "Research/education simulation only; not a diagnostic device "
            "and not clinical performance."
        ),
        "seeds": {"data": DATA_SEED, "split": SPLIT_SEED, "model": MODEL_SEED},
        "dataset": {
            "n_beats": int(len(dataset)),
            "beat_length_samples": BEAT_LENGTH,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "noise_std": NOISE_STD,
            "class_counts": dataset.class_counts(),
            "split_sizes": {
                "train": int(len(train)),
                "validation": int(len(val)),
                "test": int(len(test)),
            },
            "test_class_counts": test.class_counts(),
        },
        "features": {
            "n_features": int(x_train.shape[1]),
            "names": names,
        },
        "model": {
            "architecture": f"{x_train.shape[1]}->128->64->{len(CLASS_NAMES)} MLP",
            "n_parameters": model.n_parameters(),
            "epochs_run": len(history.train_loss),
            "best_epoch": int(history.best_epoch + 1),
            "best_val_macro_f1": float(max(history.val_macro_f1)),
            "history": {
                "train_loss": history.train_loss,
                "val_loss": history.val_loss,
                "val_accuracy": history.val_accuracy,
                "val_macro_f1": history.val_macro_f1,
            },
        },
        "mlp_validation": val_report,
        "mlp_test": mlp_report,
        "nearest_centroid_test": base_report,
        "template_correlation_test": tmpl_report,
        "runtime_seconds": round(time.time() - started, 2),
    }
    results_path = PROJECT_ROOT / "docs" / "results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Results written: {results_path.relative_to(PROJECT_ROOT)}")
    print(f"Total runtime: {results['runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
