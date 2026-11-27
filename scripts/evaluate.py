
"""Evaluate a trained model and write outputs/results_<backend>.json + figures.

Usage:
    python -m scripts.evaluate
    python -m scripts.evaluate --backend auto
    python -m scripts.evaluate --backend torch
    python -m scripts.evaluate --backend lite
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from echosense import config as C
from echosense.backends import load_backend, occ_from_act
from echosense.context import ContextProfile
from echosense.dataset import load_splits, build_anomaly_set
from echosense.engine import fuse


# ============================================================
# Expected Calibration Error
# ============================================================

def ece(probs, y, bins=10):
    """Calculate Expected Calibration Error."""

    conf = probs.max(1)
    pred = probs.argmax(1)

    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)

        if m.any():
            accuracy = (pred[m] == y[m]).mean()
            confidence = conf[m].mean()

            tot += m.mean() * abs(accuracy - confidence)

    return float(tot)


# ============================================================
# Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Arguments
    # --------------------------------------------------------

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "torch", "lite"]
    )

    ap.add_argument(
        "--per-class",
        type=int,
        default=40
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42
    )

    ap.add_argument(
        "--real",
        action="store_true"
    )

    a = ap.parse_args()

    # --------------------------------------------------------
    # Load trained model
    # --------------------------------------------------------

    be = load_backend(a.backend)

    if be is None:
        sys.exit(
            "No trained model found.\n"
            "Run:\n"
            "  python -m scripts.train --epochs 30 --batch 32 --per-class 40 --real"
        )

    tag = "torch" if "PyTorch" in be.name else "lite"

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")

    S = load_splits(
        per_class=a.per_class,
        seed=a.seed,
        real=a.real
    )

    te = S["test"]

    print(f"Model: {be.name}")
    print(f"Test samples: {len(te['X'])}")
    print(f"Activities: {len(C.ACTIVITIES)}")

    prof = ContextProfile()

    R = dict(
        model=be.name,
        n_test=int(len(te["X"])),
        n_classes=len(C.ACTIVITIES),
        activities=C.ACTIVITIES,
    )

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    print()
    print("Running classification...")

    t0 = time.perf_counter()

    pa, po, emb = be.predict(te["X"])

    elapsed = time.perf_counter() - t0

    R["ms_per_window"] = round(
        elapsed / len(te["X"]) * 1000,
        2
    )

    pred = pa.argmax(1)

    # --------------------------------------------------------
    # Activity accuracy
    # --------------------------------------------------------

    R["activity_accuracy"] = round(
        float(accuracy_score(te["ya"], pred)),
        4
    )

    # --------------------------------------------------------
    # Occupancy accuracy
    # --------------------------------------------------------

    occupancy_pred = occ_from_act(pa).argmax(1)

    R["occupancy_accuracy"] = round(
        float(accuracy_score(te["yo"], occupancy_pred)),
        4
    )

    # --------------------------------------------------------
    # Precision / Recall / F1
    # --------------------------------------------------------

    labels = range(len(C.ACTIVITIES))

    p, r, f, support = precision_recall_fscore_support(
        te["ya"],
        pred,
        labels=labels,
        zero_division=0
    )

    R["per_class"] = {}

    for i, activity in enumerate(C.ACTIVITIES):

        R["per_class"][activity] = {
            "precision": round(float(p[i]), 3),
            "recall": round(float(r[i]), 3),
            "f1": round(float(f[i]), 3),
            "support": int(support[i]),
        }

    R["macro_precision"] = round(
        float(p.mean()),
        4
    )

    R["macro_recall"] = round(
        float(r.mean()),
        4
    )

    R["macro_f1"] = round(
        float(f.mean()),
        4
    )

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    R["ece"] = round(
        ece(pa, te["ya"]),
        4
    )

    # ========================================================
    # PRINT CLASSIFICATION SUMMARY
    # ========================================================

    print()
    print("=" * 65)
    print("CLASSIFICATION RESULTS")
    print("=" * 65)

    print(
        f"Activity accuracy : "
        f"{R['activity_accuracy'] * 100:.2f}%"
    )

    print(
        f"Occupancy accuracy: "
        f"{R['occupancy_accuracy'] * 100:.2f}%"
    )

    print(
        f"Macro precision   : "
        f"{R['macro_precision']:.4f}"
    )

    print(
        f"Macro recall      : "
        f"{R['macro_recall']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{R['macro_f1']:.4f}"
    )

    print(
        f"ECE               : "
        f"{R['ece']:.4f}"
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    print()
    print("Creating confusion matrix...")

    n_classes = len(C.ACTIVITIES)

    cm = confusion_matrix(
        te["ya"],
        pred,
        labels=np.arange(n_classes)
    )

    # Safe row normalization.
    # Prevents:
    # RuntimeWarning: invalid value encountered in divide
    row_sum = cm.sum(axis=1, keepdims=True)

    cmn = np.divide(
        cm,
        row_sum,
        out=np.zeros_like(cm, dtype=float),
        where=row_sum != 0
    )

    # --------------------------------------------------------
    # 50-class confusion matrix
    # --------------------------------------------------------

    fig_size = max(12, n_classes * 0.32)

    fig, ax = plt.subplots(
        figsize=(fig_size, fig_size)
    )

    im = ax.imshow(
        cmn,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        np.arange(n_classes)
    )

    ax.set_yticks(
        np.arange(n_classes)
    )

    ax.set_xticklabels(
        C.ACTIVITIES,
        rotation=90,
        ha="center",
        fontsize=7
    )

    ax.set_yticklabels(
        C.ACTIVITIES,
        fontsize=7
    )

    # --------------------------------------------------------
    # Write values inside cells
    # --------------------------------------------------------

    for i in range(n_classes):
        for j in range(n_classes):

            value = cmn[i, j]

            # Only write non-zero cells.
            # This keeps the 50x50 graph readable.
            if value > 0.005:
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if value > 0.5 else "black"
                )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title(
        f"Confusion Matrix - {be.name}\n"
        f"{n_classes} Classes"
    )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    fig.tight_layout()

    confusion_path = (
        C.OUT_DIR /
        f"confusion_{tag}.png"
    )

    fig.savefig(
        confusion_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # ANOMALY DETECTION
    # ========================================================

    print()
    print("Running anomaly detection...")

    # --------------------------------------------------------
    # Normal test samples
    # --------------------------------------------------------

    nov_n = be.novelty(emb)

    sur_n = np.array([
        prof.surprise(h, p_)
        for h, p_ in zip(
            te["hr"],
            pa
        )
    ])

    # --------------------------------------------------------
    # Acoustic anomaly samples
    # --------------------------------------------------------

    Xa, ka, ha = build_anomaly_set(
        60,
        len(C.ANOMALIES)
    )

    pa_a, _, emb_a = be.predict(Xa)

    nov_a = be.novelty(emb_a)

    sur_a = np.array([
        prof.surprise(h, p_)
        for h, p_ in zip(
            ha,
            pa_a
        )
    ])

    # --------------------------------------------------------
    # Contextual anomalies
    #
    # Normal sounds occurring between 00:00 and 04:59
    # while people are present.
    # --------------------------------------------------------

    rng = np.random.default_rng(3)

    occupied = te["ya"] != 0

    hrs_c = rng.integers(
        0,
        5,
        occupied.sum()
    )

    nov_c = nov_n[occupied]

    sur_c = np.array([
        prof.surprise(h, p_)
        for h, p_ in zip(
            hrs_c,
            pa[occupied]
        )
    ])

    # --------------------------------------------------------
    # Fuse novelty + contextual surprise
    # --------------------------------------------------------

    fused = lambda n, s: np.array([
        fuse(x, y)
        for x, y in zip(n, s)
    ])

    modes = {
        "acoustic only": (
            nov_n,
            nov_a,
            nov_c
        ),

        "context only": (
            sur_n,
            sur_a,
            sur_c
        ),

        "fused (EchoSense)": (
            fused(nov_n, sur_n),
            fused(nov_a, sur_a),
            fused(nov_c, sur_c)
        ),
    }

    R["anomaly"] = {}

    # ========================================================
    # ROC CURVE
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(7, 5.5)
    )

    for name, (sn, sa, sc) in modes.items():

        thr = C.ALERT_THRESHOLD

        # Acoustic anomaly ROC
        y_acoustic = np.r_[
            np.zeros(len(sn)),
            np.ones(len(sa))
        ]

        score_acoustic = np.r_[
            sn,
            sa
        ]

        auc_a = roc_auc_score(
            y_acoustic,
            score_acoustic
        )

        # Contextual anomaly ROC
        y_context = np.r_[
            np.zeros(len(sn)),
            np.ones(len(sc))
        ]

        score_context = np.r_[
            sn,
            sc
        ]

        auc_c = roc_auc_score(
            y_context,
            score_context
        )

        # ----------------------------------------------------
        # Detection rates
        # ----------------------------------------------------

        false_alarm_rate = float(
            (sn >= thr).mean()
        )

        acoustic_detection = float(
            (sa >= thr).mean()
        )

        contextual_detection = float(
            (sc >= thr).mean()
        )

        both = np.r_[
            sa,
            sc
        ]

        overall_recall = float(
            (both >= thr).mean()
        )

        R["anomaly"][name] = {
            "false_alarm_rate": round(
                false_alarm_rate,
                4
            ),

            "acoustic_event_detection": round(
                acoustic_detection,
                4
            ),

            "contextual_event_detection": round(
                contextual_detection,
                4
            ),

            "overall_recall": round(
                overall_recall,
                4
            ),

            "auc_acoustic": round(
                float(auc_a),
                4
            ),

            "auc_contextual": round(
                float(auc_c),
                4
            ),
        }

        # ----------------------------------------------------
        # Combined ROC
        # ----------------------------------------------------

        y_both = np.r_[
            np.zeros(len(sn)),
            np.ones(len(both))
        ]

        score_both = np.r_[
            sn,
            both
        ]

        fpr, tpr, _ = roc_curve(
            y_both,
            score_both
        )

        ax.plot(
            fpr,
            tpr,
            lw=2.4 if "fused" in name else 1.4,
            label=name
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "k:",
        lw=1
    )

    ax.set_xlabel(
        "False-alarm rate"
    )

    ax.set_ylabel(
        "Detection rate"
    )

    ax.set_title(
        "Unusual-event detection (ROC)"
    )

    ax.legend(
        loc="lower right"
    )

    ax.grid(
        alpha=0.3
    )

    fig.tight_layout()

    roc_path = (
        C.OUT_DIR /
        f"roc_{tag}.png"
    )

    fig.savefig(
        roc_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ========================================================
    # PER-ANOMALY-TYPE DETECTION
    # ========================================================

    fused_anomaly_scores = modes[
        "fused (EchoSense)"
    ][1]

    R["per_anomaly_type_detection"] = {}

    for k, anomaly_name in enumerate(C.ANOMALIES):

        mask = ka == k

        if mask.any():

            detection = float(
                (
                    fused_anomaly_scores[mask]
                    >= C.ALERT_THRESHOLD
                ).mean()
            )

        else:
            detection = 0.0

        R["per_anomaly_type_detection"][
            anomaly_name
        ] = round(
            detection,
            3
        )

    # ========================================================
    # PER-CLASS ACCURACY SUMMARY
    # ========================================================

    R["class_accuracy"] = {}

    for i, activity in enumerate(C.ACTIVITIES):

        total = cm[i].sum()

        if total > 0:
            class_accuracy = (
                cm[i, i] / total
            )
        else:
            class_accuracy = 0.0

        R["class_accuracy"][activity] = round(
            float(class_accuracy),
            4
        )

    # ========================================================
    # SAVE JSON
    # ========================================================

    results_path = (
        C.OUT_DIR /
        f"results_{tag}.json"
    )

    results_path.write_text(
        json.dumps(
            R,
            indent=2
        ),
        encoding="utf-8"
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(
        f"Test accuracy: "
        f"{R['activity_accuracy'] * 100:.2f}%"
    )

    print()
    print("Saved files:")

    print(
        f"  {results_path}"
    )

    print(
        f"  {confusion_path}"
    )

    print(
        f"  {roc_path}"
    )


if __name__ == "__main__":
    main()

