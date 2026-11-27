
"""
EchoSense dataset loader.

Supports:
- Real WAV files in data/real/<activity>/*.wav
- Synthetic audio fallback
- ESC-50 50-class dataset
- Log-mel feature extraction
- Train / validation / test splitting
- Normal transition augmentation
- Synthetic anomaly dataset
"""

import numpy as np

from . import config as C, synth
from .features import logmel


# ============================================================
# REAL AUDIO
# ============================================================

def _real_clips(rng, per_class):
    """
    Load real WAV files from:

        data/real/<activity>/*.wav

    Audio is:
        - converted to mono
        - converted to float32
        - resampled to 16 kHz
        - padded/cropped to 2.05 seconds
    """

    from scipy.io import wavfile
    from scipy.signal import resample_poly

    out = {}

    for ai, activity in enumerate(C.ACTIVITIES):

        clips = []

        class_dir = C.DATA_DIR / "real" / activity

        if not class_dir.exists():
            out[ai] = []
            continue

        wav_files = sorted(class_dir.glob("*.wav"))

        for f in wav_files:

            try:
                sr, w = wavfile.read(f)

                # ------------------------------------------------
                # Convert to float32
                # ------------------------------------------------

                if w.dtype.kind in "iu":
                    info = np.iinfo(w.dtype)
                    scale = max(abs(info.min), info.max)

                    w = (
                        w.astype(np.float32)
                        / float(scale)
                    )
                else:
                    w = w.astype(np.float32)

                # ------------------------------------------------
                # Stereo -> mono
                # ------------------------------------------------

                if w.ndim > 1:
                    w = w.mean(axis=1)

                # ------------------------------------------------
                # Remove invalid values
                # ------------------------------------------------

                w = np.nan_to_num(
                    w,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

                # ------------------------------------------------
                # Resample to 16 kHz
                # ------------------------------------------------

                if sr != C.SR:
                    w = resample_poly(
                        w,
                        C.SR,
                        sr
                    ).astype(np.float32)

                # ------------------------------------------------
                # Keep audio within reasonable range
                # ------------------------------------------------

                peak = (
                    np.max(np.abs(w))
                    if len(w) > 0
                    else 0.0
                )

                if peak > 1.0:
                    w = w / peak

                # ------------------------------------------------
                # Audio longer than one EchoSense window
                # ------------------------------------------------

                if len(w) >= C.WIN_SAMPLES:

                    # Generate up to a small number of windows.
                    count = max(
                        1,
                        int(
                            len(w)
                            // C.WIN_SAMPLES
                            * 2
                        )
                    )

                    for _ in range(count):

                        if len(w) == C.WIN_SAMPLES:
                            start = 0
                        else:
                            start = int(
                                rng.integers(
                                    0,
                                    len(w)
                                    - C.WIN_SAMPLES
                                    + 1
                                )
                            )

                        clip = w[
                            start:
                            start + C.WIN_SAMPLES
                        ]

                        if len(clip) == C.WIN_SAMPLES:
                            clips.append(
                                clip.astype(
                                    np.float32
                                )
                            )

                # ------------------------------------------------
                # Audio shorter than 2.05 seconds
                # ------------------------------------------------

                else:

                    clip = np.pad(
                        w,
                        (
                            0,
                            max(
                                0,
                                C.WIN_SAMPLES
                                - len(w)
                            )
                        ),
                        mode="constant"
                    )

                    clips.append(
                        clip.astype(
                            np.float32
                        )
                    )

            except Exception as exc:

                print(
                    f"WARNING: Could not read {f}: {exc}"
                )

        # Maximum requested examples for this class
        out[ai] = clips[:per_class]

    return out


# ============================================================
# ACTIVITY HOURS
# ============================================================

def _hours(act_idx, rng, n):
    """
    Generate a time-of-day value for every audio example.

    The old EchoSense project used default_prior(), which was
    designed for only 7 activities.

    EchoSense now contains 50 ESC-50 classes, so the old
    7-element activity prior cannot be used.

    Therefore, all 24 hours are allowed, with slightly more
    examples during typical daytime/active hours.
    """

    if n <= 0:
        return np.empty(
            0,
            dtype=np.int64
        )

    # Start equally across all 24 hours.
    p = np.ones(
        24,
        dtype=np.float64
    )

    # Slightly favor normal active hours.
    p[7:22] *= 1.5

    # Make probabilities sum to exactly 1.
    p /= p.sum()

    return rng.choice(
        24,
        size=n,
        p=p
    )


# ============================================================
# CACHE
# ============================================================

def _cached(name, build):
    """
    Cache generated feature arrays.

    Cache location:

        data/cache/

    Only processed features/labels are cached.
    """

    f = (
        C.DATA_DIR
        / "cache"
        / f"{name}.npz"
    )

    if f.exists():

        z = np.load(f)

        return {
            k: z[k]
            for k in z.files
        }

    d = build()

    f.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        f,
        **d
    )

    return d


# ============================================================
# NORMAL TRANSITION AUGMENTATION
# ============================================================

def _splice(d, rng, frac):
    """
    Create normal transition examples.

    Example:

        footsteps -> keyboard_typing

    or:

        dog -> dog

    These are normal sound transitions and should not
    automatically be treated as anomalies.
    """

    if len(d["X"]) == 0:
        return d

    n = int(
        len(d["X"]) * frac
    )

    if n <= 0:
        return d

    i, j = rng.integers(
        0,
        len(d["X"]),
        size=(2, n)
    )

    X = []
    ya = []
    hr = []

    for a, b in zip(i, j):

        label_a = int(
            d["ya"][a]
        )

        label_b = int(
            d["ya"][b]
        )

        # --------------------------------------------------------
        # Same class
        # --------------------------------------------------------

        if label_a == label_b:

            cut = int(
                rng.integers(
                    16,
                    113
                )
            )

            label = label_a

        # --------------------------------------------------------
        # Different classes
        # --------------------------------------------------------

        else:

            cut = int(
                rng.choice(
                    [
                        rng.integers(
                            20,
                            45
                        ),
                        rng.integers(
                            84,
                            109
                        )
                    ]
                )
            )

            # The larger part determines the label.
            if cut >= 64:
                label = label_a
            else:
                label = label_b

        # --------------------------------------------------------
        # Join two spectrograms
        # --------------------------------------------------------

        x = np.concatenate(
            [
                d["X"][a][:, :cut],
                d["X"][b][:, cut:]
            ],
            axis=1
        )

        # --------------------------------------------------------
        # Sometimes add a third sound
        # --------------------------------------------------------

        if rng.random() < 0.20:

            e = int(
                rng.integers(
                    0,
                    len(d["X"])
                )
            )

            if cut < 117:

                c2 = int(
                    rng.integers(
                        cut + 8,
                        125
                    )
                )

            else:
                c2 = cut

            x = np.concatenate(
                [
                    x[:, :c2],
                    d["X"][e][:, c2:]
                ],
                axis=1
            )

        X.append(x)
        ya.append(label)
        hr.append(
            d["hr"][a]
        )

    X = np.concatenate(
        [
            d["X"],
            np.stack(X)
        ],
        axis=0
    )

    ya = np.concatenate(
        [
            d["ya"],
            np.asarray(ya)
        ]
    )

    hr = np.concatenate(
        [
            d["hr"],
            np.asarray(hr)
        ]
    )

    return {
        "X": X,
        "ya": ya,
        "yo": np.asarray(
            C.ACT_TO_OCC
        )[ya],
        "hr": hr
    }


# ============================================================
# PUBLIC DATASET LOADER
# ============================================================

def load_splits(
    per_class=300,
    seed=42,
    real=False
):
    """
    Load train, validation and test datasets.

    real=False:
        Synthetic dataset.

    real=True:
        Real WAV files are loaded from data/real/.
        Missing examples are filled with synthetic audio.
    """

    if real:

        S = _load_splits(
            per_class,
            seed,
            True
        )

    else:

        flat = _cached(
            f"splits_{per_class}_{seed}",
            lambda: {
                f"{k}_{n}": v
                for k, d in _load_splits(
                    per_class,
                    seed,
                    False
                ).items()
                for n, v in d.items()
            }
        )

        S = {
            k: {
                n: flat[
                    f"{k}_{n}"
                ]
                for n in (
                    "X",
                    "ya",
                    "yo",
                    "hr"
                )
            }
            for k in (
                "train",
                "val",
                "test"
            )
        }

    # --------------------------------------------------------
    # Add normal transition examples.
    # Test data stays clean.
    # --------------------------------------------------------

    rng = np.random.default_rng(
        seed + 1
    )

    S["train"] = _splice(
        S["train"],
        rng,
        0.60
    )

    S["val"] = _splice(
        S["val"],
        rng,
        0.40
    )

    return S


# ============================================================
# BUILD TRAIN / VALIDATION / TEST
# ============================================================

def _load_splits(
    per_class,
    seed,
    real
):
    """
    Build the dataset for all 50 EchoSense classes.
    """

    rng = np.random.default_rng(
        seed
    )

    # --------------------------------------------------------
    # Load real recordings if requested.
    # --------------------------------------------------------

    real_clips = (
        _real_clips(
            rng,
            per_class
        )
        if real
        else {}
    )

    X = []
    ya = []
    hr = []

    # ========================================================
    # Process every configured activity
    # ========================================================

    for ai, activity in enumerate(
        C.ACTIVITIES
    ):

        # ----------------------------------------------------
        # Real audio
        # ----------------------------------------------------

        audio = list(
            real_clips.get(
                ai,
                []
            )
        )

        # ----------------------------------------------------
        # Synthetic fallback
        #
        # If a class has fewer real examples than requested,
        # fill the remaining examples using synth.py.
        # ----------------------------------------------------

        missing = max(
            0,
            per_class - len(audio)
        )

        if missing > 0:

            audio.extend(
                [
                    synth.activity(
                        activity,
                        rng
                    )
                    for _ in range(missing)
                ]
            )

        # ----------------------------------------------------
        # Safety check
        # ----------------------------------------------------

        if not audio:
            continue

        # ----------------------------------------------------
        # Convert audio to log-mel spectrogram
        #
        # Expected shape:
        #
        #     (samples, 64, 128)
        # ----------------------------------------------------

        features = logmel(
            np.stack(audio)
        )

        X.append(
            features
        )

        # Activity class labels
        ya.extend(
            [ai] * len(audio)
        )

        # Time-of-day values
        hr.append(
            _hours(
                ai,
                rng,
                len(audio)
            )
        )

    # ========================================================
    # Combine all classes
    # ========================================================

    X = np.concatenate(
        X,
        axis=0
    )

    ya = np.asarray(
        ya,
        dtype=np.int64
    )

    hr = np.concatenate(
        hr,
        axis=0
    )

    # ========================================================
    # Shuffle
    # ========================================================

    idx = rng.permutation(
        len(X)
    )

    X = X[idx]
    ya = ya[idx]
    hr = hr[idx]

    # ========================================================
    # Train / Validation / Test
    #
    # 70% / 15% / 15%
    # ========================================================

    n = len(X)

    train_end = int(
        0.70 * n
    )

    val_end = int(
        0.85 * n
    )

    def make_split(s):

        labels = ya[s]

        return {
            "X": X[s],
            "ya": labels,
            "yo": np.asarray(
                C.ACT_TO_OCC
            )[labels],
            "hr": hr[s]
        }

    return {
        "train": make_split(
            slice(
                0,
                train_end
            )
        ),

        "val": make_split(
            slice(
                train_end,
                val_end
            )
        ),

        "test": make_split(
            slice(
                val_end,
                n
            )
        )
    }


# ============================================================
# ANOMALY DATASET
# ============================================================

def build_anomaly_set(
    per_type=60,
    seed=7
):
    """
    Build the unusual-event dataset.

    Anomaly sounds are generated separately from the
    50 normal ESC-50 classes.
    """

    z = _cached(
        f"anomaly_{per_type}_{seed}",
        lambda: dict(
            zip(
                (
                    "X",
                    "k",
                    "h"
                ),
                _build_anomaly_set(
                    per_type,
                    seed
                )
            )
        )
    )

    return (
        z["X"],
        z["k"],
        z["h"]
    )


# ============================================================
# BUILD ANOMALIES
# ============================================================

def _build_anomaly_set(
    per_type,
    seed
):
    """
    Create unusual sounds over synthetic room backgrounds.

    Current anomaly classes come from:

        C.ANOMALIES
    """

    rng = np.random.default_rng(
        seed
    )

    audio = []
    k = []
    hours = []

    for ki, name in enumerate(
        C.ANOMALIES
    ):

        for _ in range(
            per_type
        ):

            # ------------------------------------------------
            # Background
            # ------------------------------------------------

            background = rng.choice(
                [
                    "empty",
                    "empty",
                    "typing",
                    "speech",
                    "conversation"
                ]
            )

            bg = synth.activity(
                background,
                rng
            )

            # ------------------------------------------------
            # Unusual sound
            # ------------------------------------------------

            event = synth.event(
                name,
                rng
            )

            combined = np.clip(
                bg + event,
                -1,
                1
            )

            audio.append(
                combined
            )

            k.append(
                ki
            )

            hours.append(
                rng.integers(
                    8,
                    18
                )
            )

    # --------------------------------------------------------
    # Convert anomalies to log-mel features
    # --------------------------------------------------------

    X = logmel(
        np.stack(audio)
    )

    return (
        X,
        np.asarray(
            k,
            dtype=np.int64
        ),
        np.asarray(
            hours,
            dtype=np.int64
        )
    )

