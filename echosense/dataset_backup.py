"""Synthetic dataset (+ optional real .wav files in data/real/<activity>/*.wav)."""
import numpy as np
from . import config as C, synth
from .context import default_prior
from .features import logmel


def _real_clips(rng, per_class):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    out = {}
    for ai, a in enumerate(C.ACTIVITIES):
        clips = []
        for f in sorted((C.DATA_DIR / "real" / a).glob("*.wav")):
            sr, w = wavfile.read(f)
            w = w.astype(np.float32) / (np.iinfo(w.dtype).max if w.dtype.kind == "i" else 1)
            w = w.mean(1) if w.ndim > 1 else w
            if sr != C.SR: w = resample_poly(w, C.SR, sr).astype(np.float32)
            for _ in range(max(1, len(w) // C.WIN_SAMPLES * 2)):
                if len(w) > C.WIN_SAMPLES:
                    s = rng.integers(0, len(w) - C.WIN_SAMPLES); clips.append(w[s:s + C.WIN_SAMPLES])
        out[ai] = clips[:per_class]
    return out


def _hours(act_idx, rng, n):
    """Sample hours at which this activity is a normal part of the routine (prior >= 5%), weighted by how likely it is."""
    p = np.array([default_prior(h)[act_idx] for h in range(24)]); p[p < 0.05] = 0; p /= p.sum()
    return rng.choice(24, n, p=p)


def _cached(name, build):
    """Generating synthetic audio takes ~1 min, so the log-mels are cached in data/cache (no audio is stored)."""
    f = C.DATA_DIR / "cache" / f"{name}.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    d = build(); f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, **d); return d


def _splice(d, rng, frac):
    """Transition windows: one activity fading into another (or a new speaker/beat) mid-window. These are NORMAL
    - people walk in, stop talking, start typing - so the model must not call them unusual."""
    n = int(len(d["X"]) * frac); i, j = rng.integers(0, len(d["X"]), (2, n))
    X, ya, hr = [], [], []
    for a, b in zip(i, j):
        if d["ya"][a] == d["ya"][b]: c, lab = int(rng.integers(16, 113)), d["ya"][a]
        else:
            c = int(rng.choice([rng.integers(20, 45), rng.integers(84, 109)])); lab = d["ya"][a] if c >= 64 else d["ya"][b]
        x = np.concatenate([d["X"][a][:, :c], d["X"][b][:, c:]], 1)
        if rng.random() < .2:                                    # occasionally a third segment
            e = int(rng.integers(0, len(d["X"]))); c2 = int(rng.integers(c + 8, 125)) if c < 117 else c
            x = np.concatenate([x[:, :c2], d["X"][e][:, c2:]], 1)
        X.append(x); ya.append(lab); hr.append(d["hr"][a])
    X, ya = np.concatenate([d["X"], np.stack(X)]), np.concatenate([d["ya"], ya])
    return dict(X=X, ya=ya, yo=np.array(C.ACT_TO_OCC)[ya], hr=np.concatenate([d["hr"], hr]))


def load_splits(per_class=300, seed=42, real=False):
    if real:
        S = _load_splits(per_class, seed, True)
    else:
        flat = _cached(f"splits_{per_class}_{seed}", lambda: {f"{k}_{n}": v for k, d in _load_splits(per_class, seed, False).items() for n, v in d.items()})
        S = {k: {n: flat[f"{k}_{n}"] for n in ("X", "ya", "yo", "hr")} for k in ("train", "val", "test")}
    rng = np.random.default_rng(seed + 1)
    S["train"], S["val"] = _splice(S["train"], rng, 0.6), _splice(S["val"], rng, 0.4)   # test stays clean
    return S


def _load_splits(per_class, seed, real):
    rng = np.random.default_rng(seed)
    real_clips = _real_clips(rng, per_class) if real else {}
    X, ya, hr = [], [], []
    for ai, a in enumerate(C.ACTIVITIES):
        audio = list(real_clips.get(ai, []))
        audio += [synth.activity(a, rng) for _ in range(per_class - len(audio))]
        X.append(logmel(np.stack(audio))); ya += [ai] * len(audio); hr.append(_hours(ai, rng, len(audio)))
    X, ya, hr = np.concatenate(X), np.array(ya), np.concatenate(hr)
    idx = rng.permutation(len(X)); X, ya, hr = X[idx], ya[idx], hr[idx]
    n = len(X); a, b = int(.7 * n), int(.85 * n)
    mk = lambda s: dict(X=X[s], ya=ya[s], yo=np.array(C.ACT_TO_OCC)[ya[s]], hr=hr[s])
    return dict(train=mk(slice(0, a)), val=mk(slice(a, b)), test=mk(slice(b, n)))


def build_anomaly_set(per_type=60, seed=7):
    z = _cached(f"anomaly_{per_type}_{seed}", lambda: dict(zip(("X", "k", "h"), _build_anomaly_set(per_type, seed))))
    return z["X"], z["k"], z["h"]


def _build_anomaly_set(per_type, seed):
    """Unusual events laid over a quiet or busy background, at daytime hours (so only SOUND is unusual)."""
    rng = np.random.default_rng(seed)
    audio, k, hours = [], [], []
    for ki, name in enumerate(C.ANOMALIES):
        for _ in range(per_type):
            bg = synth.activity(rng.choice(["empty", "empty", "typing", "speech", "conversation"]), rng)
            audio.append(np.clip(bg + synth.event(name, rng), -1, 1)); k.append(ki); hours.append(rng.integers(8, 18))
    return logmel(np.stack(audio)), np.array(k), np.array(hours)
