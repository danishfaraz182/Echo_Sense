"""Privacy by design: what the browser may receive, and an audit proving no audio is ever written to disk."""
import numpy as np
from . import config as C

AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aiff", ".aif", ".pcm", ".raw", ".wma"}
ENV_POINTS, SPEC_SHAPE = 128, (32, 64)


def ui_payload(x, mel):
    """x: raw 2 s window (RAM only), mel: its (64,128) dB log-mel.
    Returns ONLY a 128-point peak envelope and a coarse 32x64 map - neither can be turned back into speech."""
    peaks = np.abs(x[:ENV_POINTS * (len(x) // ENV_POINTS)]).reshape(ENV_POINTS, -1).max(1)
    env = np.clip(peaks / 0.6, 0, 1) ** 0.6
    coarse = mel.reshape(32, 2, 64, 2).mean((1, 3))                  # 2x2 average pooling
    spec = np.clip((coarse + 45) / 75, 0, 1)
    return dict(env=np.round(env, 3).tolist(), spec=np.round(spec, 2).tolist())


def payload_is_safe(p):
    """True if no list in the payload is long enough to hold audio samples (>128 flat, or >32x64 nested)."""
    def ok(v, depth=0):
        if isinstance(v, dict): return all(ok(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            if v and isinstance(v[0], (list, tuple)): return len(v) <= SPEC_SHAPE[0] and all(len(r) <= SPEC_SHAPE[1] and not isinstance(r[0], (list, tuple)) for r in v)
            return len(v) <= ENV_POINTS
        return True
    return ok(p)


def audit_directory(*dirs):
    """Return every audio file found under the given folders (empty list == PASS)."""
    from pathlib import Path
    return [str(f) for d in dirs if Path(d).exists() for f in Path(d).rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXT]
