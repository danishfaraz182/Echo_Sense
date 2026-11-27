"""Log-mel spectrograms in pure NumPy (64 bands x 128 frames for a 2.05 s window)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from . import config as C

_HANN = np.hanning(C.N_FFT).astype(np.float32)


def _mel_fb(sr=C.SR, n_fft=C.N_FFT, n_mels=C.N_MELS, fmin=50.0, fmax=8000.0):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((len(bins), n_mels), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[:, i] = np.maximum(0, np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)))
    return fb / np.maximum(fb.sum(0, keepdims=True), 1e-9) * 2


_FB = _mel_fb()


def logmel(x):
    """x: (N,) or (B,N) float audio of WIN_SAMPLES -> (64,128) or (B,64,128) in dB."""
    single = x.ndim == 1
    x = np.atleast_2d(x).astype(np.float32)
    out = []
    for i in range(0, len(x), 64):
        b = np.pad(x[i:i + 64], ((0, 0), (C.N_FFT // 2,) * 2), mode="reflect")
        fr = sliding_window_view(b, C.N_FFT, axis=1)[:, ::C.HOP][:, :C.N_FRAMES] * _HANN
        p = np.abs(np.fft.rfft(fr, axis=2)) ** 2
        out.append((10 * np.log10(p @ _FB + 1e-10)).transpose(0, 2, 1))
    y = np.concatenate(out).astype(np.float32)
    return y[0] if single else y
