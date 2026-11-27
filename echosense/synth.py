"""Procedural room-sound generator (no downloads). Everything is 16 kHz float32 in [-1, 1]."""
import numpy as np
from scipy.signal import lfilter, butter
from . import config as C

SR = C.SR


def _bp(x, lo, hi, order=2):
    b, a = butter(order, [lo / (SR / 2), min(hi, SR / 2 - 1) / (SR / 2)], "band")
    return lfilter(b, a, x)


def _lp(x, hi, order=2):
    b, a = butter(order, hi / (SR / 2), "low")
    return lfilter(b, a, x)


def _pink(n, rng, level):
    w = rng.standard_normal(n)
    return (_lp(w, 1500, 1) * 0.7 + w * 0.15) * level


def _env(n, rate, rng, duty=0.6, smooth=0.04):
    """Random on/off syllable-like envelope."""
    k = max(1, int(n / (SR / rate)))
    on = (rng.random(k + 2) < duty).astype(float)
    e = np.repeat(on, int(SR / rate) + 1)[:n]
    sm = int(smooth * SR)
    return np.convolve(e, np.ones(sm) / sm, "same") if sm > 1 else e


def _voice(n, rng, f0, level, rate=4.0, duty=0.65):
    t = np.arange(n) / SR
    f = f0 * (1 + 0.04 * np.sin(2 * np.pi * rng.uniform(3, 6) * t + rng.uniform(0, 6)) + 0.1 * _lp(rng.standard_normal(n), 3, 1))
    ph = 2 * np.pi * np.cumsum(f) / SR
    formants = rng.uniform([450, 1100, 2400], [800, 1900, 3000])
    sig = np.zeros(n)
    for h in range(1, int(4000 / f0)):
        hf = h * f0
        gain = sum(np.exp(-((hf - fm) / 220) ** 2) for fm in formants) + 0.05 / h
        sig += gain * np.sin(h * ph)
    sig = sig / (np.abs(sig).max() + 1e-9)
    return sig * _env(n, rate * rng.uniform(.8, 1.3), rng, duty) * level


def _impulses(n, rng, times, fn):
    x = np.zeros(n)
    for t in times:
        s = int(t * SR)
        if 0 <= s < n:
            seg = fn()
            x[s:s + len(seg)] += seg[:n - s]
    return x


def activity(name, rng, n=C.WIN_SAMPLES):
    g = 10 ** rng.uniform(-0.25, 0.25)          # +-2.5 dB level jitter
    room = _pink(n, rng, rng.uniform(.004, .009))
    if name == "empty":
        t = np.arange(n) / SR
        hum = rng.uniform(.0008, .003) * np.sin(2 * np.pi * rng.choice([50, 100, 120]) * t)
        x = room * .6 + hum
        if rng.random() < .3:                      # distant fridge / AC drone
            x += _bp(rng.standard_normal(n), 80, 300) * rng.uniform(.003, .008)
    elif name == "typing":
        dur = n / SR
        times = np.cumsum(rng.exponential(1 / rng.uniform(4, 8), 60)); times = times[times < dur]
        def click():
            m = int(rng.uniform(.006, .012) * SR)
            return _bp(rng.standard_normal(m), rng.uniform(1500, 2500), rng.uniform(4000, 7000)) * np.exp(-np.arange(m) / (m / 4)) * rng.uniform(.15, .5)
        x = room + _impulses(n, rng, times, click)
    elif name == "speech":
        x = room + _voice(n, rng, rng.uniform(95, 230), rng.uniform(.12, .25))
    elif name == "conversation":
        x = room
        for f0 in rng.uniform(95, 250, rng.integers(2, 4)):
            x = x + _voice(n, rng, f0, rng.uniform(.08, .18), duty=.5)
    elif name == "footsteps":
        dur = n / SR; period = rng.uniform(.45, .65)
        times = np.arange(rng.uniform(0, .4), dur, period)
        def step():
            m = int(.09 * SR)
            return _lp(rng.standard_normal(m), rng.uniform(250, 600)) * np.exp(-np.arange(m) / (m / 5)) * rng.uniform(.25, .6)
        x = room + _impulses(n, rng, times, step) + _impulses(n, rng, times + .04, lambda: _bp(rng.standard_normal(300), 2000, 5000) * np.hanning(300) * .03)
    elif name == "music":
        t = np.arange(n) / SR; x = room * .5
        bpm = rng.uniform(80, 130); beat = 60 / bpm
        root = rng.choice([110, 130.8, 146.8, 164.8, 196])
        for k in range(int(n / SR / beat) + 1):
            chord = root * np.array([1, 1.25, 1.5]) * rng.choice([1, 1.122, 1.335])
            s0, s1 = int(k * beat * SR), min(n, int((k + 1) * beat * SR))
            tt = t[s0:s1] - t[s0] if s1 > s0 else t[:0]
            note = sum(sum(np.sin(2 * np.pi * h * f * tt) / h for h in (1, 2, 3, 4)) for f in chord)
            x[s0:s1] += note * np.exp(-tt * 2.2) * rng.uniform(.03, .05)
    elif name == "crowd":
        x = room * 1.2
        for f0 in rng.uniform(90, 300, rng.integers(9, 16)):
            x = x + _voice(n, rng, f0, rng.uniform(.03, .07), rate=rng.uniform(3, 6), duty=.6)
        x += _bp(rng.standard_normal(n), 300, 3500) * .02
    else:
        raise ValueError(name)
    return (x * g).astype(np.float32)


def event(name, rng, n=C.WIN_SAMPLES, pos=None):
    """An unusual event (never used for training). Returns an n-sample clip, silence elsewhere."""
    x = np.zeros(n)
    pos = int(rng.uniform(.1, .45) * n) if pos is None else pos
    t = np.arange(n - pos) / SR
    if name == "glass_break":
        crack = rng.standard_normal(len(t)) * np.exp(-t / .03)
        ring = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / rng.uniform(.15, .45)) for f in rng.uniform(2500, 7500, 14))
        tinkle = _impulses(len(t), rng, np.sort(rng.uniform(.1, .9, 25)), lambda: _bp(rng.standard_normal(200), 3000, 7500) * np.hanning(200) * .6)
        seg = _bp(crack * .9, 1500, 7800) * 1.2 + ring * .08 + tinkle * .8
        seg = seg / np.abs(seg).max() * rng.uniform(.6, .9)
    elif name == "alarm":
        f = rng.uniform(2200, 3200); gate = (np.sin(2 * np.pi * rng.uniform(3, 5) * t) > -.2).astype(float)
        seg = (np.sin(2 * np.pi * f * t) + .4 * np.sin(2 * np.pi * 2 * f * t)) * _lp(gate, 80, 1) * rng.uniform(.3, .5)
    elif name == "door_slam":
        thump = _lp(rng.standard_normal(len(t)), rng.uniform(100, 200)) * np.exp(-t / .12) * 3
        crack = _bp(rng.standard_normal(len(t)), 600, 3000) * np.exp(-t / .02) * 1.2
        seg = thump + crack; seg = seg / np.abs(seg).max() * rng.uniform(.7, .95)
    elif name == "scream":
        f0 = rng.uniform(700, 1100); f = f0 * (1 + .25 * np.minimum(t / .4, 1) + .02 * np.sin(2 * np.pi * 7 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        seg = sum(np.sin(h * ph) / h ** .7 for h in range(1, 9)) * np.minimum(t / .05, 1) * np.exp(-np.maximum(t - 1.0, 0) / .3)
        seg = seg / np.abs(seg).max() * rng.uniform(.5, .8)
    else:
        raise ValueError(name)
    seg = seg[:n - pos]
    x[pos:pos + len(seg)] = seg
    return x.astype(np.float32)
