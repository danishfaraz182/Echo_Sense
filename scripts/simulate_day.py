"""Replay a whole simulated day through the engine and plot it (no server, no waiting).
    python -m scripts.simulate_day
Injects two incidents: a person typing at 03:00 (context anomaly) and a glass break at 14:30."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from echosense import config as C
from echosense.backends import load_backend
from echosense.context import ContextProfile
from echosense.engine import EchoEngine
from echosense.sources import SimSource

ap = argparse.ArgumentParser()
ap.add_argument("--steps-per-hour", type=int, default=24, help="0.5 s analysis steps simulated per hour")
a = ap.parse_args()
be = load_backend("auto")
if be is None:
    sys.exit("Train a model first:  python -m scripts.train  (or scripts.train_lite)")

src = SimSource(seed=11, sharpen=10.0)
eng = EchoEngine(be, ContextProfile(), learn=False)
src.set_hour(0)
hop = int(C.SR * C.HOP_SEC)
for _ in range(C.WIN_SAMPLES // hop - 1):
    eng.ring.push(src.read(hop))

t, scores, occ, hours, acts, marks = [], [], [], [], [], []
step = 0
for hour in range(24):
    src.set_hour(hour)
    for i in range(a.steps_per_hour):
        if hour == 3 and i == 4:
            src.force("typing")                         # someone is in the room at 3 AM
        if hour == 4 and i == 0:
            src.force(None)
        if hour == 14 and i == 10:
            src.inject("glass_break")
        st = eng.step(src.read(hop), hour)
        if st:
            t.append(hour + i / a.steps_per_hour); scores.append(st["score"]); occ.append(st["occ_idx"])
            acts.append(st["activity"])
            if st["raised"]:
                marks.append((t[-1], st["alert_note"]))
fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.2]))
ax[0].step(t, occ, where="post", color="#2c7be5", lw=1.6)
ax[0].set_yticks(range(4), C.OCC_NAMES); ax[0].set_ylabel("Predicted occupancy"); ax[0].grid(alpha=.3)
ax[1].plot(t, scores, color="#e5484d", lw=1.4); ax[1].axhline(C.ALERT_THRESHOLD, color="k", ls="--", lw=1)
ax[1].set_ylabel("Deviation score"); ax[1].set_xlabel("Hour of day"); ax[1].set_ylim(0, 1.05)
ax[1].set_xticks(range(0, 25, 2)); ax[1].grid(alpha=.3)
for x, note in marks:
    ax[1].axvline(x, color="#e5484d", alpha=.35)
    ax[1].annotate(note.split(" - ")[0][:28], (x, 0.97), fontsize=8, rotation=90, va="top", ha="right")
fig.suptitle("EchoSense - one simulated day with two staged incidents (03:00 typing, 14:30 glass break)")
fig.tight_layout(); C.OUT_DIR.mkdir(exist_ok=True)
fig.savefig(C.OUT_DIR / "day_timeline.png", dpi=150)
print("alerts raised:"); [print(f"  {int(x):02d}:{int((x%1)*60):02d}  {n}") for x, n in marks]
print("saved outputs/day_timeline.png")
