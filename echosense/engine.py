
"""EchoSense real-time decision engine.

Pipeline:
    audio -> CNN+LSTM -> activity/occupancy
          -> novelty + context + energy + suddenness + recent history
          -> human-readable environment decision

The neural network remains the classifier.
This module adds the real-time decision layer that explains
what is happening in the environment.
"""

import time
from collections import deque

import numpy as np

from . import config as C
from .features import logmel
from .privacy import ui_payload


# ---------------------------------------------------------
# SCORE FUSION
# ---------------------------------------------------------

def fuse(n, s, dz=C.DEAD_ZONE):
    """Fuse acoustic novelty and context surprise.

    This is NOT treated as a probability of danger.
    It is only one signal used by the decision layer.
    """
    n2 = max(0.0, (n - dz) / (1 - dz))
    s2 = max(0.0, (s - dz) / (1 - dz))

    return float(1 - (1 - n2) * (1 - s2))


# ---------------------------------------------------------
# AUDIO RING BUFFER
# ---------------------------------------------------------

class Ring:
    """Last ~2.05 seconds of audio, kept in RAM only."""

    def __init__(self, n=C.WIN_SAMPLES):
        self.buf = np.zeros(n, np.float32)
        self.n = n
        self.filled = 0

    def push(self, x):
        x = np.asarray(x, np.float32)

        if len(x) == 0:
            return

        x = x[-self.n:]

        if len(x) >= self.n:
            self.buf = x.copy()
        else:
            self.buf = np.concatenate(
                [self.buf[len(x):], x]
            )

        self.filled = min(self.n, self.filled + len(x))

    @property
    def full(self):
        return self.filled >= self.n


# ---------------------------------------------------------
# AUDIO MEASUREMENTS
# ---------------------------------------------------------

def rms_energy(x):
    """Return normalized RMS sound energy."""
    x = np.asarray(x, np.float32)

    if len(x) == 0:
        return 0.0

    value = float(np.sqrt(np.mean(x * x) + 1e-12))

    # Convert into a convenient 0..1 display scale.
    # This is an acoustic level indicator, NOT a dB meter.
    return float(np.clip(value * 8.0, 0.0, 1.0))


def peak_energy(x):
    """Return normalized peak amplitude."""
    x = np.asarray(x, np.float32)

    if len(x) == 0:
        return 0.0

    return float(np.clip(np.max(np.abs(x)), 0.0, 1.0))


def suddenness(current_energy, previous_energy):
    """Estimate how suddenly the acoustic energy changed."""
    if previous_energy <= 1e-6:
        return 0.0

    change = (current_energy - previous_energy) / max(
        previous_energy, 0.05
    )

    return float(np.clip(change / 4.0, 0.0, 1.0))


# ---------------------------------------------------------
# SOUND DESCRIPTION
# ---------------------------------------------------------

def describe(mel):
    """Describe the acoustic shape in simple language.

    This is a supporting explanation only.
    The CNN+LSTM remains responsible for sound classification.
    """

    t = int(mel.max(0).argmax())

    col = mel[
        :,
        max(t - 2, 0):t + 3
    ].mean(1)

    w = 10 ** (col / 10)

    denominator = float(w.sum())

    if denominator <= 1e-12:
        return "unfamiliar sound"

    cen = float(
        (w * np.arange(64)).sum()
        / denominator
        / 63
    )

    wide = float(
        (col > col.max() - 25).mean()
    )

    if cen < 0.30:
        return "heavy low-frequency impact"

    if wide < 0.25:
        return "loud steady tone"

    if wide > 0.60:
        return "sharp broadband sound"

    if cen > 0.45:
        return "high-pitched sound"

    return "unfamiliar sound"


# ---------------------------------------------------------
# HUMAN READABLE ACTIVITY NAMES
# ---------------------------------------------------------

ACTIVITY_LABELS = {
    "airplane": "✈️ Airplane sound",
    "breathing": "😮 Breathing",
    "brushing_teeth": "🪥 Brushing teeth",
    "can_opening": "🥫 Can opening",
    "car_horn": "🚗 Car horn",
    "cat": "🐈 Cat sound",
    "chainsaw": "🪚 Chainsaw",
    "chirping_birds": "🐦 Bird sounds",
    "church_bells": "🔔 Bells",
    "clapping": "👏 Clapping",
    "clock_alarm": "⏰ Alarm",
    "clock_tick": "🕐 Clock ticking",
    "coughing": "😷 Coughing",
    "cow": "🐄 Cow sound",
    "crackling_fire": "🔥 Crackling fire",
    "crickets": "🦗 Crickets",
    "crow": "🐦 Crow",
    "crying_baby": "👶 Crying baby",
    "dog": "🐕 Dog sound",
    "door_wood_creaks": "🚪 Door creaking",
    "door_wood_knock": "🚪 Door knock",
    "drinking_sipping": "🥤 Drinking / sipping",
    "engine": "⚙️ Engine sound",
    "fireworks": "🎆 Fireworks",
    "footsteps": "👣 Footsteps",
    "frog": "🐸 Frog sound",
    "glass_breaking": "💥 Glass breaking pattern",
    "hand_saw": "🪚 Hand saw",
    "helicopter": "🚁 Helicopter",
    "hen": "🐔 Hen sound",
    "insects": "🪰 Insect sounds",
    "keyboard_typing": "⌨️ Keyboard typing",
    "laughing": "😂 Laughing",
    "mouse_click": "🖱️ Mouse clicking",
    "pig": "🐖 Pig sound",
    "pouring_water": "💧 Pouring water",
    "rain": "🌧️ Rain",
    "rooster": "🐓 Rooster",
    "sea_waves": "🌊 Sea waves",
    "sheep": "🐑 Sheep sound",
    "siren": "🚨 Siren",
    "sneezing": "🤧 Sneezing",
    "snoring": "😴 Snoring",
    "thunderstorm": "⛈️ Thunderstorm",
    "toilet_flush": "🚽 Toilet flush",
    "train": "🚆 Train",
    "vacuum_cleaner": "🧹 Vacuum cleaner",
    "washing_machine": "🧺 Washing machine",
    "water_drops": "💧 Water drops",
    "wind": "🌬️ Wind",
}


# ---------------------------------------------------------
# ACTIVITIES THAT ARE NOT NECESSARILY ROOM EVENTS
# ---------------------------------------------------------

NON_EVENT_ACTIVITIES = {
    "airplane",
    "breathing",
    "brushing_teeth",
    "can_opening",
    "cat",
    "chirping_birds",
    "church_bells",
    "clock_tick",
    "cow",
    "crackling_fire",
    "crickets",
    "crow",
    "dog",
    "drinking_sipping",
    "frog",
    "hen",
    "insects",
    "keyboard_typing",
    "laughing",
    "mouse_click",
    "pig",
    "pouring_water",
    "rain",
    "rooster",
    "sea_waves",
    "sheep",
    "snoring",
    "toilet_flush",
    "water_drops",
    "wind",
}


# Sounds that can be meaningful events.
EVENT_ACTIVITIES = {
    "alarm",
    "clock_alarm",
    "car_horn",
    "chainsaw",
    "door_wood_knock",
    "fireworks",
    "glass_breaking",
    "scream",
    "siren",
    "thunderstorm",
}


# ---------------------------------------------------------
# DECISION ENGINE
# ---------------------------------------------------------

class EchoEngine:

    def __init__(
        self,
        backend,
        profile,
        learn=True,
        ema=0.5
    ):
        self.be = backend
        self.prof = profile
        self.learn = learn
        self.ema = ema

        self.ring = Ring()

        # Smoothed predictions.
        self.pa = None
        self.po = None

        # Counters.
        self.hits = 0
        self.cool = 0
        self.alerting = False

        # Time/update counter.
        self.t = 0

        # Previous acoustic state.
        self.previous_energy = 0.0

        # Recent environment history.
        self.activity_history = deque(maxlen=10)
        self.energy_history = deque(maxlen=10)
        self.score_history = deque(maxlen=10)

        # Last confirmed event.
        self.last_event = None

    # -----------------------------------------------------
    # RECENT ENVIRONMENT
    # -----------------------------------------------------

    def recent_activity(self):
        """Return the most common recent activity."""
        if not self.activity_history:
            return None

        values = list(self.activity_history)

        counts = {}

        for value in values:
            counts[value] = counts.get(value, 0) + 1

        return max(counts, key=counts.get)

    # -----------------------------------------------------
    # CLASSIFICATION CONFIDENCE
    # -----------------------------------------------------

    def classification_quality(self, probability):
        """Convert model confidence into a simple 0..1 quality."""
        return float(np.clip(probability, 0.0, 1.0))

    # -----------------------------------------------------
    # DECISION
    # -----------------------------------------------------

    def decide(
        self,
        activity,
        confidence,
        novelty,
        surprise,
        score,
        energy,
        sudden,
        previous_activity
    ):
        """Convert ML signals into a human-readable decision."""

        # -----------------------------------------------
        # Recognized activity
        # -----------------------------------------------

        recognized = confidence >= 0.45

        # -----------------------------------------------
        # Strong sudden event
        # -----------------------------------------------

        strong_impact = (
            sudden >= 0.55
            and energy >= 0.35
        )

        # -----------------------------------------------
        # Very unusual acoustic pattern
        # -----------------------------------------------

        acoustic_change = (
            novelty >= 0.65
            or score >= 0.65
        )

        # -----------------------------------------------
        # Activity itself may represent an event
        # -----------------------------------------------

        named_event = activity in EVENT_ACTIVITIES

        # -----------------------------------------------
        # Determine state
        # -----------------------------------------------

        if strong_impact:
            status = "UNUSUAL"
            event = "Sudden acoustic impact"
            severity = "HIGH"

        elif named_event and confidence >= 0.50:
            status = "UNUSUAL"
            event = ACTIVITY_LABELS.get(
                activity,
                activity.replace("_", " ").title()
            )
            severity = "MEDIUM"

        elif not recognized:
            status = "UNRECOGNIZED"
            event = "Unknown / mixed audio"
            severity = "LOW"

        elif acoustic_change and confidence < 0.60:
            status = "MONITORING"
            event = "Acoustic environment changed"
            severity = "LOW"

        elif acoustic_change and activity in NON_EVENT_ACTIVITIES:
            status = "MONITORING"
            event = ACTIVITY_LABELS.get(
                activity,
                activity.replace("_", " ").title()
            )
            severity = "LOW"

        else:
            status = "NORMAL"
            event = ACTIVITY_LABELS.get(
                activity,
                activity.replace("_", " ").title()
            )
            severity = "NONE"

        # -----------------------------------------------
        # Reasons
        # -----------------------------------------------

        reasons = []

        if sudden >= 0.55:
            reasons.append(
                "Sudden increase in sound energy"
            )

        if energy >= 0.70:
            reasons.append(
                "High acoustic energy"
            )

        if novelty >= 0.65:
            reasons.append(
                "Sound differs from learned patterns"
            )

        if surprise >= 0.65:
            reasons.append(
                "Activity is unusual for this context"
            )

        if (
            previous_activity is not None
            and previous_activity != activity
        ):
            reasons.append(
                "Current sound differs from recent room activity"
            )

        if not reasons:
            if status == "NORMAL":
                reasons.append(
                    "Environment is acoustically stable"
                )
            elif status == "UNRECOGNIZED":
                reasons.append(
                    "Audio does not closely match learned categories"
                )
            else:
                reasons.append(
                    "Additional monitoring is recommended"
                )

        # -----------------------------------------------
        # Human-readable message
        # -----------------------------------------------

        if status == "NORMAL":
            message = (
                f"The environment appears normal. "
                f"Detected {event.lower()}."
            )

        elif status == "MONITORING":
            message = (
                f"The acoustic environment has changed. "
                f"EchoSense is monitoring for confirmation."
            )

        elif status == "UNRECOGNIZED":
            message = (
                "EchoSense detected audio outside its "
                "known categories. No specific unusual event "
                "has been confirmed."
            )

        else:
            message = (
                f"An unusual acoustic event was detected: "
                f"{event}."
            )

        # -----------------------------------------------
        # Confidence for the final decision
        # -----------------------------------------------

        decision_confidence = max(
            confidence,
            novelty * 0.75,
            sudden * 0.80
        )

        decision_confidence = float(
            np.clip(decision_confidence, 0.0, 1.0)
        )

        return {
            "status": status,
            "event": event,
            "severity": severity,
            "decision_confidence": decision_confidence,
            "message": message,
            "reasons": reasons,
        }

    # -----------------------------------------------------
    # MAIN REAL-TIME STEP
    # -----------------------------------------------------

    def step(self, chunk, hour):

        self.ring.push(chunk)

        # Wait until enough audio is available.
        if not self.ring.full:
            return None

        t0 = time.perf_counter()

        x = self.ring.buf

        # -----------------------------------------------
        # Feature extraction
        # -----------------------------------------------

        mel = logmel(x)

        # -----------------------------------------------
        # Neural network prediction
        # -----------------------------------------------

        pa, po, emb = self.be.predict(mel[None])

        pa = pa[0]
        po = po[0]

        # Smooth predictions.
        self.pa = (
            pa
            if self.pa is None
            else self.ema * pa + (1 - self.ema) * self.pa
        )

        self.po = (
            po
            if self.po is None
            else self.ema * po + (1 - self.ema) * self.po
        )

        # -----------------------------------------------
        # Activity
        # -----------------------------------------------

        k = int(self.pa.argmax())

        activity = C.ACTIVITIES[k]

        confidence = float(self.pa[k])

        # -----------------------------------------------
        # Occupancy
        # -----------------------------------------------

        occ_idx = int(self.po.argmax())

        occ_name = C.OCC_NAMES[occ_idx]

        occ_confidence = float(self.po[occ_idx])

        # -----------------------------------------------
        # Novelty / context
        # -----------------------------------------------

        N = float(self.be.novelty(emb)[0])

        S = float(
            self.prof.surprise(
                hour,
                self.pa
            )
        )

        expected = self.prof.expected(hour)

        score = fuse(N, S)

        # -----------------------------------------------
        # Acoustic measurements
        # -----------------------------------------------

        energy = rms_energy(x)

        peak = peak_energy(x)

        sudden = suddenness(
            energy,
            self.previous_energy
        )

        self.previous_energy = energy

        # -----------------------------------------------
        # Recent environment
        # -----------------------------------------------

        previous_activity = self.recent_activity()

        self.activity_history.append(activity)
        self.energy_history.append(energy)
        self.score_history.append(score)

        # -----------------------------------------------
        # Make human-readable decision
        # -----------------------------------------------

        decision = self.decide(
            activity=activity,
            confidence=confidence,
            novelty=N,
            surprise=S,
            score=score,
            energy=energy,
            sudden=sudden,
            previous_activity=previous_activity,
        )

        # -----------------------------------------------
        # Persistence
        # -----------------------------------------------

        if decision["status"] == "UNUSUAL":
            self.hits += 1
            self.cool = 0
        else:
            self.hits = 0
            self.cool += 1

        raised = False

        # Confirm after persistence.
        if (
            self.hits >= C.PERSIST
            and not self.alerting
        ):
            self.alerting = True
            raised = True

            self.last_event = {
                "time": time.strftime("%H:%M:%S"),
                "event": decision["event"],
                "status": decision["status"],
                "severity": decision["severity"],
                "confidence": decision["decision_confidence"],
            }

        # Clear alert after stable audio.
        if self.alerting and self.cool >= 3:
            self.alerting = False

        # -----------------------------------------------
        # Learning
        # -----------------------------------------------

        if (
            self.learn
            and decision["status"] == "NORMAL"
            and score < 0.30
        ):
            self.prof.update(
                hour,
                k
            )

        # -----------------------------------------------
        # Update counter
        # -----------------------------------------------

        self.t += 1

        # -----------------------------------------------
        # UI payload
        # -----------------------------------------------

        payload = ui_payload(
            x,
            mel
        )

        return {
            # Basic timing.
            "t": self.t,
            "hour": int(hour),

            # -----------------------------------------
            # Main prediction
            # -----------------------------------------

            "activity": activity,
            "activity_label": ACTIVITY_LABELS.get(
                activity,
                activity.replace("_", " ").title()
            ),
            "activity_idx": k,
            "confidence": confidence,
            "probs": self.pa.tolist(),

            # -----------------------------------------
            # Occupancy
            # -----------------------------------------

            "occ_idx": occ_idx,
            "occ_name": occ_name,
            "occ_confidence": occ_confidence,

            # -----------------------------------------
            # Technical ML signals
            # -----------------------------------------

            "novelty": N,
            "surprise": S,
            "score": score,

            # -----------------------------------------
            # Real-time acoustic signals
            # -----------------------------------------

            "sound_energy": energy,
            "peak_energy": peak,
            "suddenness": sudden,

            # -----------------------------------------
            # Environment history
            # -----------------------------------------

            "previous_activity": previous_activity,
            "recent_activity": self.recent_activity(),

            # -----------------------------------------
            # Human-readable decision
            # -----------------------------------------

            "status": decision["status"],
            "event": decision["event"],
            "severity": decision["severity"],
            "decision_confidence": decision[
                "decision_confidence"
            ],
            "message": decision["message"],
            "reasons": decision["reasons"],

            # -----------------------------------------
            # Alert
            # -----------------------------------------

            "raised": raised,
            "alerting": self.alerting,
            "alert_note": (
                decision["message"]
                if self.alerting
                else ""
            ),

            # -----------------------------------------
            # Context
            # -----------------------------------------

            "expected": expected.tolist(),

            # -----------------------------------------
            # Performance
            # -----------------------------------------

            "ms": (
                time.perf_counter() - t0
            ) * 1000,

            # -----------------------------------------
            # Existing privacy-safe UI data
            # -----------------------------------------

            **payload,
        }

