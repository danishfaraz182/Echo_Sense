
"""Time-of-day context for EchoSense.

Supports any number of activities defined in config.py.
The original version was hard-coded for 7 activities.
"""

import numpy as np
from . import config as C


# ============================================================
# Activity groups
# ============================================================

# Activities that are generally more likely during daytime.
DAY_ACTIVITIES = {
    "brushing_teeth",
    "can_opening",
    "clapping",
    "drinking_sipping",
    "footsteps",
    "keyboard_typing",
    "laughing",
    "mouse_click",
    "pouring_water",
    "sneezing",
}

# Activities that can reasonably occur at night.
NIGHT_ACTIVITIES = {
    "breathing",
    "snoring",
    "crying_baby",
}

# Outdoor sounds that are somewhat more likely during
# daytime. This is only a weak contextual preference.
OUTDOOR_ACTIVITIES = {
    "airplane",
    "car_horn",
    "chainsaw",
    "chirping_birds",
    "church_bells",
    "cow",
    "crickets",
    "crow",
    "engine",
    "fireworks",
    "frog",
    "helicopter",
    "hen",
    "insects",
    "pig",
    "rooster",
    "sea_waves",
    "sheep",
    "siren",
    "train",
    "wind",
}


# ============================================================
# Day/night weighting
# ============================================================

def day_weight(h):
    """Return daytime weight for hour h.

    0.0 = night
    1.0 = full daytime

    00:00-05:59 -> night
    06:00-08:59 -> gradual transition
    09:00-16:59 -> full day
    17:00-21:59 -> gradual transition
    22:00-23:59 -> night
    """

    h = float(h) % 24

    if h < 6 or h >= 22:
        return 0.0

    if h < 9:
        return (h - 6) / 3

    if h < 17:
        return 1.0

    return 1 - (h - 17) / 5


# ============================================================
# Default prior
# ============================================================

def default_prior(h):
    """Return a 50-class time-of-day prior.

    The number of classes is taken automatically from
    C.ACTIVITIES, so this will continue working if the
    activity list changes.
    """

    n = len(C.ACTIVITIES)

    # Start with equal probability for every activity.
    prior = np.ones(
        n,
        dtype=np.float64
    )

    w = day_weight(h)

    # Create a name -> class-index lookup.
    activity_to_idx = {
        name: i
        for i, name in enumerate(C.ACTIVITIES)
    }

    # --------------------------------------------------------
    # Daytime activities
    # --------------------------------------------------------

    for name in DAY_ACTIVITIES:
        if name in activity_to_idx:
            idx = activity_to_idx[name]
            prior[idx] *= (1.0 + 1.5 * w)

    # --------------------------------------------------------
    # Night activities
    # --------------------------------------------------------

    for name in NIGHT_ACTIVITIES:
        if name in activity_to_idx:
            idx = activity_to_idx[name]
            prior[idx] *= (1.0 + 1.5 * (1.0 - w))

    # --------------------------------------------------------
    # Outdoor activities
    # --------------------------------------------------------

    for name in OUTDOOR_ACTIVITIES:
        if name in activity_to_idx:
            idx = activity_to_idx[name]
            prior[idx] *= (1.0 + 0.4 * w)

    # --------------------------------------------------------
    # Normalize so probabilities sum to 1.
    # --------------------------------------------------------

    total = prior.sum()

    if total <= 0:
        return np.ones(n, dtype=np.float64) / n

    return prior / total


# ============================================================
# Context profile
# ============================================================

class ContextProfile:
    """24 hourly activity distributions.

    Starts with a sensible time-of-day routine and can
    gradually adapt using update().
    """

    def __init__(self, strength=300.0, lr=0.05):

        self.n_classes = len(C.ACTIVITIES)

        self.counts = np.array(
            [
                default_prior(h) * strength
                for h in range(24)
            ],
            dtype=np.float64
        )

        self.lr = lr

    # --------------------------------------------------------
    # Expected distribution
    # --------------------------------------------------------

    def expected(self, hour):
        """Return expected activity distribution for an hour."""

        c = self.counts[
            int(hour) % 24
        ]

        total = c.sum()

        if total <= 0:
            return np.ones(
                self.n_classes,
                dtype=np.float64
            ) / self.n_classes

        return c / total

    # --------------------------------------------------------
    # Surprise score
    # --------------------------------------------------------

    def surprise(self, hour, probs):
        """Return contextual surprise score in [0, 1].

        Low score:
            Activity is normal for that time.

        High score:
            Activity is unusual for that time.

        The acoustic model remains responsible for deciding
        which activity was detected.
        """

        probs = np.asarray(
            probs,
            dtype=np.float64
        )

        # Make sure the model and context profile use
        # the same number of activity classes.
        if len(probs) != self.n_classes:
            raise ValueError(
                f"Context expected {self.n_classes} "
                f"activity probabilities, but received "
                f"{len(probs)}."
            )

        predicted_activity = int(
            np.argmax(probs)
        )

        p = max(
            float(
                self.expected(hour)[predicted_activity]
            ),
            1e-3
        )

        # Same surprise formula as the original project:
        #
        # S = (-log2(P) - 2) / 5
        #
        # Activities with probability >= 25%
        # produce zero surprise.
        surprise = (
            -np.log2(p) - 2
        ) / 5

        return float(
            np.clip(
                surprise,
                0.0,
                1.0
            )
        )

    # --------------------------------------------------------
    # Online learning
    # --------------------------------------------------------

    def update(self, hour, act_idx):
        """Gradually learn an observed activity at an hour."""

        act_idx = int(act_idx)

        if act_idx < 0 or act_idx >= self.n_classes:
            raise IndexError(
                f"Activity index {act_idx} is outside "
                f"the valid range 0-{self.n_classes - 1}."
            )

        self.counts[
            int(hour) % 24,
            act_idx
        ] += self.lr

