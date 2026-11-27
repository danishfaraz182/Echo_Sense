
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

CKPT_PATH = MODEL_DIR / "echosense_torch.pt"
LITE_PATH = MODEL_DIR / "echosense_lite.pkl"


# ============================================================
# AUDIO SETTINGS
# ============================================================

SR = 16000

N_FFT = 512
HOP = 256
N_MELS = 64
N_FRAMES = 128

# 128 frames × 256 samples = 32768 samples
# 32768 / 16000 = approximately 2.05 seconds
WIN_SAMPLES = N_FRAMES * HOP

# One analysis step every 0.5 seconds
HOP_SEC = 0.5

# Number of consecutive unusual windows before alert
PERSIST = 2


# ============================================================
# ECHOSENSE SOUND CLASSES
# ============================================================
#
# These are the 50 classes from ESC-50.
#
# IMPORTANT:
# The names must exactly match the folders inside:
#
# data/real/
#
# Each class contains 40 WAV files.
# ============================================================

ACTIVITIES = [
    "airplane",
    "breathing",
    "brushing_teeth",
    "can_opening",
    "car_horn",
    "cat",
    "chainsaw",
    "chirping_birds",
    "church_bells",
    "clapping",
    "clock_alarm",
    "clock_tick",
    "coughing",
    "cow",
    "crackling_fire",
    "crickets",
    "crow",
    "crying_baby",
    "dog",
    "door_wood_creaks",
    "door_wood_knock",
    "drinking_sipping",
    "engine",
    "fireworks",
    "footsteps",
    "frog",
    "glass_breaking",
    "hand_saw",
    "helicopter",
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
    "siren",
    "sneezing",
    "snoring",
    "thunderstorm",
    "toilet_flush",
    "train",
    "vacuum_cleaner",
    "washing_machine",
    "water_drops",
    "wind",
]


# ============================================================
# UNUSUAL / ANOMALY SOUNDS
# ============================================================
#
# These sounds are kept separate from the 50 normal
# ESC-50 classification classes.
#
# They are used by EchoSense's anomaly detection system.
# ============================================================

ANOMALIES = [
    "alarm",
    "door_slam",
    "scream",
]


# ============================================================
# OCCUPANCY CLASSES
# ============================================================
#
# EchoSense also estimates how many people may be present.
#
# 0 = Unknown / Non-human
# 1 = 1 person
# 2 = 2-3 people
# 3 = Crowd (4+)
# ============================================================

OCC_NAMES = [
    "Unknown / Non-human",
    "1 person",
    "2-3 people",
    "Crowd (4+)",
]


# ============================================================
# ACTIVITY -> OCCUPANCY MAPPING
# ============================================================
#
# Each number corresponds to OCC_NAMES above.
#
# Most ESC-50 classes are environmental/non-human sounds,
# so they are mapped to:
#
# 0 = Unknown / Non-human
#
# Human-related sounds such as footsteps, coughing,
# typing, laughing, sneezing and snoring are mapped to:
#
# 1 = 1 person
#
# This is only a starting mapping. We can improve the
# occupancy system later using dedicated human/room data.
# ============================================================

ACT_TO_OCC = [
    0,  # airplane
    0,  # breathing
    0,  # brushing_teeth
    0,  # can_opening
    0,  # car_horn
    0,  # cat
    0,  # chainsaw
    0,  # chirping_birds
    0,  # church_bells
    0,  # clapping
    0,  # clock_alarm
    0,  # clock_tick
    1,  # coughing
    0,  # cow
    0,  # crackling_fire
    0,  # crickets
    0,  # crow
    0,  # crying_baby
    0,  # dog
    0,  # door_wood_creaks
    0,  # door_wood_knock
    0,  # drinking_sipping
    0,  # engine
    0,  # fireworks
    1,  # footsteps
    0,  # frog
    0,  # glass_breaking
    0,  # hand_saw
    0,  # helicopter
    0,  # hen
    0,  # insects
    1,  # keyboard_typing
    1,  # laughing
    0,  # mouse_click
    0,  # pig
    1,  # pouring_water
    0,  # rain
    0,  # rooster
    0,  # sea_waves
    0,  # sheep
    0,  # siren
    1,  # sneezing
    1,  # snoring
    0,  # thunderstorm
    0,  # toilet_flush
    0,  # train
    0,  # vacuum_cleaner
    0,  # washing_machine
    0,  # water_drops
    0,  # wind
]


# ============================================================
# ALERT SETTINGS
# ============================================================

# Novelty/anomaly score above this value can trigger
# an unusual-sound alert.
ALERT_THRESHOLD = 0.5

# Prevents unstable decisions around the threshold.
DEAD_ZONE = 0.15
