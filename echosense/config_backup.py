from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR, MODEL_DIR, DATA_DIR = ROOT / "outputs", ROOT / "models", ROOT / "data"
CKPT_PATH = MODEL_DIR / "echosense_torch.pt"
LITE_PATH = MODEL_DIR / "echosense_lite.pkl"

SR = 16000
N_FFT, HOP, N_MELS, N_FRAMES = 512, 256, 64, 128
WIN_SAMPLES = N_FRAMES * HOP            # 32768 samples = 2.05 s
HOP_SEC = 0.5                           # one analysis step every 0.5 s
PERSIST = 2                             # consecutive windows above threshold before an alert (~1 s)

ACTIVITIES = ["empty", "typing", "speech", "conversation", "footsteps", "music", "crowd"]
ANOMALIES = ["glass_break", "alarm", "door_slam", "scream"]
OCC_NAMES = ["Empty", "1 person", "2-3 people", "Crowd (4+)"]
ACT_TO_OCC = [0, 1, 1, 2, 1, 1, 3]      # activity -> occupancy level

ALERT_THRESHOLD = 0.5
DEAD_ZONE = 0.15
