"""Train the scikit-learn baseline (no PyTorch needed).  python -m scripts.train_lite"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from echosense.backends import LiteBackend
from echosense.dataset import load_splits
from echosense.config import LITE_PATH

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--real", action="store_true", help="also use data/real/<activity>/*.wav")
    a = ap.parse_args()
    S = load_splits(a.per_class, a.seed, a.real)
    LiteBackend().fit(S).save()
    print("saved", LITE_PATH)
