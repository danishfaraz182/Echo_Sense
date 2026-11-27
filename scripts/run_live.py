
"""Start the live dashboard.
   python -m scripts.run_live                    # simulator (no hardware needed)
   python -m scripts.run_live --source mic       # your real microphone
   python -m scripts.run_live --source mic --device 12
   python -m scripts.run_live --source wav --wav my_room.wav
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from echosense.app import run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--source",
        choices=["sim", "mic", "wav"],
        default="sim"
    )

    ap.add_argument("--wav")

    ap.add_argument(
        "--backend",
        choices=["auto", "torch", "lite"],
        default="auto"
    )

    ap.add_argument(
        "--port",
        type=int,
        default=5000
    )

    ap.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="sim/wav speed-up factor"
    )

    # IMPORTANT:
    # Convert numeric device ID such as 12 into integer 12.
    ap.add_argument(
        "--device",
        type=int,
        default=None,
        help="sounddevice input device ID"
    )

    a = ap.parse_args()

    if a.source == "wav" and not a.wav:
        ap.error("--wav is required with --source wav")

    run(
        a.source,
        a.wav,
        a.backend,
        port=a.port,
        speed=a.speed,
        device=a.device
    )

