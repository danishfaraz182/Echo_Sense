"""Prove that EchoSense stored no audio.   python -m scripts.privacy_audit"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from echosense import config as C
from echosense.privacy import audit_directory

found = audit_directory(C.OUT_DIR, C.MODEL_DIR)
print("Scanned:", C.OUT_DIR, C.MODEL_DIR)
print("PASS - no audio files stored." if not found else "FAIL - audio files found:\n  " + "\n  ".join(found))
sys.exit(1 if found else 0)
