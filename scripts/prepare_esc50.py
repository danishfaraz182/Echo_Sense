
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parent.parent

ESC_DIR = ROOT / "data" / "ESC-50"
AUDIO_DIR = ESC_DIR / "audio"
META_FILE = ESC_DIR / "meta" / "esc50.csv"

REAL_DIR = ROOT / "data" / "real"


def main():
    if not AUDIO_DIR.exists():
        print("ERROR: ESC-50 audio folder not found:")
        print(AUDIO_DIR)
        return

    if not META_FILE.exists():
        print("ERROR: esc50.csv not found:")
        print(META_FILE)
        return

    REAL_DIR.mkdir(parents=True, exist_ok=True)

    with open(META_FILE, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    copied = 0
    missing = 0

    for row in rows:
        filename = row["filename"]
        category = row["category"]

        source = AUDIO_DIR / filename
        destination_dir = REAL_DIR / category
        destination = destination_dir / filename

        destination_dir.mkdir(parents=True, exist_ok=True)

        if not source.exists():
            print("MISSING:", source)
            missing += 1
            continue

        if not destination.exists():
            shutil.copy2(source, destination)
            copied += 1

    print()
    print("ESC-50 preparation complete.")
    print("Total metadata entries:", len(rows))
    print("Files copied:", copied)
    print("Files missing:", missing)
    print("Real dataset folder:", REAL_DIR)


if __name__ == "__main__":
    main()

