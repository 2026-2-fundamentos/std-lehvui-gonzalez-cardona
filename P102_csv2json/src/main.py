import csv
import json
from pathlib import Path

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ACTIVITY_DIR / "data" / "drivers.csv"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "drivers.json"

FIELDS = ["driverId", "name", "certified", "wage-plan"]


def main():

    with open(INPUT_FILE, "r", encoding="utf-8", newline="") as file:
        records = [{field: row[field] for field in FIELDS} for row in csv.DictReader(file)]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
