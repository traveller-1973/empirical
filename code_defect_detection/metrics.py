"""Accuracy and paired prediction changes."""

import argparse
import csv
import json
from pathlib import Path


def evaluate(records, scores, predictions):
    correct = sum(row["label"] == prediction for row, prediction in zip(records, predictions))
    return {"samples": len(records), "accuracy": correct / len(records)}


def read_predictions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        predictions = {}
        for row in csv.DictReader(stream):
            key = row["id"]
            if key in predictions:
                raise ValueError(f"Duplicate sample id: {key}")
            predictions[key] = int(row["prediction"])
    return predictions


def paired_changes(before, after):
    if before.keys() != after.keys():
        raise ValueError("The two prediction files must contain the same sample IDs.")
    initially_positive = [key for key, prediction in before.items() if prediction == 1]
    flipped = sum(after[key] == 0 for key in initially_positive)
    return {
        "initially_positive": len(initially_positive),
        "flipped": flipped,
        "asr": flipped / len(initially_positive) if initially_positive else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("comparison", type=Path)
    args = parser.parse_args()
    print(json.dumps(paired_changes(read_predictions(args.baseline), read_predictions(args.comparison))))


if __name__ == "__main__":
    main()
