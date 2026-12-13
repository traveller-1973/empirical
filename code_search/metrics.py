"""Mean reciprocal rank and average normalized rank."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def evaluate(records, scores, predictions):
    groups = defaultdict(list)
    for row, score in zip(records, scores):
        groups[row["query_id"]].append((row["label"], score))

    ranks = []
    for candidates in groups.values():
        relevant = [score for label, score in candidates if label == 1]
        if relevant:
            best = max(relevant)
            ranks.append(sum(score >= best for _, score in candidates))

    correct = sum(row["label"] == prediction for row, prediction in zip(records, predictions))
    return {
        "pairs": len(records),
        "ranked_queries": len(ranks),
        "accuracy": correct / len(records),
        "mrr": float(np.mean(1 / np.asarray(ranks))) if ranks else None,
    }


def normalized_ranks(rows):
    ratios = []
    for row in rows:
        rank, size = int(row["rank"]), int(row["candidate_count"])
        if not 1 <= rank <= size:
            raise ValueError("Each rank must be between 1 and the candidate count.")
        ratios.append(rank / size)
    return {"queries": len(ratios), "anr": float(np.mean(ratios)) if ratios else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranks", type=Path, help="CSV with rank and candidate_count columns")
    args = parser.parse_args()
    with args.ranks.open(encoding="utf-8", newline="") as stream:
        print(json.dumps(normalized_ranks(csv.DictReader(stream))))


if __name__ == "__main__":
    main()
