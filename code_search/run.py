"""Train or evaluate code search models on CSN-Python."""

from pathlib import Path

from common.runner import run
from .data import read_records
from .metrics import evaluate

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    run("search", ROOT, read_records, evaluate)
