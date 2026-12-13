"""UAR from actual labelled SER predictions, independent of ASR and pitch."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import save_json


def evaluate(rows: list[dict], labels: list[str]) -> dict:
    if not rows or not labels or len(labels) != len(set(labels)):
        raise ValueError("Need nonempty predictions and unique declared emotion labels")
    ids = [row["utterance_id"] for row in rows]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Utterance IDs must be nonempty and unique")
    if any(row[key] not in labels for row in rows for key in ("emotion", "prediction")):
        raise ValueError("Unknown reference or predicted emotion label")
    per_class = []
    for label in labels:
        actual = [row for row in rows if row["emotion"] == label]
        if not actual:
            raise ValueError(f"No reference support for declared class {label}; UAR would be incomplete")
        correct = sum(row["prediction"] == label for row in actual)
        per_class.append({"emotion": label, "support": len(actual), "correct": correct,
                          "recall": correct / len(actual)})
    return {"utterances": len(rows), "uar": sum(x["recall"] for x in per_class) / len(labels),
            "per_class": per_class, "input_kind": "user_supplied_SER_predictions",
            "warning": "Metric calculation alone does not validate dataset, recognizer, paired conditions or speaker independence"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserving previous metric output")
    with args.predictions.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    save_json(args.output, evaluate(rows, args.labels))


if __name__ == "__main__":
    main()
