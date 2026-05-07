"""Pretty-print accuracy / macro-F1 / macro-AUROC from results/summary.csv."""

from __future__ import annotations

import csv
from pathlib import Path


def main() -> None:
    summary_path = Path(__file__).resolve().parent.parent / "results" / "summary.csv"

    with summary_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            run_name = row["run_name"]
            test_accuracy = float(row["test_accuracy"])
            test_macro_auroc = float(row["test_macro_auroc"])
            test_macro_f1 = float(row["test_macro_f1"])

            print(f"{run_name}:")
            print(f"  test_accuracy: {test_accuracy:.4f}")
            print(f"  test_macro_f1: {test_macro_f1:.4f}")
            print(f"  test_macro_auroc: {test_macro_auroc:.4f}")


if __name__ == "__main__":
    main()
