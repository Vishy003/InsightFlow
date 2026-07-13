from __future__ import annotations

from pathlib import Path

from scripts.generate_demo_data import generate_customer_records
from src.bootstrap import run_pipeline


def main() -> None:
    raw_path = Path("data/raw/customer_records.csv")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists() or sum(1 for _ in raw_path.open(encoding="utf-8")) < 100:
        generate_customer_records().to_csv(raw_path, index=False)
    report = run_pipeline(raw_path, "data/processed", "models", "results")
    print(report)


if __name__ == "__main__":
    main()
