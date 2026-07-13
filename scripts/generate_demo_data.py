from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS = np.array(["West", "East", "North", "South", "Central"])
DEVICES = np.array(["mobile", "desktop", "tablet"])


def generate_customer_records(rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 76, rows)
    monthly_spend = np.round(rng.gamma(3.4, 34.0, rows) + 18, 2)
    support_tickets = np.clip(rng.poisson(2.2, rows), 0, 12)
    tenure = rng.integers(1, 97, rows)
    region = rng.choice(REGIONS, rows, p=[0.24, 0.22, 0.18, 0.21, 0.15])
    device = rng.choice(DEVICES, rows, p=[0.58, 0.32, 0.10])
    active = rng.binomial(1, 0.73, rows)

    logit = (
        -1.25
        + 0.44 * support_tickets
        - 0.024 * tenure
        - 0.85 * active
        + 0.004 * monthly_spend
        + 0.35 * (device == "mobile")
        + 0.25 * (region == "South")
        + rng.normal(0, 0.75, rows)
    )
    probability = 1 / (1 + np.exp(-logit))
    label = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "record_id": [f"CUST{index:05d}" for index in range(1, rows + 1)],
            "age": age,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "account_tenure_months": tenure,
            "region": region,
            "device_type": device,
            "is_active": np.where(active == 1, "true", "false"),
            "label": label,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic InsightFlow demo data.")
    parser.add_argument("--rows", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/raw/customer_records.csv")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_customer_records(args.rows, args.seed).to_csv(output, index=False)
    print(f"Generated {args.rows} records at {output}")


if __name__ == "__main__":
    main()
