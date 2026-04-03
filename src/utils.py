from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_json(payload: dict, path: str | Path) -> None:
    destination = Path(path)
    ensure_dir(destination.parent)
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
