"""Dataset loading and preparation for the UCI ILPD dataset."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

FEATURES = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]
TARGET = "Selector"


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    """Load a local ILPD CSV or fetch the official UCI dataset (ID 225)."""
    if csv_path:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        # UCI's raw file has no header.
        raw = pd.read_csv(path, header=None)
        if raw.shape[1] == 11:
            first_row = raw.iloc[0].astype(str).str.strip().str.lower().tolist()
            if "age" in first_row and ("selector" in first_row or "dataset" in first_row):
                raw = raw.iloc[1:].reset_index(drop=True)
            raw.columns = FEATURES + [TARGET]
            return normalize_columns(raw)
        df = pd.read_csv(path)
        return normalize_columns(df)

    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=225)
        X = dataset.data.features.copy()
        y = dataset.data.targets.copy()
        df = pd.concat([X, y], axis=1)
        return normalize_columns(df)
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch ILPD from UCI. Check your internet connection, "
            "or download the CSV from https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset "
            "and pass --data path/to/file.csv."
        ) from exc


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common UCI column-name variants to this project's schema."""
    df = df.copy()
    mapping = {}
    for col in df.columns:
        key = str(col).strip().lower()
        aliases = {
            "age": "Age", "gender": "Gender", "tb": "TB", "total bilirubin": "TB",
            "db": "DB", "direct bilirubin": "DB", "alkphos": "Alkphos",
            "sgpt": "Sgpt", "sgot": "Sgot", "tp": "TP", "alb": "ALB",
            "a/g ratio": "A/G Ratio", "ag ratio": "A/G Ratio", "selector": "Selector",
            "dataset": "Selector", "class": "Selector",
        }
        mapping[col] = aliases.get(key, col)
    df = df.rename(columns=mapping)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        # Some CSV exports contain the expected 11 columns but unfamiliar headers.
        if len(df.columns) == 11:
            df.columns = FEATURES + [TARGET]
        else:
            raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df[FEATURES + [TARGET]]
