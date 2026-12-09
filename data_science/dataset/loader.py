"""Load the CICIDS2017 MachineLearningCSV files with Pandas."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_science.config import LABEL_COLUMN, RAW_DIR


def list_raw_files(raw_dir: Path = RAW_DIR) -> list[Path]:
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}. Run `python scripts/download_dataset.py` first "
            "(or download MachineLearningCSV.zip from https://www.unb.ca/cic/datasets/ids-2017.html)."
        )
    return files


def read_flow_csv(path: Path) -> pd.DataFrame:
    """Read one CICFlowMeter CSV, stripping header whitespace and storing features as float32."""
    header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
    dtypes = {c: np.float32 for c in header if c.strip() != LABEL_COLUMN}
    dtypes.update({c: "string" for c in header if c.strip() == LABEL_COLUMN})
    try:
        df = pd.read_csv(path, encoding="latin-1", dtype=dtypes, na_values=["", "NaN", "nan"])
    except (ValueError, TypeError):
        # Fallback for files with stray non-numeric tokens.
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        for c in df.columns:
            if c.strip() != LABEL_COLUMN:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    df.columns = df.columns.str.strip()
    df["source_file"] = path.name
    return df


def load_raw(raw_dir: Path = RAW_DIR, verbose: bool = True) -> pd.DataFrame:
    frames = []
    for path in list_raw_files(raw_dir):
        df = read_flow_csv(path)
        if verbose:
            print(f"loaded {path.name}: {len(df):,} rows x {df.shape[1]} cols")
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["source_file"] = data["source_file"].astype("category")
    return data
