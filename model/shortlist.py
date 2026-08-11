"""Feature shortlist loading for runtime inference."""

from pathlib import Path

import pandas as pd


def load_shortlist(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    shortlist = pd.read_csv(path)
    required = {"family", "feature", "qualified_feature"}
    missing = required - set(shortlist.columns)
    if missing:
        raise ValueError(f"Shortlist file {path} is missing required columns: {sorted(missing)}")

    sort_columns = [
        column
        for column in ("rank_composite", "rank_abs_d", "qualified_feature")
        if column in shortlist.columns
    ]
    return shortlist.sort_values(sort_columns).reset_index(drop=True)
