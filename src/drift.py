"""Report deviations using the original training means and standard errors."""
import json
from pathlib import Path

import pandas as pd
from src.build_dataset import RAW, build, read_events, read_tables
from src.train import NUMERIC


def report(train, month):
    return {field: {"train_mean": float(train[field].mean()),
                    "month_mean": float(month[field].mean()),
                    "flag": bool(abs(month[field].mean() - train[field].mean()) > 3 * train[field].sem())}
            for field in NUMERIC}


if __name__ == "__main__":
    import sys
    train = pd.read_parquet("data/splits/train.parquet")
    orders, items = read_events(RAW) if sys.argv[1] == "events" else read_tables(RAW)
    month = build(orders, items, [pd.Period("2026-01", freq="M")])
    Path("reports/drift.json").write_text(json.dumps(report(train, month), indent=2) + "\n")
