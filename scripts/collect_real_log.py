"""Read-only ingestion of operator-annotated trial outcomes from JSONL."""

import argparse, json, pandas as pd
from pathlib import Path


def convert(rows):
    df = pd.DataFrame(rows)
    req = {"scenario", "method", "trial_id", "outcome", "source"}
    if df.empty or not req.issubset(df) or df[list(req)].isna().any().any():
        raise ValueError(req)
    if df.duplicated(["scenario", "method", "trial_id"]).any():
        raise ValueError("Duplicate trial")
    if not df.outcome.isin(
        ["success", "fall", "timeout", "exit", "intervention"]
    ).all():
        raise ValueError("Unknown outcome")
    for name in ["success", "fall"]:
        df[name] = (df.outcome == name).astype(int)
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    convert(
        [json.loads(r) for r in a.input.read_text().splitlines() if r.strip()]
    ).to_csv(a.out, index=False)
