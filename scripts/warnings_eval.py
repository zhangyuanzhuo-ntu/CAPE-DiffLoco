"""Lead-time evaluation at a validation-calibrated stable-window alarm rate."""

import argparse
import numpy as np
import pandas as pd
import torch
from benchmark import gait, EventModel, K
from pathlib import Path


@torch.no_grad()
def scoring(m, seed):
    x, y, gap = gait(seed, 12)
    c = y[:, :, 0, :, 0].numpy().astype(bool)
    pred = torch.cat([m(z).sigmoid() for z in x.flatten(0, 1).split(1024)]).reshape_as(
        y
    )
    risk = np.where(c, 1 - pred[:, :, 5, :, 0].numpy(), pred[:, :, 5, :, 0].numpy())
    stable = (y[:, :, :, :, 0].numpy() == c[:, :, None, :]).all(axis=2)
    return c, gap, risk, stable


def evaluate(root):
    torch.set_num_threads(1)
    for path in sorted(root.glob("*_*/model.pt")):
        model = EventModel(16)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        name, seed = path.parent.name.split("_")
        _, _, risk, stable = scoring(model, 3731)
        threshold = np.quantile(risk[stable], 0.95)
        c, gap, risk, stable = scoring(model, 8731)
        alarms = risk > threshold
        rows = []
        for i, t, j in zip(*np.where(c[:, 1:] != c[:, :-1])):
            t += 1
            if t < K or not np.all(c[i, t - K : t, j] == c[i, t - 1, j]):
                continue
            hits = np.flatnonzero(alarms[i, t - K : t, j])
            lead = 10 * (K - int(hits[0])) if len(hits) else 0
            rows.append(
                [
                    name,
                    int(seed),
                    i,
                    j,
                    t,
                    "on" if c[i, t, j] else "off",
                    int(gap[i, t - K : t + 1, j].any()),
                    lead,
                    threshold,
                    alarms[stable].mean(),
                ]
            )
        pd.DataFrame(
            rows,
            columns="method seed episode foot tick type gap lead_ms threshold false_rate".split(),
        ).to_csv(path.parent / "warnings.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/bench"))
    evaluate(ap.parse_args().out)
