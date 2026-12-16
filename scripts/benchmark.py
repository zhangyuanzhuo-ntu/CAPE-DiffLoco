"""Reproducible two-state delayed force-allocation experiment. No robot assets."""

import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from cape_diffloco.events import EventModel, event_loss, reliability

H, K, T = 10, 5, 600


def gait(seed, n):
    rng = np.random.default_rng(seed)
    t = np.arange(T + H + K)[None, :, None] * 0.01
    phase = (
        2
        * np.pi
        * (
            t * rng.uniform(1.55, 2.65, (n, 1, 1))
            + rng.random((n, 1, 1))
            + np.array([0, 0.5, 0.5, 0])
        )
    )
    phase += rng.normal(0, 0.085, (n, 1, 4)) + 0.13 * np.sin(5 * t)
    a = np.sin(phase)
    c = a > rng.uniform(-0.40, -0.15, (n, 1, 4))
    # Each disturbance is exogenous. No cue precedes a forced gap or slip.
    slip = np.zeros_like(c)
    gap = np.zeros_like(c)
    for i in range(n):
        for mask in [gap, slip]:
            for j in range(6):
                start = rng.integers(30, T - 20)
                mask[i, start : start + rng.integers(6, 21), rng.integers(4)] = True
    c &= ~gap
    b = c * np.clip(0.68 + 0.42 * a, 0, 1)
    s = slip & c
    # Kinematic and load proxies, not physical Go1 sensor measurements.
    x = np.concatenate([a, np.cos(phase), b, s * 0.7], axis=-1)
    x += rng.normal(0, 0.13, x.shape)
    y = np.stack([c, b, s], -1)
    x = torch.tensor(x, dtype=torch.float32).unfold(1, H, 1)[:, :T].transpose(2, 3)
    y = (
        torch.tensor(y[:, H - 1 :], dtype=torch.float32)
        .unfold(1, K + 1, 1)[:, :T]
        .movedim(-1, 2)
    )
    return x, y, gap[:, H - 1 : H - 1 + T]


def commands():
    return np.repeat(
        [[0.3, 0], [0.9, 0.5], [0.55, -0.4], [0.15, 0.25], [0.75, -0.55], [0.45, 0]],
        100,
        axis=0,
    )


def rollout(scores, truth, delay):
    # [episode, T, 4] in FL FR RL RR order. Two independently driven sides.
    n = len(scores)
    w = scores.reshape(n, T, 2, 2)
    w = (w / np.maximum(0.12, w.sum(2, keepdims=True))).reshape(n, T, 4)
    traction = truth[..., 0] * truth[..., 1] * (1 - 0.8 * truth[..., 2])
    v = np.zeros(n)
    yaw = np.zeros(n)
    trace = np.zeros((n, T, 3))
    policy = np.zeros((n, T, 4))
    for t, (vc, wc) in enumerate(commands()):
        F = 12 * (9 * (vc - v) + 0.65 * v)
        M = 0.8 * (9 * (wc - yaw) + 0.65 * yaw)
        side = np.column_stack([F - M / 0.15, F + M / 0.15]) * 0.5
        policy[:, t] = np.clip(np.tile(side, (1, 2)) * w[:, t], -31, 31)
        u = policy[:, max(0, t - delay)] if t >= delay else np.zeros((n, 4))
        f = u * traction[:, t]
        v = v + 0.01 * (f.sum(1) / 12 - 0.65 * v)
        yaw = yaw + 0.01 * ((f[:, 1::2] - f[:, ::2]).sum(1) * 0.15 / 0.8 - 0.65 * yaw)
        reward = (
            np.exp(-4 * (v - vc) ** 2)
            + 0.5 * np.exp(-4 * (yaw - wc) ** 2)
            - 0.02 * (u**2).sum(1) / 31**2
        )
        trace[:, t] = np.stack([v, yaw, reward], -1)
    return trace


def metrics(z):
    e = z[:, :, :2] - commands()
    return np.column_stack([np.sqrt((e**2).mean(1)), z[:, :, 2].mean(1)])


def run(seed, mode, steps, out):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y, _ = gait(seed + 100, 48)
    x = x.flatten(0, 1)
    y = y.flatten(0, 1)
    test, lab, gap = gait(8731, 12)
    now = lab[:, :, 0].numpy()
    model = EventModel(16)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    curves = []
    episodes = []
    scores = []
    traces = []
    events = []
    elapsed = 0.0
    for it in range(steps + 1):
        if it:
            start = time.perf_counter()
            idx = torch.randint(len(x), (128,))
            logits = model(x[idx])
            loss = event_loss(logits, y[idx], current_only=mode == "Current")
            opt.zero_grad()
            loss.backward()
            opt.step()
            elapsed += time.perf_counter() - start
        if it % 40 and it != steps:
            continue
        with torch.no_grad():
            p = torch.cat(
                [model(z).sigmoid() for z in test.flatten(0, 1).split(1024)]
            ).reshape_as(lab)
            g = reliability(p).numpy()
        z = rollout(g[:, :, 5], now, 5)
        curves.append([it, 128 * it, elapsed, *metrics(z).mean(0)])
    for k in range(1, K + 1):
        actual = lab[:, :, k, :, 0].numpy().astype(bool)
        base = now[..., 0].astype(bool)
        for name, pr in [
            (mode, p[:, :, k, :, 0].numpy()),
            ("Hold", base.astype(float)),
        ]:
            if name == "Hold" and mode == "Current":
                continue
            changed = actual != base
            # Endpoint disagreement at k, which excludes double reversals.
            alarm = (pr >= 0.5) != base
            mask = gap.copy()
            mask[:, 1:] |= gap[:, :-1]
            disturbed = np.zeros_like(mask)
            for j in range(k + 1):
                disturbed[:, : T - j] |= mask[:, j:]
            for subset, m in [
                ("all", np.ones_like(mask)),
                ("gap", disturbed),
                ("regular", ~disturbed),
            ]:
                hits = (m & changed & alarm).sum()
                scores.append(
                    [
                        name,
                        k,
                        subset,
                        int((m & changed).sum()),
                        int((m & alarm).sum()),
                        int(hits),
                        hits / max(1, (m & changed).sum()),
                        2 * hits / max(1, (m & changed).sum() + (m & alarm).sum()),
                        ((pr[m] - actual[m]) ** 2).mean(),
                        ((pr[m] >= 0.5) == actual[m]).mean(),
                    ]
                )
    options = [(mode, 5, g[:, :, 5])]
    if mode == "Forecast":
        options += [("Readout", k, g[:, :, k]) for k in range(K + 1)]
        options += [
            ("Contact", 5, p[:, :, 5, :, 0].numpy()),
            ("NoSlip", 5, p[:, :, 5, :, 0].numpy() * p[:, :, 5, :, 1].numpy()),
            ("Hold", 0, now[..., 0]),
            ("Uniform", 0, np.ones_like(g[:, :, 0])),
        ]
        for t in range(T):
            events.append([t, *now[0, t, 0], *p[0, t, :, 0, 0].tolist(), g[0, t, 5, 0]])
    for d in [0, 1, 3, 5, 8]:
        opts = options.copy()
        if mode == "Forecast":
            # Privileged comparator knows realised force attenuation at actuation.
            idx = np.minimum(np.arange(T) + d, T - 1)
            a = now[:, idx]
            opts.append(("Preview", d, a[..., 0] * a[..., 1] * (1 - 0.8 * a[..., 2])))
        for name, k, weights in opts:
            z = rollout(weights, now, d)
            for i, row in enumerate(metrics(z)):
                episodes.append([name, k, d, i, *row])
            if d == 5 and name in ["Forecast", "Current", "Uniform", "Preview"]:
                for t, row in enumerate(z[0]):
                    traces.append([name, t, *commands()[t], *row])
    stem = out / f"{mode}_{seed}"
    stem.mkdir(exist_ok=True, parents=True)
    for name, rows, cols in [
        ("learning", curves, "update windows train_s vx yaw reward"),
        ("episodes", episodes, "method k delay episode vx yaw reward"),
        (
            "prediction",
            scores,
            "method k subset changes alarms hits recall f1 brier accuracy",
        ),
        ("traces", traces, "method tick vx_cmd yaw_cmd vx yaw reward"),
        ("events", events, "tick contact load slip p0 p1 p2 p3 p4 p5 gate"),
    ]:
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=cols.split())
        if "method" not in df:
            df["method"] = mode
        df["seed"] = seed
        df.to_csv(stem / (name + ".csv"), index=False, float_format="%.8g")
    torch.save(model.state_dict(), stem / "model.pt")
    print(seed, mode, curves[-1], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs/bench"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()
    for seed in args.seeds:
        for mode in ["Current", "Forecast"]:
            run(seed, mode, args.steps, args.out)
