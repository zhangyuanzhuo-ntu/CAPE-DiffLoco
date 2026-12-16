"""Train or evaluate on a user-provided vector task with the documented frame contract."""

import argparse, csv, importlib, time
from pathlib import Path
import torch
from cape_diffloco.control import Controller, segment, clipped
from cape_diffloco.utils.config import load_config


def main(evaluate=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_cape_go1.yaml")
    ap.add_argument(
        "--factory",
        required=True,
        help="module:function returning the initialized task adapter",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=evaluate)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["seed"] = a.seed
    mode = a.mode or cfg.get("baseline", "forecast")
    torch.manual_seed(a.seed)
    mod, fn = a.factory.split(":")
    env = getattr(importlib.import_module(mod), fn)(cfg)
    try:
        frame = env.reset()
        h = frame["obs"][:, None, :].repeat(1, 10, 1)
        n = len(h)
        net = Controller(mode).to(h.device)
        if a.checkpoint:
            ck = torch.load(a.checkpoint, weights_only=True, map_location=h.device)
            if ck["mode"] != mode:
                raise ValueError("checkpoint mode mismatch")
            net.load_state_dict(ck["weights"])
        a.out.mkdir(exist_ok=True, parents=True)
        if evaluate:
            with torch.no_grad(), (a.out / "trace.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    "tick env episode done reward vx vy yaw cx cy cyaw".split()
                )
                ep = torch.zeros(n, device=h.device)
                for t in range(a.iterations or 1000):
                    cmd = frame["cmd"]
                    frame, r, d, _ = env.step(net(h)[0])
                    for i, row in enumerate(
                        torch.cat(
                            [
                                ep[:, None],
                                d[:, None],
                                r[:, None],
                                frame["state"][:, [3, 4, 11]],
                                cmd,
                            ],
                            1,
                        ).tolist()
                    ):
                        writer.writerow([t, i, *row])
                    ep += d
                    h = torch.where(
                        d[:, None, None],
                        frame["obs"][:, None, :].expand_as(h),
                        torch.cat([h[:, 1:], frame["obs"][:, None]], 1),
                    )
            return
        t = cfg["training"]
        opt = torch.optim.Adam(net.parameters(), lr=t["lr"])
        start = time.perf_counter()
        with (a.out / "train.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "mode seed update transitions seconds task_reward local_cost aux grad_norm".split()
            )
            for it in range(1, (a.iterations or t["iterations"]) + 1):
                frame, h, cost, aux, batch, rew = segment(
                    net, env, frame, h, t["horizon"], t["alpha"]
                )
                for epoch in range(4):
                    loss = clipped(net, batch)
                    if epoch == 0:
                        loss = loss + cost + 0.2 * aux
                    opt.zero_grad()
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(
                        net.parameters(), 1.0, error_if_nonfinite=True
                    )
                    opt.step()
                vals = [v.detach().item() for v in (rew, cost, aux, norm)]
                w.writerow(
                    [
                        mode,
                        a.seed,
                        it,
                        it * n * t["horizon"],
                        time.perf_counter() - start,
                        *vals,
                    ]
                )
                f.flush()
                if it % t["save_every"] == 0:
                    torch.save(
                        dict(
                            weights=net.state_dict(),
                            mode=mode,
                            iteration=it,
                            config=cfg,
                        ),
                        a.out / f"{it}.pt",
                    )
            torch.save(
                dict(weights=net.state_dict(), mode=mode, iteration=it, config=cfg),
                a.out / "latest.pt",
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
