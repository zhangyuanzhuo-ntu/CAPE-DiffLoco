"""Twelve-joint policy and short-horizon loss on a manager-environment bridge."""

import torch
from torch import nn
from .events import EventModel, event_loss, reliability
from .modules.policy import MLPPolicy
from .modules.alignment import fixed_state_alignment
from .dynamics import PDForceMapper, SRBStep


class Controller(nn.Module):
    def __init__(self, mode="forecast", hidden=64):
        super().__init__()
        if mode not in (
            "forecast",
            "current",
            "history",
            "actor_only",
            "gate_only",
            "fixed",
            "successor",
            "ppo",
        ):
            raise ValueError(mode)
        self.mode = mode
        self.events = EventModel(45, hidden)
        self.embed = nn.Sequential(nn.Linear(72, 16), nn.Tanh())
        self.actor = MLPPolicy(45, 12, 16, hidden)
        self.value = nn.Sequential(
            nn.Linear(45, hidden), nn.ELU(), nn.Linear(hidden, 1)
        )
        self.mapper = PDForceMapper()
        self.dynamics = SRBStep()

    def forward(self, h):
        logits = self.events(h)
        prob = logits.sigmoid()
        z = self.embed(prob.flatten(1))
        if self.mode in ("gate_only", "fixed", "ppo"):
            z = torch.zeros_like(z)
        action = self.actor(h[:, -1], z)
        gate = reliability(prob[:, 1])
        if self.mode in ("actor_only", "history", "fixed", "successor", "ppo"):
            gate = torch.ones_like(gate)
        return action, logits, gate

    def step_model(self, x, frame, a, gate):
        o = frame["obs"]
        q = o[:, 6:18].reshape(-1, 4, 3)
        dq = o[:, 18:30].reshape(-1, 4, 3)
        target = frame["qnom"] + 0.25 * a.reshape(-1, 4, 3)
        # J maps dq to foot velocity. External ground force balances motor torque.
        tau, f = self.mapper(target, q, dq, frame["jac"], gate)
        return self.dynamics(x, -f, frame["arms"]), tau


def targets(labels, dones, k=5):
    # [T,N,...]. A reset following sample t invalidates all targets beyond t.
    valid = torch.ones_like(dones, dtype=torch.bool)
    out = [labels]
    masks = [valid]
    for _ in range(k):
        valid = torch.cat([valid[1:], torch.zeros_like(valid[:1])]) & ~dones
        out.append(torch.cat([out[-1][1:], torch.zeros_like(labels[:1])]))
        masks.append(valid)
    return torch.stack(out, 2), torch.stack(masks, 2)


def segment(net, env, frame, h, steps=24, alpha=0.9):
    x = frame["state"]
    rows = []
    for _ in range(steps):
        a, l, g = net(h)
        noise = torch.randn_like(a) * 0.15
        sample = a + noise
        u = sample.clamp(-1, 1)
        nx, tau = net.step_model(x, frame, u, g)
        nxt, r, done, _ = env.step(u.detach())
        x = fixed_state_alignment(nxt["state"], nx, alpha)
        err = x[:, [3, 4, 11]] - frame["cmd"]
        cost = (
            err[:, :2].square().sum(1)
            + 0.5 * err[:, 2].square()
            + 0.02 * u.square().mean(1)
            + 0.0001 * tau.square().mean((1, 2))
        )
        if net.mode == "ppo":
            cost = cost * 0
        rows.append(
            (
                h,
                l,
                frame["labels"],
                done,
                cost * (~done),
                sample.detach(),
                r,
                a.detach(),
            )
        )
        x = torch.where(done[:, None], nxt["state"], x)
        h = torch.where(
            done[:, None, None],
            nxt["obs"][:, None, :].expand_as(h),
            torch.cat([h[:, 1:], nxt["obs"][:, None]], 1),
        )
        frame = nxt
    hist, logits, y, dones, cost, samples, rewards, means = map(torch.stack, zip(*rows))
    if net.mode == "successor":
        # Equal-width target: normalized next joint positions for each horizon.
        y = torch.sigmoid(hist[:, :, -1, 6:18]).reshape_as(y)
    y, mask = targets(y, dones)
    aux = event_loss(
        logits.flatten(0, 1), y.flatten(0, 1), mask.flatten(0, 1), net.mode == "current"
    )
    if net.mode in ("history", "fixed", "ppo"):
        aux = aux * 0
    with torch.no_grad():
        values = net.value(hist[:, :, -1]).squeeze(-1)
        boot = net.value(frame["obs"]).squeeze(-1)
        adv = torch.zeros_like(rewards)
        last = 0
        for t in reversed(range(steps)):
            m = (~dones[t]).float()
            delta = rewards[t] + 0.99 * m * boot - values[t]
            last = delta + 0.99 * 0.95 * m * last
            adv[t] = last
            boot = values[t]
    batch = (
        hist.flatten(0, 1),
        samples.flatten(0, 1),
        means.flatten(0, 1),
        adv.flatten(),
        (adv + values).flatten(),
    )
    return frame, h, cost.mean(), aux, batch, rewards.mean()


def clipped(net, batch):
    h, sample, old, adv, ret = batch
    mean = net(h)[0]
    ratio = (
        (((sample - old).square() - (sample - mean).square()).sum(1) / (0.15**2 * 2))
        .clamp(-20, 20)
        .exp()
    )
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
    return policy + 0.5 * (net.value(h[:, -1]).squeeze(-1) - ret).square().mean()
