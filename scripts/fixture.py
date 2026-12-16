"""Deterministic API/gradient fixture, with no robot or terrain fidelity."""

import torch
from cape_diffloco.envs.isaac_adapter import IsaacQuadrupedAdapter


class Task:
    def __init__(self):
        self.unwrapped = self
        self.action = torch.zeros(4, 12)
        self.i = 0

    def reset(self):
        return self.action, {}

    def step(self, u):
        self.i += 1
        self.action = u
        return (
            u,
            -u.square().mean(1),
            torch.zeros(4, dtype=torch.bool),
            torch.arange(4) == (self.i % 9),
            {},
        )

    def close(self):
        pass


def frame(env, u):
    o = torch.zeros(4, 45)
    o[:, -12:] = u
    o[:, 30] = 0.4
    x = torch.zeros(4, 12)
    x[:, 3] = 0.05 * u.mean(1)
    return dict(
        obs=o,
        state=x,
        jac=0.2 * torch.eye(3).repeat(4, 4, 1, 1),
        arms=torch.tensor(
            [
                [0.2, 0.15, -0.25],
                [0.2, -0.15, -0.25],
                [-0.2, 0.15, -0.25],
                [-0.2, -0.15, -0.25],
            ]
        ).repeat(4, 1, 1),
        qnom=torch.zeros(4, 4, 3),
        labels=torch.tensor([1.0, 0.8, 0.0]).repeat(4, 4, 1),
        cmd=o[:, 30:33],
    )


def make(cfg):
    return IsaacQuadrupedAdapter(Task(), frame)
