"""A manager-environment bridge. The task owns joint order, sensors and units."""

import torch


class IsaacQuadrupedAdapter:
    def __init__(self, env, read_state):
        self.env = env
        self.read_state = read_state

    @torch.no_grad()
    def _frame(self, obs):
        frame = self.read_state(self.env.unwrapped, obs)
        n = frame["obs"].shape[0]
        shapes = {
            "obs": (45,),
            "state": (12,),
            "jac": (4, 3, 3),
            "arms": (4, 3),
            "qnom": (4, 3),
            "labels": (4, 3),
            "cmd": (3,),
        }
        for k, shape in shapes.items():
            if frame[k].shape != (n, *shape) or not torch.isfinite(frame[k]).all():
                raise ValueError(f"{k}: expected finite [N,{shape}]")
        return {k: frame[k].detach().clone() for k in shapes}

    def reset(self):
        obs, _ = self.env.reset()
        return self._frame(obs)

    def step(self, action):
        obs, reward, terminal, timeout, info = self.env.step(action.detach())
        return (
            self._frame(obs),
            reward.detach().reshape(-1),
            (terminal | timeout).reshape(-1).bool(),
            info,
        )

    def close(self):
        self.env.close()
