import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch, pytest
from cape_diffloco.control import Controller, segment, clipped, targets
from cape_diffloco.events import force_labels, event_loss, reliability
from fixture import make
from collect_real_log import convert
from benchmark import rollout, gait
import numpy as np


def test_labels_and_mask():
    y = torch.arange(8).reshape(8, 1, 1, 1).float()
    d = torch.zeros(8, 1, dtype=torch.bool)
    d[2] = True
    out, m = targets(y, d)
    assert out[0, 0, 2].item() == 2 and m[0, 0].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert m[-1, 0].sum() == 1
    assert force_labels(torch.tensor([[6.0, 4.0]]), torch.ones(1, 2), 100)[
        0, :, 2
    ].tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    "mode",
    [
        "forecast",
        "current",
        "actor_only",
        "gate_only",
        "fixed",
        "history",
        "successor",
        "ppo",
    ],
)
def test_paths(mode):
    torch.manual_seed(12)
    env = make({})
    frame = env.reset()
    h = frame["obs"][:, None].repeat(1, 10, 1)
    net = Controller(mode)
    frame, h, cost, aux, batch, r = segment(net, env, frame, h, 8)
    grad = torch.autograd.grad(
        cost, net.events.readout.weight, allow_unused=True, retain_graph=True
    )[0]
    if mode in ("fixed", "ppo"):
        assert grad is None or not grad.any()
    else:
        assert grad.abs().sum() > 0
    (clipped(net, batch) + cost + 0.2 * aux).backward()
    assert all(
        torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
    )


def test_independent_outcomes():
    df = convert(
        [
            dict(scenario="a", trial_id=i, method="b", outcome=v, source="fixture")
            for i, v in enumerate(
                ["success", "fall", "exit", "timeout", "intervention"]
            )
        ]
    )
    assert df.fall.sum() == 1 and df.success.sum() == 1


def test_delay_and_labels():
    x, y, gap = gait(42, 2)
    assert torch.equal(y[:, :-1, 1], y[:, 1:, 0])
    z = rollout(np.ones((2, 600, 4)), y[:, :, 0].numpy(), 5)
    assert not z[:, :5, :2].any() and z[:, 5:, :2].any()
