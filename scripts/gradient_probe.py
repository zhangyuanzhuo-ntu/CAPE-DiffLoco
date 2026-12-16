"""Compare PD/SRB velocity Jacobians with finite differences on a local toy plant."""

import torch, pandas as pd
from pathlib import Path
from cape_diffloco.control import Controller
from cape_diffloco.modules.alignment import fixed_state_alignment


def run():
    torch.manual_seed(71)
    net = Controller().double()
    n = 256
    q = torch.randn(n, 45, dtype=torch.double) * 0.05
    jac = 0.2 * torch.eye(3, dtype=torch.double).repeat(
        n, 4, 1, 1
    ) + 0.02 * torch.randn(n, 4, 3, 3, dtype=torch.double)
    frame = dict(
        obs=q,
        qnom=q[:, 6:18].reshape(n, 4, 3),
        jac=jac,
        arms=torch.randn(n, 4, 3, dtype=torch.double) * 0.15,
    )
    x = torch.zeros(n, 12, dtype=torch.double)
    a = torch.zeros(n, 12, dtype=torch.double, requires_grad=True)
    true = torch.tensor([1.0, 0.0, 0.0, 1.0], dtype=torch.double).repeat(n, 1)

    def step(u, g):
        return net.step_model(x, frame, u, g)[0][:, [3, 4, 11]]

    basis = torch.eye(12, dtype=a.dtype)
    eps = 1.0e-5
    fd = torch.stack(
        [
            (step(a.detach() + eps * b, true) - step(a.detach() - eps * b, true))
            / (2 * eps)
            for b in basis
        ],
        -1,
    ).flatten(1)
    rows = []
    for name, gate in [
        ("correct", true),
        ("uniform", torch.ones_like(true)),
        ("inverted", 1 - true),
    ]:
        pred = step(a, gate)
        aligned = fixed_state_alignment(step(a, true), pred, 0.9)
        assert torch.allclose(aligned, step(a, true))
        grad = torch.stack(
            [
                torch.autograd.grad(v.sum(), a, retain_graph=True)[0]
                for v in aligned.unbind(1)
            ],
            1,
        ).flatten(1)
        cos = torch.nn.functional.cosine_similarity(fd, grad, dim=1)
        rel = (grad - fd).norm(dim=1) / fd.norm(dim=1)
        rows.extend(
            [[name, i, c.item(), e.item()] for i, (c, e) in enumerate(zip(cos, rel))]
        )
    return pd.DataFrame(rows, columns=["gate", "case", "cosine", "relative_error"])


if __name__ == "__main__":
    df = run()
    print(df.groupby("gate").mean())
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/gradient.csv", index=False)
