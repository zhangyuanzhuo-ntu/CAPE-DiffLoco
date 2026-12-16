"""Shared event interface for the diagnostic and the 12-joint research policy."""

import torch
from torch import nn
from torch.nn import functional as F


class EventModel(nn.Module):
    def __init__(self, obs_dim, hidden=32, K=5, H=10):
        super().__init__()
        self.H, self.K = H, K
        self.gru = nn.GRU(obs_dim, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, 12 * (K + 1))

    def forward(self, history):
        if history.size(1) != self.H:
            raise ValueError("Expected exactly H observations")
        h = self.gru(history)[1][-1]
        return self.readout(h).reshape(len(h), self.K + 1, 4, 3)


def event_loss(logits, labels, mask=None, current_only=False):
    # channels: contact, load fraction, slip-on-contact indicator
    if current_only:
        labels = labels[:, :1].expand_as(labels)
    loss = F.binary_cross_entropy_with_logits(logits, labels.detach(), reduction="none")
    if mask is None:
        return loss.mean()
    m = mask[..., None, None].expand_as(loss)
    return (loss * m).sum() / m.sum().clamp_min(1)


def reliability(p):
    c, b, s = p.unbind(-1)
    return c * b * (1 - s)


def force_labels(normal, tangent, weight):
    """normal [N,4] in N, tangential speed in m/s, weight in N."""
    c = (normal > 5.0).to(normal)
    return torch.stack(
        (c, (normal / (weight / 2)).clamp(0, 1), c * (tangent > 0.2)), -1
    )
