"""Batched differentiable model. State is [batch,8,3], ordered s, f, e."""

from typing import NamedTuple
import math
import torch
from torch import nn
from torch.nn.functional import normalize


class Route(NamedTuple):
    idx: torch.Tensor
    similarity: torch.Tensor
    gap: torch.Tensor
    p: torch.Tensor
    q: torch.Tensor
    local: torch.Tensor

    def score(self, slow=False):
        s, f, _ = self.local.unbind(-1)
        return ((s if slow else s + f) * self.p).sum(-1)


class Network(nn.Module):
    def __init__(self, seed):
        super().__init__()
        # Do not change global RNG or consume a minibatch generator.
        with torch.random.fork_rng(devices=[]):
            g = torch.Generator(device="cpu").manual_seed(seed)

            def mlp(inputs, outputs):
                net = nn.Sequential(
                    nn.Linear(inputs, 16, device="cpu", dtype=torch.float32),
                    nn.Tanh(),
                    nn.Linear(16, outputs, device="cpu", dtype=torch.float32),
                )
                for layer in (net[0], net[2]):
                    nn.init.xavier_uniform_(layer.weight, generator=g)
                    nn.init.zeros_(layer.bias)
                return net

            self.route = mlp(4, 2)
            self.gates = mlp(8, 3)

    def export(self):
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def initial(self, batch):
        return self.route[0].weight.new_zeros((batch, 8, 3))

    def read(self, templates, state, x, *, trial=False):
        if (
            templates.ndim != 3
            or not 1 <= templates.shape[1] <= 8
            or templates.shape[2] != 32
            or x.shape != (len(templates), 32)
            or state.shape != (len(templates), 8, 3)
        ):
            raise ValueError("Invalid batch, use [B,K,32], [B,8,3], [B,32]")
        cos = (normalize(templates, dim=2, eps=1e-10) * normalize(x, dim=1, eps=1e-10)[:, None]).sum(-1)
        idx = torch.argsort(cos, dim=1, descending=True, stable=True)[:, :2]
        v = cos.gather(1, idx)
        gap = v - v.flip(1)
        local = state.gather(1, idx[..., None].expand(-1, -1, 3))
        s, f, e = local.unbind(-1)
        logits = self.route(torch.stack((v, gap, s.abs(), e.abs()), dim=-1))
        p, q = logits.softmax(dim=1).unbind(-1)
        if trial:
            local = torch.stack((s, f * math.exp(-1 / 24), e), dim=-1)
        return Route(idx, v, gap, p, q, local)

    def forward(self, templates, state, x, z):
        """One trial. z = signed action times reward, never a feature of the read."""
        d = self.read(templates, state, x, trial=True)
        if z.shape != (len(x),):
            raise ValueError("One feedback product per batch member")
        z = z[:, None].to(dtype=state.dtype)
        s, f, e = d.local.unbind(-1)
        features = torch.stack((z * s, z * f, z * e, s.abs(), d.similarity, d.gap, d.p, d.q), -1)
        g = self.gates(features).sigmoid()
        slow, fast, evidence = (g * d.q[..., None]).unbind(-1)
        new_s = s + slow * (z - s)
        new_f = f + fast * (z - new_s - f)
        new_e = e + evidence * (z - e)
        updates = torch.stack((new_s, new_f, new_e), -1)
        old_s, old_f, old_e = state.unbind(-1)
        decayed = torch.stack((old_s, old_f * math.exp(-1 / 24), old_e), dim=-1)
        after = decayed.scatter(1, d.idx[..., None].expand(-1, -1, 3), updates)
        return after, d, g
