"""C2. The evaluator holds truth tables. The model sees only vectors and completed feedback products."""

from pathlib import Path
import json
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from memory import Network

ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / "protocol.json").read_text())
DATA = ROOT / "data"


def data(name, device):
    if name in ("fly", "noise"):
        name = "parity"
    return torch.as_tensor(
        np.load(DATA / (name + ".npy"), allow_pickle=False), dtype=torch.long, device=device
    )


@lru_cache(None)
def truth(device):
    return torch.as_tensor(np.load(DATA / "truth.npy", allow_pickle=False), device=device)


def episode(rows, g, fly=None, *, audit=False, noise_rate=None):
    b = len(rows)
    device = rows.device

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=g)

    ar = torch.arange(b, device=device)
    target = rows[:, 2]
    cells = rows[:, 4:]
    rid = rows[:, 0] + 256 * rows[:, 1]
    labels = truth(device)[rid[:, None], cells].float() * 2 - 1
    # Template registration order, shuffled repeat, eight exposures, shared delay.
    reg = torch.arange(8, device=device).expand(b, 8)
    other = (rand(b, 8) * 7).long()
    other = other + (other >= target[:, None]).long()
    order = torch.cat([reg, rand(b, 8).argsort(1), target[:, None].expand(b, 8), other], 1)
    old = labels.gather(1, order)
    noise = torch.where(rand(b, 32) < (C["noise"] if noise_rate is None else noise_rate), -1.0, 1.0)
    null = old * noise
    rev = null.clone()
    rev[:, 16:24].neg_()
    # Each bit specifies equality of a pair. No rule ID or bit is passed to the network.
    attrs = torch.cat([cells.gather(1, order), cells], 1)
    eq = ((attrs[..., None] >> torch.arange(8, device=device)) & 1).bool()
    a = (rand(b, 48, 8) * 8).long()
    alt = (a + 1 + (rand(b, 48, 8) * 7).long()) % 8
    tokens = torch.stack([a, torch.where(eq, a, alt)], -1).flatten(-2)
    tokens[:, 32:] += 8
    sampled = F.normalize(torch.randn((b, 16, 32), device=device, generator=g), dim=-1)
    code = sampled if fly is None else fly[rand(b, len(fly)).argsort(1)[:, :16]]
    x = code[ar[:, None, None], tokens]
    if audit:
        return order[:, :16], null[:, :16], labels
    return x, rev, null, labels, target


class Encoder(nn.Module):
    def __init__(self, flat):
        super().__init__()
        self.flat = flat
        if not flat:
            self.item = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        self.out = nn.Sequential(
            nn.Linear(512 if flat else 768, 128), nn.GELU(), nn.Linear(128, 32), nn.LayerNorm(32)
        )

    def forward(self, x):
        if self.flat:
            h = x.flatten(2)
        else:
            v = self.item(x)
            a, b = v[:, :, 0::2], v[:, :, 1::2]
            h = torch.cat([a, b, a * b], -1).flatten(2)
        return F.normalize(self.out(h), dim=-1, eps=1e-8)


class Agent(nn.Module):
    def __init__(self, name, seed):
        super().__init__()
        self.kind = name.split("_")[1]
        self.encoder = Encoder(name.startswith("flat"))
        k = self.kind
        if k == "m1":
            self.mem = Network(seed)
        elif k in ("gru", "lstm"):
            self.rnn = (nn.GRU if k == "gru" else nn.LSTM)(41, 128, batch_first=True)
            self.head = nn.Sequential(nn.Linear(168, 128), nn.GELU(), nn.Linear(128, 1))
        elif k == "transformer":
            self.emb = nn.Linear(41, 128)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(
                    128, 4, 256, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
                )
                for _ in range(2)
            )
            self.head = nn.Linear(128, 1)
            # Independent queries after each of five checkpoints. No query is a key.
            self.pos = nn.Parameter(0.02 * torch.randn(32, 128))
            mask = torch.zeros(120, 120, dtype=torch.bool)
            mask[:32, :32] = torch.ones(32, 32, dtype=torch.bool).tril()
            mask[32:40, :18] = True
            mask[32:40, 32:40] = torch.ones(8, 8, dtype=torch.bool).tril()
            for i, stop in enumerate([16, 17, 18, 40, 32]):
                q = slice(40 + 16 * i, 56 + 16 * i)
                mask[q, :stop] = True
                if stop == 40:
                    mask[q, 18:32] = False
            self.register_buffer("blocked", ~mask)
        elif k != "vote":
            raise ValueError(k)

    def forward(self, x, z):
        h = self.encoder(x)
        t = h[:, :8]
        query = h[:, 32:]
        b = len(x)
        if self.kind == "m1":
            # Functionally branch from the same prefix, batch both delay paths.
            def read(s):
                return (
                    self.mem.read(
                        t.repeat_interleave(16, 0), s.repeat_interleave(16, 0), query.reshape(-1, 32)
                    )
                    .score()
                    .view(b, 16)
                )

            s = self.mem.initial(b)
            out = []
            for j in range(24):
                s = self.mem(t, s, h[:, j], z[:, j])[0]
                if j in (15, 16, 17):
                    out.append(read(s))
                if j == 17:
                    short = s
            both = torch.cat([short, s])
            tt = t.repeat(2, 1, 1)
            for j in range(24, 32):
                both = self.mem(tt, both, h[:, j].repeat(2, 1), z[:, j].repeat(2))[0]
            return torch.stack(out + [read(side) for side in both.chunk(2)], 1)
        if self.kind == "vote":
            # Fixed similarity-weighted recency vote. Only the encoder learns.
            def vote(indices):
                sim = query @ h[:, indices].transpose(1, 2)
                age = torch.arange(len(indices), device=x.device, dtype=x.dtype)
                return ((8 * sim + age / 8).softmax(-1) * z[:, None, indices]).sum(-1)

            return torch.stack(
                [
                    vote(idx)
                    for idx in [list(range(i)) for i in (16, 17, 18)]
                    + [list(range(18)) + list(range(24, 32)), list(range(32))]
                ],
                1,
            )
        features = torch.cat([h, h @ t.transpose(1, 2)], -1)
        obs = torch.cat([features[:, :32], z[..., None]], -1)
        q = features[:, 32:]
        if self.kind in ("gru", "lstm"):
            long = self.rnn(obs)[0]
            short = self.rnn(torch.cat([obs[:, :18], obs[:, 24:]], 1))[0]
            hs = torch.stack([long[:, 15], long[:, 16], long[:, 17], short[:, -1], long[:, -1]], 1)
            inp = torch.cat(
                [hs[:, :, None].expand(-1, -1, 16, -1), q[:, None].expand(-1, 5, -1, -1)], -1
            )
            return self.head(inp).squeeze(-1)
        hist = self.emb(torch.cat([obs, obs[:, 24:]], 1))
        # Short-delay positions 18..25, long-delay positions 24..31.
        pos = torch.cat([self.pos[:32], self.pos[18:26]], 0)
        queries = self.emb(F.pad(q, (0, 1))).repeat(1, 5, 1)
        a = torch.cat([hist + pos, queries], 1)
        for layer in self.layers:
            a = layer(a, src_mask=self.blocked, is_causal=False)
        return self.head(a[:, 40:]).reshape(b, 5, 16)


def loss(scores, y, t, *, tail=False, null=None):
    idx = torch.arange(len(t), device=t.device)
    # Tail tests on known cells. Unseen-cell prediction uses only acquisition history.
    old = y[idx, t]
    target = scores[idx, :, t]
    goals = torch.stack([old, -old, -old, old, -old], 1)
    main = F.softplus(-3 * target * goals).mean(1)
    stable = F.softplus(-3 * scores[:, 3:, :8] * y[:, None, :8])
    keep = (stable * (torch.arange(8, device=t.device) != t[:, None])[:, None]).sum((1, 2)) / 14
    unseen = F.softplus(-3 * scores[:, 0, 8:] * y[:, 8:]).mean(1)
    known = F.softplus(-3 * scores[:, 0, :8] * y[:, :8]).mean(1)
    obj = (main + keep + unseen + known) / 4
    if tail:
        return 0.5 * obj.mean() + 0.5 * obj.topk(max(1, len(t) // 4)).values.mean()
    if null is not None:
        # Only during training. Preserve originally correct stable actions.
        stable = (torch.arange(8, device=t.device) != t[:, None])[:, None]
        diff = (3 * scores[:, 3:, :8]).sigmoid() - (3 * null[:, 3:, :8].detach()).sigmoid()
        ok = null[:, 3:, :8].detach() * y[:, None, :8] > 0
        obj = obj + 0.5 * (diff.square() * stable * ok).sum((1, 2)) / 14
    return obj.mean()


METRICS = ["unseen", "known", "fast1", "fast2", "recover", "durable", "harm", "J", "stable", "null"]


def metrics(changed, unchanged, y, t):
    pred = changed >= 0
    correct = pred == (y > 0)[:, None]
    ctrl = (unchanged >= 0) == (y > 0)[:, None]
    r = torch.arange(len(y), device=y.device)
    ok = correct[r, :, t]
    expected = ok == torch.tensor([True, False, False, True, False], device=y.device)
    stable = torch.arange(8, device=y.device) != t[:, None]
    harm = (ctrl[:, 3:, :8] & ~correct[:, 3:, :8] & stable[:, None]).any((1, 2))
    joint = expected.all(1) & ~harm
    return torch.stack(
        [
            correct[:, 0, 8:].float().mean(1),
            correct[:, 0, :8].float().mean(1),
            *expected[:, 1:].unbind(1),
            harm,
            joint,
            (correct[:, 4, :8] & stable).sum(1) / 7,
            ctrl[:, 4, :8].float().mean(1),
        ],
        1,
    )
