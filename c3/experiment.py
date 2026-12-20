"""Local rules with no access to condition, boundary flags, target, or future feedback."""

import torch
from torch.nn import functional as F
from stream import C, METRICS, pool_rows, draw, batch_data, samples, evalkey
from torch import nn
from memory import Network


class Local(nn.Module):
    def __init__(self, name, seed):
        super().__init__()
        self.name = name
        if name == "dual":
            self.net = Network(seed)
        elif not name.startswith("K"):
            self.gates = Network(seed).gates
            self.rate = nn.Parameter(torch.tensor(1.0986123))

            def gate(n):
                layer = nn.Sequential(nn.Linear(n, 16), nn.Tanh(), nn.Linear(16, 1))
                nn.init.constant_(layer[-1].bias, 2.0)
                return layer

            if name in ("read", "both", "no_trace"):
                self.reader = gate(5)
            if name in ("erase", "both"):
                self.retain = gate(5)

    def update(self, state, tpl, x, idx, sim, z):
        if self.name == "dual":
            return self.net(tpl, state, x, z)[0]
        index = idx[:, 0, None, None].expand(-1, 1, 3)
        s, f, e = state.gather(1, index).squeeze(1).unbind(-1)
        if self.name.startswith("K"):
            decay = 0.0
            count = torch.where(s * z < 0, e + 1, 0.0)
            commit = (s == 0) | (count >= int(self.name[1:]))
            ns = torch.where(commit, z, s)
            nf = z - ns
            ne = count * (~commit)
        else:
            decay = self.rate.sigmoid()
            f = f * decay
            v = sim[:, 0]
            gap = v - sim[:, 1]
            one = torch.ones_like(s)
            features = torch.stack([z * s, z * f, z * e, s.abs(), v, gap, one, one], -1)
            alpha, beta, gamma = self.gates(features).sigmoid().unbind(-1)
            ns = s + alpha * (z - s)
            nf = f + beta * (z - ns - f)
            if hasattr(self, "retain"):
                # Keep/erase the old evidence independently of the new write strength.
                ctx = torch.stack([z * s, z * f, z * e, e.abs(), gap], -1)
                e = e * self.retain(ctx).squeeze(-1).sigmoid()
            ne = e + gamma * (z - e)
            if self.name == "no_trace":
                ne = torch.zeros_like(e)
        a, c, d = state.unbind(-1)
        st = torch.stack([a, c * decay, d], -1)
        return st.scatter(1, index, torch.stack([ns, nf, ne], 1)[:, None])

    def read(self, state, tpl, q, idx, sim):
        if self.name == "dual":
            return (
                self.net.read(
                    tpl.repeat_interleave(16, 0), state.repeat_interleave(16, 0), q.reshape(-1, 32)
                )
                .score()
                .reshape(-1, 16)
            )
        s, f, e = state.gather(1, idx[:, :, :1].expand(-1, -1, 3)).unbind(-1)
        if hasattr(self, "reader"):
            features = torch.stack([s.abs(), f.abs(), s * f, s * e, f * e], -1)
            f = f * self.reader(features).squeeze(-1).sigmoid()
        return s + f

    def forward(self, h, sim, idx, v, z, pre):
        # Probe instants are chosen outside the update rule. No read can mutate state.
        tpl = h[:, :8]
        state = h.new_zeros((len(h), 8, 3))
        out = []
        for i in range(z.shape[1]):
            state = self.update(state, tpl, h[:, i], idx[:, i], v[:, i], z[:, i])
            if i + 1 in (pre, pre + 1, pre + 2, z.shape[1]):
                out.append(self.read(state, tpl, h[:, -16:], idx[:, -16:], v[:, -16:]))
        return torch.stack(out, 1)


class Sequence(nn.Module):
    def __init__(self, name, seed):
        super().__init__()
        self.name = name
        if name == "lstm":
            self.rnn = nn.LSTM(41, 128, batch_first=True)
            self.head = nn.Sequential(nn.Linear(168, 128), nn.GELU(), nn.Linear(128, 1))
        else:
            self.emb = nn.Linear(41, 128)
            self.pos = nn.Parameter(0.02 * torch.randn(64, 128))
            self.layers = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        128,
                        4,
                        256,
                        dropout=0.0,
                        batch_first=True,
                        norm_first=True,
                        activation="gelu",
                    )
                    for _ in range(2)
                ]
            )
            self.head = nn.Linear(128, 1)

    def forward(self, h, sim, idx, v, z, pre):
        n = z.shape[1]
        cuts = [pre, pre + 1, pre + 2, n]
        x = torch.cat([h, sim], -1)
        obs = torch.cat([x[:, :n], z[..., None]], -1)
        q = x[:, n:]
        if self.name == "lstm":
            hid = self.rnn(obs)[0][:, [j - 1 for j in cuts]]
            return self.head(
                torch.cat(
                    [hid[:, :, None].expand(-1, -1, 16, -1), q[:, None].expand(-1, 4, -1, -1)], -1
                )
            ).squeeze(-1)
        a = torch.cat([self.emb(obs) + self.pos[:n], self.emb(F.pad(q, (0, 1))).repeat(1, 4, 1)], 1)
        mask = torch.ones(n + 64, n + 64, dtype=torch.bool, device=x.device)
        mask[:n, :n] = mask[:n, :n].triu(1)
        for i, cut in enumerate(cuts):
            mask[n + 16 * i : n + 16 * (i + 1), :cut] = False
        for layer in self.layers:
            a = layer(a, src_mask=mask, is_causal=False)
        return self.head(a[:, n:]).reshape(-1, 4, 16)


def make(name, seed, device):
    torch.manual_seed(seed)
    seq = name in ("lstm", "transformer")
    model = (Sequence if seq else Local)(name, seed).to(device)
    opt = (
        None
        if name.startswith("K")
        else torch.optim.AdamW(
            model.parameters(), lr=C["sequence_lr" if seq else "lr"], weight_decay=0.01
        )
    )
    return model, opt


def run_pair(model, b):
    # Build two real histories per branch, with no masked placeholder for skipped events.
    def branch(z, cut):
        def truncate(x):
            return torch.cat([x[:, :cut], x[:, b.end :]], 1) if cut < b.end else x

        def both(x):
            x = truncate(x)
            return torch.cat([x, x])

        zz = torch.cat([truncate(z), truncate(b.null)])
        return model(both(b.h), both(b.sim), both(b.rank), both(b.vals), zz, b.pre).chunk(2)

    short, base_s = branch(b.alt, b.cut)
    long, base_l = branch(b.z, b.end)
    combine = lambda a, c: torch.cat([a, c[:, 3:]], 1)
    return combine(short, long), combine(base_s, base_l)


def loss(b, pair):
    rev, null = pair
    old = b.y[b.r, b.t, None]
    goals = old * old.new_tensor([1, -1, -1, 1, -1])
    stable = (torch.arange(8, device=old.device) != b.t[:, None])[:, None]
    main = F.softplus(-3 * rev[b.r, :, b.t] * goals).mean()
    keep = (F.softplus(-3 * rev[:, 3:, :8] * b.y[:, None, :8]) * stable).sum() / (14 * len(old))
    preserve = F.softplus(-3 * null[:, 1:, :8] * b.y[:, None, :8]).mean()
    return (2 * main + keep + preserve) / 4


def metrics(b, pair):
    changed, null = pair
    pos = b.y[:, None] > 0
    ok = (changed >= 0) == pos
    same = (null >= 0) == pos
    target = ok[b.r, :, b.t] == torch.tensor([1, 0, 0, 1, 0], device=b.t.device, dtype=torch.bool)
    other = (torch.arange(8, device=b.t.device) != b.t[:, None])[:, None]
    harm = (same[:, 3:, :8] & ~ok[:, 3:, :8] & other).any((1, 2))
    intact = same[b.r, :, b.t]
    return torch.stack(
        [
            target.all(1) & ~harm,
            *target.unbind(1),
            harm,
            ~intact[:, 3:].all(1),
            target[:, 3:].all(1),
            b.hit,
            ok[:, 0, :8].float().mean(1),
            ok[:, 0, 8:].float().mean(1),
            ~intact[:, 1],
        ],
        1,
    )


def optimize(model, opt, b):
    opt.zero_grad(set_to_none=True)
    cost = loss(b, run_pair(model, b))
    cost.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C["clip"])
    if not torch.isfinite(norm + cost.detach()).item():
        raise FloatingPointError("nonfinite update")
    opt.step()
    return cost.item()
