"""C3 episode construction. No labels or schedule features are passed to the networks."""

from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
import sys, json, itertools
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))
from curriculum import pool_rows
from prepare import small

DATA = ROOT.parent / "data"
C = json.loads((ROOT / "protocol.json").read_text())
METRICS = C["metrics"]
META = json.loads((DATA / "families.json").read_text())


def make_fixtures():
    # New split streams, never evaluate on C2's actual test rows.
    return {
        name: small(META, "compose" if name == "compose" else "mix", n, k)
        for name, n, k in [
            ("dev", 1024, 183301),
            ("duration", 4096, 183302),
            ("order", 4096, 183303),
            ("compose", 4096, 183304),
        ]
    }


def samples(split, device, smoke):
    if smoke:
        return torch.as_tensor(np.load(DATA / "smoke.npy")[:16], device=device, dtype=torch.long)
    group = {
        "valid": "dev",
        "noisy_duration": "duration",
        "noisy_order": "order",
        "fly": "order",
        "percept": "order",
    }.get(split, split)
    return torch.as_tensor(
        np.load(ROOT / "fixtures" / f"{group}.npy"), device=device, dtype=torch.long
    )


def draw(step, seed, table, batch):
    i = step - 1
    tier = i % 4
    lane = C["seeds"].index(seed) if seed in C["seeds"] else seed % 8
    cap = table.shape[1]
    # Pilot reuses training rows with distinct rendering seeds; validation is separate.
    idx = torch.arange(batch, device=table.device) + i // 4 * batch + lane * (cap // 8)
    idx = (idx * 1000003 + 12347) % cap
    key = seed * 1000000 + i
    return table[tier, idx].long(), key


@lru_cache(None)
def patterns(n, tail):
    # Early two reversals, old evidence then an uninterrupted suffix vs.
    # the same amount of reverse evidence interspersed with old observations.
    assert n >= tail + 5
    a = [1, 1] + [0] * (n - 2 - tail) + [1] * tail
    opts = []
    for chosen in itertools.combinations(range(3, n - 3), tail - 2):
        b = [int(i in (0, 1, n - 2, n - 1) or i in chosen) for i in range(n)]
        if "11111" not in "".join(map(str, b)):
            assert b[:2] == a[:2] and b[-2:] == a[-2:] and sum(b) == sum(a) and b[-3] == 0
            opts.append(b)
    assert opts
    return np.array([a] + opts, np.float32)


def schedule(key, split, index):
    train = split == "train"
    order = (
        (index // 4) % 2
        if train
        else (index % 2 if split == "valid" else split not in ("duration", "noisy_duration"))
    )
    # Only schedule randomness. Identical for every architecture.
    rng = np.random.default_rng(key + 30000000000)

    def choose(v):
        return int(rng.choice(v))

    if train:
        pre = 16 + choose([0, 1, 2, 3])
        delay = choose([6, 10])
        p = float(rng.choice([0.0, 0.05, 0.10, 0.20]))
        s, l = (
            (choose([12, 14]), choose([5, 6])) if order else (choose([2, 3, 4]), choose([6, 8, 10]))
        )
    else:
        pre = 16 + index % 6
        delay = (5, 12)[index % 2]
        p = 0.20 if split.startswith("noisy") else 0.05
        if order:
            s, l = (13, 15)[(index // 2) % 2], (5, 6, 7)[(index // 4) % 3]
        else:
            s, l = (2, 4)[(index // 2) % 2], (7, 9)[(index // 4) % 2]
    return bool(order), pre, delay, p, s, l


@lru_cache(None)
def values(device):
    return torch.as_tensor(np.load(DATA / "truth.npy"), device=device)


@lru_cache(None)
def fly_code(device):
    return torch.as_tensor(np.load(DATA / "fly.npy"), device=device)


@lru_cache(None)
def option_tensor(device, n, tail):
    return torch.tensor(patterns(n, tail), device=device)


def batch_data(b, key, split, index):
    device = b.device
    size = len(b)
    g = torch.Generator(device=device).manual_seed(int(key))

    def rand(*shape):
        return torch.rand(*shape, generator=g, device=device)

    def integer(n, *shape):
        return torch.randint(n, shape, generator=g, device=device)

    order, pre, d, p, s, l = schedule(key, split, index)
    n = s if order else l
    r = torch.arange(size, device=device)
    t = b[:, 2]
    cells = b[:, 4:]
    y = values(device)[(b[:, 0] + 256 * b[:, 1])[:, None], cells].float() * 2 - 1

    def other(k):
        a = integer(7, size, k)
        return a + (a >= t[:, None]).long()

    ids = torch.cat(
        [
            torch.arange(8, device=device).expand(size, 8),
            rand(size, 8).argsort(1),
            other(pre - 16),
            t[:, None].expand(-1, n),
            other(d),
        ],
        1,
    )
    clean = y.gather(1, ids)
    null = clean * torch.where(rand(*ids.shape) < p, -1.0, 1.0)
    z = null.clone()
    z[:, pre : pre + n] *= -1
    alt = z.clone()
    if order:
        opts = option_tensor(device, n, l)
        z[:, pre : pre + n] = null[:, pre : pre + n] * (1 - 2 * opts[0])
        alt[:, pre : pre + n] = null[:, pre : pre + n] * (
            1 - 2 * opts[integer(len(opts) - 1, size) + 1]
        )
    attrs = torch.cat([cells.gather(1, ids), cells], 1)
    eq = ((attrs[..., None] >> torch.arange(8, device=device)) & 1).bool()
    a = integer(8, *eq.shape)
    c = (a + integer(7, *eq.shape) + 1) % 8
    tokens = torch.stack([a, torch.where(eq, a, c)], -1).flatten(-2)
    tokens[:, -16:] += 8
    # Render normal symbol bank on device. All tiers share the same relation extractor.
    code = F.normalize(torch.randn(size, 16, 32, generator=g, device=device), dim=-1)
    if split == "fly":
        bank = fly_code(device)
        code = bank[rand(size, len(bank)).argsort(1)[:, :16]]
    if split == "percept":
        x = code[r[:, None, None], tokens]
        x = F.normalize(x + 0.14 * torch.randn(x.shape, generator=g, device=device), dim=-1)
        cos = (x[:, :, ::2] * x[:, :, 1::2]).sum(-1)
    else:
        # Equivalent to materializing the full symbol tensor; saves HBM traffic.
        gram = code @ code.transpose(1, 2)
        cos = gram[r[:, None, None], tokens[:, :, ::2], tokens[:, :, 1::2]]
    h = F.normalize((2 * cos.clamp(0, 1).pow(4) - 1).repeat(1, 1, 4), dim=-1)
    sim = h @ h[:, :8].transpose(1, 2)
    rank = sim.argsort(dim=-1, descending=True, stable=True)[..., :2]
    hits = (rank[:, -16:-8, 0] == torch.arange(8, device=device)).float().mean(1)
    return SimpleNamespace(
        h=h,
        sim=sim,
        rank=rank,
        vals=sim.gather(2, rank),
        z=z,
        alt=alt,
        null=null,
        pre=pre,
        cut=pre + s,
        end=pre + n,
        y=y,
        t=t,
        r=r,
        hit=hits,
        ids=ids,
        order=order,
        clean=clean,
    )


def evalkey(split, index, small=False):
    start = {"valid": 2101, "duration": 2201, "noisy_duration": 2201, "compose": 2301}.get(
        split, 2401
    )
    return (start + int(small) * 10000) * 100000 + index


if __name__ == "__main__":
    (ROOT / "fixtures").mkdir(exist_ok=True)
    for name, a in make_fixtures().items():
        print(name, a.shape)
        np.save(ROOT / "fixtures" / name, a)
