"""Content-matched permutations of four difficulty levels, one model update per batch."""

import json
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parent
C = json.loads((ROOT / "protocol.json").read_text())
DATA = ROOT / "data"
LEVEL_SIZES = list(json.loads((DATA / "families.json").read_text()).values())[:4]
SHARD = C["train_n"] // 32


def plan(name, step):
    if not 1 <= step <= C["steps"][-1]:
        raise ValueError(step)
    last = 0
    for goal in C["steps"]:
        if step <= goal:
            break
        last = goal
    block = (goal - last) // 4
    i = step - last - 1
    quarter, pos = divmod(i, block)
    if name.endswith("_easy"):
        tier = quarter
        offset = pos
    elif name.endswith("_reverse"):
        tier = 3 - quarter
        offset = pos
    elif name.endswith("_spaced"):
        # In each quarter 10/16 updates are from its dominant level,
        # with 2/16 from each of the other three. Every tier gets block updates.
        # Start from two complete cycles plus eight dominant slots.
        row = [quarter, 0, quarter, 1, quarter, 2, quarter, 3] * 2
        j, r = divmod(pos, 16)
        tier = row[r]
        offset = (
            quarter * (block // 8)
            + (block // 2 if tier < quarter else 0)
            + j * row.count(tier)
            + row[:r].count(tier)
        )
    else:
        offset, tier = divmod(i, 4)
    return tier, last // 4 + offset


def pool_rows(device, small):
    if small:
        x = torch.as_tensor(np.load(DATA / "smoke.npy"), device=device)
        return x.reshape(-1, 4, 20).transpose(0, 1).contiguous()
    table = torch.empty((4, SHARD * 8, 20), dtype=torch.uint8, device=device)
    for i in range(8):
        x = np.load(DATA / "shards" / f"part-{i:02}.npy", allow_pickle=False)
        if x.shape != (4, SHARD, 20) or x.dtype != np.uint8:
            raise ValueError("Bad train shape")
        table[:, i * SHARD : (i + 1) * SHARD].copy_(torch.from_numpy(x))
    return table


def draw(name, step, seed, table, batch, small=False):
    device = table.device
    if small:
        tier = (step - 1) % 4
        ordinal = (step - 1) // 4
    else:
        tier, ordinal = plan(name, step)
    stream = seed * 10000000 + 4 * ordinal + tier
    g = torch.Generator(device=device).manual_seed(stream)
    if name.endswith("_fresh"):
        # Separate stream keeps token draws paired with the finite-pool comparison.
        h = torch.Generator(device=device).manual_seed(stream + 100000000000)
        lo, n = LEVEL_SIZES[tier]
        rid = torch.randint(lo, lo + n, (batch,), generator=h, device=device)
        target = torch.randint(8, (batch,), device=device, generator=h)
        cells = torch.rand((batch, 256), device=device, generator=h).topk(16, dim=1).indices
        return (
            torch.cat(
                [torch.stack([rid % 256, rid // 256, target, torch.full_like(target, tier)], 1), cells],
                1,
            ),
            g,
        )
    lane = C["seeds"].index(seed)
    cap = min(C["pool_caps"].get(name.split("_")[-1], C["train_n"]) // 4, table.shape[1])
    # Odd stride is a bijection modulo this power of 2. First eight lanes tile the pool.
    start = ordinal * batch + lane * (cap // 8)
    idx = ((torch.arange(batch, device=device) + start) * 1000003 + 12347) % cap
    return table[tier, idx].long(), g
