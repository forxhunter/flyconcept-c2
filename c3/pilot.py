"""CPU development run only. Does not access any C3 formal scores."""

import csv, time
import sys, torch
import numpy as np
from pathlib import Path
from experiment import (
    METRICS,
    pool_rows,
    draw,
    batch_data,
    samples,
    make,
    run_pair,
    metrics,
    optimize,
)

dev = torch.device("cpu")
torch.set_num_threads(1)
seed = int(sys.argv[1])
table = pool_rows(dev, False)
folder = Path(sys.argv[2])
folder.mkdir(parents=True, exist_ok=True)
logs = []
if (folder / f"{seed}.csv").exists():
    raise RuntimeError("Use a fresh pilot path")
devrows = samples("valid", dev, False)


@torch.no_grad()
def evaluate(model, order):
    model.eval()
    result = []
    for i, b in enumerate(devrows.split(64)):
        # Independent schedule indices. Each group sees all dev rows in both modes.
        data = batch_data(b, 3700000 + i, "valid", 2 * i + order)
        result.append(metrics(data, run_pair(model, data)).numpy())
    return np.concatenate(result)


for name in ["both", "hard", "read", "erase", "K4", "K5", "K6"]:
    m, opt = make(name, seed, dev)
    tic = time.time()
    hist = []
    if opt:
        for step in range(1, 161):
            b, key = draw(step, seed, table, 16)
            hist.append(optimize(m, opt, batch_data(b, key, "train", step - 1)))
        torch.save(dict(weights=m.state_dict(), loss=hist), folder / f"{seed}-{name}.pt")
    for order in (0, 1):
        a = evaluate(m, order)
        np.save(folder / f"{seed}-{name}-{order}.npy", a)
        logs.append(
            dict(seed=seed, name=name, order=order, **dict(zip(METRICS, a.mean(0).tolist())))
        )
        print(
            seed,
            name,
            order,
            "J",
            round(a[:, 0].mean().item(), 4),
            round(time.time() - tic, 1),
            flush=True,
        )
with (folder / f"{seed}.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=logs[0], lineterminator="\n")
    w.writeheader()
    w.writerows(logs)
