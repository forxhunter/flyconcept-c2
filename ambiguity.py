"""Validation-only identifiability audit. Never runs or scores any trained model."""

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def audit():
    rows = np.load(ROOT / "data/valid.npy")
    truth = np.load(ROOT / "data/truth.npy")
    pools = json.loads((ROOT / "data/families.json").read_text())
    stats = []
    for j, name in enumerate(["literal", "majority", "clause", "switch"]):
        start, n = pools[name]
        pool = truth[start : start + n]
        sizes = []
        acc = []
        for row in rows[rows[:, 3] == j]:
            rule = int(row[0]) + 256 * int(row[1])
            support = row[4:12]
            query = row[12:]
            assert start <= rule < start + n and len(set(row[4:])) == 16
            matches = np.flatnonzero((pool[:, support] == truth[rule, support]).all(1))
            if not len(matches):
                raise ValueError("True rule not found")
            p = pool[matches[:, None], query].mean(0)
            sizes.append(len(matches))
            acc.append(float(np.maximum(p, 1 - p).mean()))
        stats.append(
            dict(
                family=name,
                rules=n,
                n=len(sizes),
                mean_compatible=np.mean(sizes),
                median_compatible=np.median(sizes),
                p_unique=np.mean(np.array(sizes) == 1),
                expected_best_clean=np.mean(acc),
                mc_se=np.std(acc, ddof=1) / np.sqrt(len(acc)),
            )
        )
    return stats


if __name__ == "__main__":
    stats = audit()
    with (ROOT / "evidence/ambiguity.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=stats[0], lineterminator="\n")
        w.writeheader()
        w.writerows(stats)
    print((ROOT / "evidence/ambiguity.csv").read_text())
