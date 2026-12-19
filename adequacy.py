"""Descriptive, fixed data-budget diagnostic run after formal completion only."""

from pathlib import Path
import csv, sys
from doctor import C, load, require

STEP = 65536
PAIRS = [("rel_m1", "rel_m1_s4m"), ("rel_m1_fresh", "rel_m1")]
TOL = {"unseen": 1.0, "J": 2.0, "harm": 2.0}


def compare(table):
    inside = True
    for a, b in PAIRS:
        for metric, tol in TOL.items():
            d = [
                100 * (float(table[a, k][metric]) - float(table[b, k][metric])) for k in C["seeds"]
            ]
            ok = max(map(abs, d)) <= tol + 1e-9
            inside &= ok
            print(
                a,
                "-",
                b,
                metric,
                "mean pp",
                round(sum(d) / len(d), 3),
                "paired pp",
                [round(x, 3) for x in d],
                "IN" if ok else "OUT",
            )
    return "WITHIN_OBSERVED_TOLERANCE" if inside else "NO_PLATEAU_ESTABLISHED"


def diagnostic(root):
    require(
        (root / "COMPLETE").exists() and not load(root / "run.json")["smoke"],
        "require complete formal results",
    )
    if STEP not in load(root / "frozen.json")["goals"]:
        print("INSUFFICIENT_COVERAGE no common 65536-step checkpoint")
        return
    with (root / "seeds.csv").open() as f:
        table = {
            (r["model"], int(r["seed"])): r
            for r in csv.DictReader(f)
            if int(r["step"]) == STEP and r["split"] == "compose"
        }
    print("EXPLORATORY ONLY compose step", STEP, "seeds", C["seeds"], "tolerances pp", TOL)
    print(compare(table))


if __name__ == "__main__":
    diagnostic(Path(sys.argv[1]))
