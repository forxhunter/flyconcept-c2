"""Read-only inspection of C2 logs, training state, and sealed result counts."""

from pathlib import Path
import argparse, csv, fcntl, hashlib, json, math, sys, time
from run import CONFIG as C, verify, digest


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def locked(path):
    if not path.exists():
        return False
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def load(path):
    return json.loads(path.read_text())


def recent(path):
    if not path.exists():
        return []
    with path.open("rb") as f:
        pos = max(0, path.stat().st_size - 32768)
        f.seek(pos)
        if pos:
            f.readline()
        lines = f.readlines()
    # A writer can be halfway through the last JSON line.
    return [json.loads(s) for s in lines if s.endswith(b"\n")]


def audit_checkpoint(p, signature, name, seed, step=None):
    import torch
    from worker import make

    r = torch.load(p, map_location="cpu", weights_only=True)
    require(r["identity"] == [signature, name, seed], f"wrong identity: {p}")
    k = r["step"]
    require(k > 0 and (step is None or step == k), f"wrong optimizer step: {p}")
    net, _ = make(name, seed, torch.device("cpu"))
    initial = net.state_dict()
    trained = r["weights"]
    require(initial.keys() == trained.keys(), "weight keys")
    for key, v in trained.items():
        require(initial[key].shape == v.shape and torch.isfinite(v).all(), f"bad tensor {p} {key}")
    params = list(net.named_parameters())
    opt = r["optimizer"]
    ids = [i for group in opt["param_groups"] for i in group["params"]]
    require(len(ids) == len(params) and len(set(ids)) == len(ids), "optimizer mapping")
    groups = {"core": False}
    for attr in ["reader", "retain", "gates", "net.gates", "net.route", "rnn", "layers", "head"]:
        if any(k.startswith(attr + ".") for k, _ in params):
            groups[attr] = False
    for num, (key, _) in zip(ids, params):
        s = opt["state"][num]
        require(s["step"].item() == k, f"Adam step mismatch: {p}")
        v = s["exp_avg_sq"]
        require(
            torch.isfinite(v).all() and torch.isfinite(s["exp_avg"]).all() and (v >= 0).all(),
            f"bad moments: {p}",
        )

        if v.max().item() > 0 and not torch.equal(initial[key], trained[key]):
            groups["core"] = True
            for group in groups:
                if key.startswith(group + "."):
                    groups[group] = True
    require(all(groups.values()), f"no gradient or unchanged weights: {name} {groups}")
    if step is not None:
        snapshot = torch.load(p.with_name(f"step{k}.pt"), map_location="cpu", weights_only=True)
        require(
            snapshot["step"] == k
            and snapshot["identity"] == r["identity"]
            and trained.keys() == snapshot["weights"].keys()
            and all(torch.equal(v, snapshot["weights"][key]) for key, v in trained.items()),
            f"sealed weights mismatch: {p}",
        )
    return k


def verify_complete(root, r, deep):
    report = root / "report.md"
    require(
        hashlib.sha256(report.read_bytes()).hexdigest() == load(root / "COMPLETE")["report"],
        "report digest mismatch",
    )
    hashes = load(root / "COMPLETE")["hashes"]
    require(
        set(hashes)
        == {"summary.csv", "seeds.csv", "paired.csv", "decision.json", "frozen.json", "report.md"},
        "files",
    )
    for k, v in hashes.items():
        require(digest(root / k) == v, f"checksum mismatch {k}")
    freeze = load(root / "frozen.json")
    goals = freeze["goals"]
    require(
        freeze["signature"] == r["signature"]
        and goals
        and goals == ([4] if r["smoke"] else C["steps"][: len(goals)]),
        "invalid frozen steps",
    )
    m = len(C["models"] + C["controls"])
    tests = len(C["test_sets"])
    for file, n in [
        ("summary", m * tests),
        ("paired", (m - 1) * len(C["metrics"])),
        ("seeds", r["lanes"] * m * tests),
    ]:
        with (root / (file + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
            require(len(rows) == n * len(goals), f"incomplete {file}")
    keys = set()
    raw = {}
    for row in rows:
        key = (int(row["step"]), row["split"], row["model"], int(row["seed"]))
        keys.add(key)
        raw[key] = row
        for col in C["metrics"]:
            require(0 <= float(row[col]) <= 1, "invalid outcome")
    require(
        keys
        == {
            (s, t, m, k)
            for s in goals
            for t in C["test_sets"]
            for m in C["models"] + C["controls"]
            for k in C["seeds"][: r["lanes"]]
        },
        "missing or duplicated seed",
    )
    if deep:
        from report import load_controls
        import numpy as np

        slots = []
        uuids = []
        for sp in C["test_sets"]:
            for ci, a in enumerate(load_controls(root, sp, r)):
                for step in goals:
                    for seed in C["seeds"][: r["lanes"]]:
                        row = raw[step, sp, C["controls"][ci], seed]
                        np.testing.assert_allclose(
                            a.mean(0, dtype=np.float64),
                            [float(row[x]) for x in C["metrics"]],
                            atol=1e-8,
                        )
        for i in range(r["lanes"]):
            lane = root / f"lane{i}"
            import numpy as np
            from experiment import METRICS

            if r["smoke"]:
                ev = [json.loads(v) for v in (lane / "events.jsonl").read_text().splitlines()]
                starts = [v for v in ev if v["phase"] == "start"]
                slots.append(starts[0]["slot"])
                uuids.append(starts[0]["uuid"])
                require(
                    starts
                    and all(
                        v["seed"] == C["seeds"][i]
                        and v["device"] == r["device"]
                        and (r["device"] == "cpu" or "H100" in v["gpu"])
                        for v in starts
                    ),
                    f"lane{i} bad start",
                )
                require(
                    {
                        v["model"]
                        for v in ev
                        if v["phase"] == "progress"
                        and v["step"] == 4
                        and math.isfinite(v["loss"])
                        and (r["device"] == "cpu" or v["peak_allocated"] > 0)
                    }
                    == set(C["models"]),
                    f"lane{i} incomplete smoke",
                )
            for name in C["models"]:
                sub = lane / name
                k = audit_checkpoint(
                    sub / "latest.pt",
                    r["signature"],
                    name,
                    C["seeds"][i],
                    4 if r["smoke"] else None,
                )
                require(k >= goals[-1], "checkpoint older than sealed step")
                for g in goals:
                    require((sub / f"step{g}.pt").is_file(), f"missing weights: {sub}")
                    for sp in C["test_sets"]:
                        with np.load(sub / f"eval{g}_{sp}.npz", allow_pickle=False) as f:
                            key = (g, sp, name, C["seeds"][i])
                            require(
                                (int(f["step"]), str(f["split"]), str(f["model"]), int(f["seed"]))
                                == key
                                and str(f["identity"]) == r["signature"],
                                "evaluation identity",
                            )
                            a = f["values"]
                            require(
                                a.shape == (16 if r["smoke"] else C["test_n"], len(METRICS))
                                and list(f["metrics"]) == list(METRICS)
                                and ((a >= 0) & (a <= 1)).all(),
                                "invalid evaluation",
                            )
                            np.testing.assert_allclose(
                                a.mean(0, dtype=np.float64),
                                [float(raw[key][m]) for m in METRICS],
                                atol=2e-5,
                                err_msg=str(key),
                            )
        if r["smoke"] and r["device"] == "cuda":
            require(len(set(slots)) == 8 and all(slots), "worker assignment")
            if any(uuids):
                require(len(set(uuids)) == 8 and all(uuids), "UUID assignment")
    print(
        "PASS",
        "SMOKE_ONLY" if r["smoke"] else "COMPLETE",
        "lanes",
        r["lanes"],
        "milestones",
        goals,
        "seed rows",
        len(keys),
    )
    print("Research decision:", load(root / "decision.json")["status"])
    if not r["smoke"] and C["primary_step"] not in goals:
        print("PRIMARY_INCOMPLETE: 4096 not reached; no primary conclusion")
    return 0


def inspect_run(root, deep=False, stale=600, kind="train"):
    path = root / "run.json"
    if not path.exists():
        print("NOT_STARTED", root, "Check output path and scheduler queue.")
        return 2
    r = load(path)
    require(r["signature"] == verify(), "different code signature; inspect with original checkout")
    require(r["smoke"] == (kind != "train"), "wrong output type")
    require(
        r["lanes"] == (1 if kind == "local" else 8)
        and r["device"] == ("cpu" if kind == "local" else "cuda"),
        "lane/device mismatch",
    )
    if kind != "local":
        require(
            len(r["gpu_names"]) == 8 and all("H100" in n for n in r["gpu_names"]),
            "wrong accelerator record",
        )
    if (root / "COMPLETE").exists():
        return verify_complete(root, r, deep)
    if not locked(root / ".manager.lock"):
        print("STOPPED no active manager and no COMPLETE; inspect scheduler and lane logs")
        return 3
    now = time.time()
    if now >= r["end"]:
        print("EXPIRED check evaluation state")
        return 3
    evaluating = (root / "frozen.json").exists()
    if evaluating:
        lastgoal = load(root / "frozen.json")["goals"][-1]
    else:
        lastgoal = 4 if r["smoke"] else C["steps"][-1]
    active = 0
    issues = []
    pending = False
    finished = 0
    print(
        "phase",
        "evaluation" if evaluating else "training",
        "remaining hours",
        round((r["end"] - now) / 3600, 2),
    )
    for i in range(r["lanes"]):
        lane = root / f"lane{i}"
        events = lane / "events.jsonl"
        logs = recent(events)
        held = locked(lane / "worker.lock")
        age = max(
            0,
            now
            - (
                events.stat().st_mtime
                if logs
                else (root / "frozen.json").stat().st_mtime if evaluating else r["start"]
            ),
        )
        if logs:
            row = logs[-1]
            phase = row["phase"]
            model = row.get("model", "-")
        else:
            row = {}
            phase = "boot"
            model = "-"
        done = (
            (
                phase == "evaluated"
                and row["step"] == lastgoal
                and model == C["models"][-1]
                and row["split"] == C["test_sets"][-1]
            )
            if evaluating
            else (
                phase == "sealed"
                and row["step"] == lastgoal
                and model == C["models"][-1]
                or now >= r["train_until"]
            )
        )
        if done and not held:
            finished += 1
            print(f"lane{i} FINISHED waiting for peers")
            continue
        if age > stale or (not held and age > 120):
            issues.append(i)
        if not held or phase in ("start", "boot", "train", "paused"):
            pending = True
        start = max((j for j, v in enumerate(logs) if v["phase"] in ("train", "start")), default=-1)
        events_now = [
            v for v in logs[start + 1 :] if v["phase"] == "progress" and v["model"] == model
        ]
        text = (
            f'lane{i} {phase} {model} step={row.get("step","-")} age={int(age)}s worker={int(held)}'
        )
        if events_now:
            steps = [v["step"] for v in events_now]
            require(all(b > a for a, b in zip(steps, steps[1:])), f"lane{i} nonincreasing progress")
            require(
                all(math.isfinite(v["loss"]) and v["seconds"] >= 0 for v in events_now),
                f"lane{i} invalid loss or time",
            )
            if r["device"] == "cuda":
                require(events_now[-1]["peak_allocated"] > 0, f"lane{i} CUDA allocation missing")
            text += f' loss={events_now[-1]["loss"]:.5g}'
            if len(steps) > 1:
                seconds = events_now[-1]["seconds"] - events_now[-2]["seconds"]
                require(seconds > 0, "time not advancing")
                text += f" updates/s={(steps[-1]-steps[-2])/seconds:.2f}"
                active += 1
            elif phase == "progress":
                pending = True
            if deep:
                ck = lane / model / "latest.pt"
                if ck.exists():
                    k = audit_checkpoint(ck, r["signature"], model, C["seeds"][i])
                    text += f" Adam_step={k}"
                    require(steps[-1] - k <= C["checkpoint"], f"lane{i} stale checkpoint")
                else:
                    require(steps[-1] <= C["checkpoint"], f"lane{i} missing checkpoint")
                    text += " first_checkpoint_pending"
                    pending = True
        print(text)
    if issues:
        print(
            "STALE lanes",
            issues,
            "Check scheduler and corresponding lane*.log; do not auto-resubmit.",
        )
        return 3
    if not evaluating and (active == 0 or active + finished < r["lanes"]):
        pending = True
    if pending:
        print("WARMUP_OR_TRANSITION waiting for progress samples")
        return 2
    print(
        "EVALUATING" if evaluating else "RUNNING",
        f"{active} lanes have two recent progress records",
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--complete", action="store_true")
    ap.add_argument("--stale", type=int, default=600)
    ap.add_argument("--kind", choices=["train", "smoke", "local"], default="train")
    args = ap.parse_args()
    try:
        if args.complete:
            require((args.root / "COMPLETE").is_file(), "no COMPLETE")
        code = inspect_run(args.root, args.deep, args.stale, args.kind)
    except Exception as exc:
        print("FAIL", type(exc).__name__, str(exc), file=sys.stderr)
        code = 4
    sys.exit(code)
