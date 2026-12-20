"""One independent seed. No gradient exchange. Run through run.py."""

import json, os, time, signal, sys, fcntl
from pathlib import Path
import numpy as np
import torch
from experiment import (
    C,
    pool_rows,
    draw,
    batch_data,
    make,
    optimize,
    samples,
    evalkey,
    run_pair,
    metrics,
    METRICS,
)

STOP = False


def interrupt(*args):
    global STOP
    STOP = True


def save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        if path.suffix == ".pt":
            torch.save(payload, f)
        elif path.suffix == ".npz":
            np.savez_compressed(f, **payload)
        else:
            f.write((json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def log(folder, **record):
    record["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(folder / "events.jsonl", "a", buffering=1) as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    print(record, flush=True)


def update(net, opt, rows, step, seed, device, batch, small=False):
    b, key = draw(step, seed, rows, batch)
    return optimize(
        net, opt, batch_data(b, key, "train", (step - 1) + (4 if small and step % 2 == 0 else 0))
    )


def resume(net, opt, path, identity):
    if not path.is_file():
        return 0, 0.0
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["identity"] != identity:
        raise RuntimeError("Checkpoint identity mismatch")
    net.load_state_dict(record["weights"])
    opt.load_state_dict(record["optimizer"])
    return record["step"], record["seconds"]


@torch.no_grad()
def evaluate(net, split, device, small=False, deadline=float("inf")):
    rows = samples(split, device, small)
    bs = 8 if small else C["eval_batch"]
    net.eval()
    results = []
    for i, b in enumerate(rows.split(bs)):
        if STOP or time.time() >= deadline:
            raise InterruptedError("Evaluation paused")
        data = batch_data(b, evalkey(split, i, small), split, i)
        pair = run_pair(net, data)
        if not all(torch.isfinite(v).all().item() for v in pair):
            raise FloatingPointError("nonfinite score")
        results.append(metrics(data, pair).cpu().numpy())
    return np.concatenate(results)


def train(folder, device, seed, signature, deadline, small):
    rows = pool_rows(device, small and device.type == "cpu")
    models = C["models"]
    milestones = [4] if small else C["steps"]
    for goal in milestones:
        for name in models:
            if STOP or time.time() >= deadline:
                return
            sub = folder / name
            sub.mkdir(exist_ok=True)
            final = sub / f"step{goal}.pt"
            if final.exists():
                continue
            net, opt = make(name, seed, device)
            identity = [signature, name, seed]
            ck = sub / "latest.pt"
            done, seconds = resume(net, opt, ck, identity)
            net.train()
            if done > goal:
                raise ValueError("Missing milestone")
            log(
                folder,
                phase="train",
                model=name,
                goal=goal,
                step=done,
                params=sum(p.numel() for p in net.parameters()),
                seconds=seconds,
            )
            last = time.monotonic()
            recent = []
            for step in range(done + 1, goal + 1):
                tick = time.monotonic()
                v = update(
                    net,
                    opt,
                    rows,
                    step,
                    seed,
                    device,
                    4 if small and device.type == "cpu" else C["batch"],
                    small,
                )
                seconds += time.monotonic() - tick
                recent.append(v)
                pause = STOP or time.time() >= deadline
                if step % C["log"] == 0 or step == goal or pause:
                    log(
                        folder,
                        phase="progress",
                        model=name,
                        goal=goal,
                        step=step,
                        loss=float(np.mean(recent)),
                        seconds=seconds,
                        peak_allocated=(
                            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                        ),
                    )
                    recent.clear()
                if (
                    step % C["checkpoint"] == 0
                    or step == goal
                    or time.monotonic() - last > 180
                    or pause
                ):
                    save(
                        ck,
                        dict(
                            identity=identity,
                            weights=net.state_dict(),
                            optimizer=opt.state_dict(),
                            step=step,
                            seconds=seconds,
                        ),
                    )
                    last = time.monotonic()
                if pause:
                    return
            # A pause just after the last optimizer update is safe to resume.
            valid = evaluate(net, "valid", device, small, deadline)
            save(
                final,
                dict(
                    identity=identity,
                    weights=net.state_dict(),
                    step=goal,
                    seconds=seconds,
                    validation=valid.mean(0).tolist(),
                    params=sum(p.numel() for p in net.parameters()),
                ),
            )
            log(folder, phase="sealed", model=name, step=goal, seconds=seconds)
            del net, opt


def controls(folder, device, small, signature, deadline):
    for split in C["test_sets"]:
        path = folder / f"controls_{split}.npz"
        if path.exists():
            continue
        matrices = []
        for name in C["controls"]:
            net, _ = make(name, 0, device)
            matrices.append(evaluate(net, split, device, small, deadline))
        save(
            path,
            dict(
                values=np.stack(matrices),
                metrics=np.array(METRICS),
                identity=signature,
                names=np.array(C["controls"]),
                split=split,
            ),
        )
        log(folder, phase="controls", split=split)


def test(folder, device, seed, signature, deadline, small, goals):
    if folder.name == "lane0":
        controls(folder, device, small, signature, deadline)
    for goal in goals:
        for name in C["models"]:
            sub = folder / name
            checkpoint = sub / f"step{goal}.pt"
            r = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if r["identity"] != [signature, name, seed] or r["step"] != goal:
                raise ValueError("Invalid snapshot")
            net, _ = make(name, seed, device)
            net.load_state_dict(r["weights"])
            for split in C["test_sets"]:
                dst = sub / f"eval{goal}_{split}.npz"
                if dst.exists():
                    continue
                matrix = evaluate(net, split, device, small, deadline)
                save(
                    dst,
                    dict(
                        values=matrix,
                        metrics=np.array(METRICS),
                        seconds=r["seconds"],
                        parameters=r["params"],
                        identity=signature,
                        validation=r["validation"],
                        step=goal,
                        seed=seed,
                        model=name,
                        split=split,
                    ),
                )
                log(folder, phase="evaluated", model=name, step=goal, split=split)


def main():
    root = Path(sys.argv[1])
    lane = int(sys.argv[2])
    mode = sys.argv[3]
    plan = json.loads((root / "run.json").read_text())
    folder = root / f"lane{lane}"
    folder.mkdir(exist_ok=True)
    lock = open(folder / "worker.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from run import verify

    if plan["signature"] != verify():
        raise RuntimeError("worker signature mismatch")
    small = plan["smoke"]
    device = torch.device(plan["device"])
    if device.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible GPU per worker")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    seed = C["seeds"][lane]
    log(
        folder,
        phase="start",
        slot=os.environ.get("C3_SLOT", ""),
        uuid=(
            str(getattr(torch.cuda.get_device_properties(0), "uuid", ""))
            if device.type == "cuda"
            else ""
        ),
        mode=mode,
        seed=seed,
        device=str(device),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    )
    args = folder, device, seed, plan["signature"]
    try:
        if mode == "train":
            train(*args, plan["train_until"], small)
        elif mode == "test":
            frozen = json.loads((root / "frozen.json").read_text())
            if frozen["signature"] != plan["signature"]:
                raise RuntimeError("Invalid freeze")
            test(*args, plan["end"], small, frozen["goals"])
        else:
            raise ValueError(mode)
    except InterruptedError:
        log(folder, phase="paused", mode=mode)
    if STOP:
        sys.exit(75)


if __name__ == "__main__":
    main()
