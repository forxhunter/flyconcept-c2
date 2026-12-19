"""One independent seed. No gradient exchange. Run through run.py."""

import json, os, time, signal, sys, fcntl
from pathlib import Path
import numpy as np
import torch
from curriculum import pool_rows, draw
from experiment import C, DATA, ROOT, Agent, data, episode, loss, metrics, METRICS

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


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def make(name, seed, device):
    torch.manual_seed(seed)
    net = Agent(name, seed).to(device)
    net.variant = name
    opt = torch.optim.AdamW(net.parameters(), lr=C["lr"], weight_decay=0.01)
    return net, opt


def update(net, opt, rows, step, seed, device, batch):
    net.train()
    samples, g = draw(net.variant, step, seed, rows, batch, small=rows.shape[1] == 128)
    x, z, n, y, t = episode(samples, g)
    opt.zero_grad(set_to_none=True)
    null = None
    if net.variant.endswith("_protect"):
        with torch.no_grad():
            null = net(x, n)
    val = loss(net(x, z), y, t, tail=net.variant.endswith("_tail"), null=null)
    val.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), C["clip"])
    if not torch.isfinite(val.detach() + norm).item():
        raise FloatingPointError("Nonfinite loss or gradient")
    opt.step()
    return val.detach().item()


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
    rows = data("smoke" if small else split, device)
    if small:
        rows = rows[:16]
    bs = 8 if small else C["eval_batch"]
    fly = torch.tensor(np.load(DATA / "fly.npy"), device=device) if split == "fly" else None
    # Matching parity and fly trial streams. Test draw keys do not depend on model or lane.
    key = {
        "valid": 611000,
        "id": 612000,
        "parity": 613000,
        "count": 614000,
        "fly": 613000,
        "noise": 613000,
        "compose": 615000,
    }[split]
    net.eval()
    results = []
    for start in range(0, len(rows), bs):
        if STOP or time.time() >= deadline:
            raise InterruptedError("Evaluation paused")
        x, z, n, y, t = episode(
            rows[start : start + bs],
            generator(device, key + start),
            fly,
            noise_rate=0.20 if split == "noise" else None,
        )
        rev = net(x, z)
        same = net(x, n)
        if not (torch.isfinite(rev).all() & torch.isfinite(same).all()).item():
            raise FloatingPointError("Nonfinite output")
        results.append(metrics(rev, same, y, t).cpu().numpy())
    return np.concatenate(results)


def train(folder, device, seed, signature, deadline, small):
    rows = pool_rows(device, small)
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


@torch.no_grad()
def controls(folder, device, small, signature):
    """Privileged diagnostic, not a competitor. No neural weights or model selection."""
    path = folder / "controls.npz"
    if path.exists():
        return
    from experiment import truth

    lo, size = json.loads((DATA / "families.json").read_text())["parity"]
    if small:
        # Smoke fixtures are not held-out parity data.
        return
    rows = data("parity", device)
    pool = truth(device)[lo : lo + size]
    bs = C["eval_batch"]
    outputs = []
    for start in range(0, len(rows), bs):
        r = rows[start : start + bs]
        order, z, y = episode(r, generator(device, 613000 + start), audit=True)
        cells = r[:, 4:]
        values = pool[:, cells].permute(1, 0, 2).float() * 2 - 1
        fit = values.gather(2, order[:, None].expand(-1, len(pool), -1))
        errors = (fit != z[:, None]).float().sum(2)
        logodds = np.log(C["noise"] / (1 - C["noise"]))
        posterior = (errors * logodds).softmax(1)
        pred = (posterior[:, :, None] * values[:, :, 8:]).sum(1)
        # One nearest supported cell in the disclosed eight-bit relation space.
        d = cells[:, 8:, None] ^ cells[:, None, :8]
        d = sum((d >> i) & 1 for i in range(8))
        closest = z.gather(1, d.argmin(2))
        stats = torch.stack(
            [
                ((pred >= 0) == (y[:, 8:] > 0)).float().mean(1),
                ((1 + pred.abs()) * 0.5).mean(1),
                (closest == y[:, 8:]).float().mean(1),
                (y[:, 8:] > 0).float().mean(1),
            ],
            1,
        )
        outputs.append(stats.cpu().numpy())
    save(path, dict(values=np.concatenate(outputs), identity=signature))


def test(folder, device, seed, signature, deadline, small, goals):
    if folder.name == "lane0":
        controls(folder, device, small, signature)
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
    small = plan["smoke"]
    device = torch.device(plan["device"])
    if device.type == "cuda":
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
