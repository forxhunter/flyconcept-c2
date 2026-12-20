"""Single-node, one independent process per allocated GPU, persistent wall-clock budget."""

from pathlib import Path
import os, sys, json, time, hashlib, signal, subprocess, fcntl, argparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent))
CONFIG = json.loads((ROOT / "protocol.json").read_text())
STOP = False


def stop(*_):
    global STOP
    STOP = True


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = ROOT / "MANIFEST.sha256"
    for line in manifest.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        if digest(ROOT / filename) != expected:
            raise RuntimeError("Modified input: " + filename)
    return digest(manifest)


def watch(root):
    if not (root / "run.json").exists():
        print("No run at", root)
        return
    plan = json.loads((root / "run.json").read_text())
    print("hours left", round((plan["end"] - time.time()) / 3600, 2))
    print("phase", "evaluation" if (root / "frozen.json").exists() else "training")
    for i in range(plan["lanes"]):
        p = root / f"lane{i}" / "events.jsonl"
        if p.exists():
            with p.open("rb") as f:
                f.seek(max(0, p.stat().st_size - 2048))
                print(i, f.read().splitlines()[-1].decode(errors="replace"))
    print("report:", (root / "report.md").exists())


def devices(cpu):
    if cpu:
        return [""]
    import torch

    if torch.cuda.device_count() < 8:
        raise RuntimeError("Need 8 visible CUDA GPUs on one node")
    physical = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = physical.split(",")[:8] if physical else [str(i) for i in range(8)]
    if len(set(ids)) != 8:
        raise RuntimeError("GPU allocation ambiguity")
    names = [torch.cuda.get_device_name(i) for i in range(8)]
    if any("H100" not in n for n in names):
        raise RuntimeError("Expected 8 H100 devices")
    uuids = [str(getattr(torch.cuda.get_device_properties(i), "uuid", "")) for i in range(8)]
    if any(uuids) and len(set(uuids)) != 8:
        raise RuntimeError("GPU UUID collision")
    print("GPU preflight", names, uuids, flush=True)
    return ids


def pool(root, ids, mode, end):
    live = {}
    attempts = [0] * len(ids)

    def spawn(i):
        attempts[i] += 1
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=ids[i],
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            C3_SLOT=ids[i],
        )
        with open(root / f"lane{i}.log", "a") as log:
            live[i] = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "worker.py"), str(root), str(i), mode],
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    try:
        for i in range(len(ids)):
            spawn(i)
        while live:
            if STOP:
                raise InterruptedError("Manager interrupted; resume with the same command")
            if time.time() >= end:
                raise TimeoutError("Budget reached; use finish for pending evaluations")
            for i, p in list(live.items()):
                code = p.poll()
                if code is None:
                    continue
                del live[i]
                if code:
                    if attempts[i] >= 3:
                        raise RuntimeError(f"Lane {i} failed three times; see lane{i}.log")
                    print(f"Lane {i} exit {code}; resuming from last valid checkpoint", flush=True)
                    spawn(i)
            time.sleep(0.5 if len(ids) == 1 else 2)
    finally:
        for p in live.values():
            if p.poll() is None:
                p.terminate()
        for p in live.values():
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def seal(root, plan):
    goals = []
    for step in ([4] if plan["smoke"] else CONFIG["steps"]):
        if all(
            (root / f"lane{i}" / m / f"step{step}.pt").is_file()
            for i in range(plan["lanes"])
            for m in CONFIG["models"]
        ):
            goals.append(step)
        else:
            break
    if not goals:
        raise RuntimeError("No full paired milestone. Incomplete; keep all artifacts.")
    write(root / "frozen.json", dict(signature=plan["signature"], goals=goals, at=time.time()))
    print("Frozen common steps", goals, flush=True)


def complete(root):
    files = ["summary.csv", "seeds.csv", "paired.csv", "decision.json", "frozen.json", "report.md"]
    write(
        root / "COMPLETE",
        dict(
            finished=time.time(),
            report=digest(root / "report.md"),
            hashes={k: digest(root / k) for k in files},
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=["local", "smoke", "launch", "finish", "status", "report", "verify"]
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.action == "verify":
        print("Verified", verify())
        return
    if args.out is None:
        ap.error("--out required")
    root = args.out.resolve()
    if args.action == "status":
        return watch(root)
    signature = verify()
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / ".manager.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    meta = root / "run.json"
    if args.action == "report":
        if json.loads(meta.read_text())["signature"] != signature:
            raise ValueError("Package changed")
        from report import summarize

        if (root / "COMPLETE").exists():
            raise RuntimeError("Already sealed")
        summarize(root)
        return complete(root)
    smoke = args.action in ("local", "smoke")
    cpu = args.action == "local"
    if args.action == "finish" and not meta.exists():
        raise ValueError("No existing run")
    import torch, numpy

    if args.action == "launch":
        previous = root.parent / "T301"
        check = json.loads((previous / "accepted.json").read_text())
        smokeplan = json.loads((previous / "run.json").read_text())
        if (
            smokeplan["device"] != "cuda"
            or not smokeplan["smoke"]
            or smokeplan["lanes"] != 8
            or smokeplan["torch"] != str(torch.__version__)
            or smokeplan["numpy"] != numpy.__version__
            or smokeplan["signature"] != signature
            or check != dict(signature=signature, complete=digest(previous / "COMPLETE"))
        ):
            raise ValueError("Verified T301 smoke required")

    if meta.exists():
        plan = json.loads(meta.read_text())
        for key, val in dict(
            smoke=smoke,
            device="cpu" if cpu else "cuda",
            signature=signature,
            torch=str(torch.__version__),
            numpy=numpy.__version__,
        ).items():
            if plan[key] != val:
                raise RuntimeError(f"Incompatible run: {key}")
        if (root / "COMPLETE").exists():
            print("Already complete", root / "report.md")
            return
    if not smoke and args.action == "launch" and not (root / "frozen.json").exists():
        from prepare import check_shards

        check_shards()
    ids = devices(cpu)
    if not meta.exists():
        if any(p.name != ".manager.lock" for p in root.iterdir()):
            raise ValueError("Choose an empty output directory")
        now = time.time()
        plan = dict(
            smoke=smoke,
            device="cpu" if cpu else "cuda",
            lanes=len(ids),
            signature=signature,
            torch=str(torch.__version__),
            numpy=numpy.__version__,
            python=sys.version.split()[0],
            gpu_names=[] if cpu else [torch.cuda.get_device_name(i) for i in range(len(ids))],
            start=now,
            train_until=now + (1800 if smoke else CONFIG["training_hours"] * 3600),
            end=now + (3600 if smoke else CONFIG["total_hours"] * 3600),
        )
        write(meta, plan)
    for sig in [signal.SIGINT, signal.SIGTERM]:
        signal.signal(sig, stop)
    if args.action == "finish":
        if time.time() < plan["train_until"] and not (root / "frozen.json").exists():
            raise ValueError("Training budget still active; use launch")
        if time.time() >= plan["end"]:
            if "eval_extension" in plan:
                raise TimeoutError("Evaluation extension already used")
            plan["eval_extension"] = True
            plan["end"] = time.time() + 2 * 3600
            write(meta, plan)
    if time.time() >= plan["end"]:
        raise TimeoutError("Time exhausted; finish permits evaluation only")
    if not (root / "frozen.json").exists():
        if time.time() < plan["train_until"]:
            pool(root, ids, "train", plan["end"])
        if STOP:
            raise InterruptedError("Paused")
        seal(root, plan)
    pool(root, ids, "test", plan["end"])
    from report import summarize

    summarize(root)
    complete(root)
    print("Complete", root / "report.md")


if __name__ == "__main__":
    main()
