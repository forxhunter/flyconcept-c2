"""Fault injection into isolated synthetic event files. Does not touch actual results."""

from contextlib import ExitStack, redirect_stdout
import io, tempfile, time, os, json, fcntl
from pathlib import Path
from doctor import C, inspect_run, verify, require


def test_faults():
    with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
        root = Path(d)

        def lock(file):
            h = stack.enter_context(file.open("a"))
            fcntl.flock(h, fcntl.LOCK_EX)
            return h

        def expect(name, code):
            text = io.StringIO()
            with redirect_stdout(text):
                try:
                    status = inspect_run(root)
                except ValueError as exc:
                    status = 4
                    print(exc)
            require(status == code and name in text.getvalue(), text.getvalue())
            print("PASS fixture", name, code)

        expect("NOT_STARTED", 2)
        now = time.time()
        r = dict(
            signature=verify(),
            smoke=False,
            device="cuda",
            gpu_names=["H100"] * 8,
            lanes=8,
            start=now,
            train_until=now + 2000,
            end=now + 3000,
        )
        (root / "run.json").write_text(json.dumps(r))
        expect("STOPPED", 3)
        lock(root / ".manager.lock")
        expect("WARMUP_OR_TRANSITION", 2)

        def row(k, loss=0.68):
            return (
                json.dumps(
                    dict(
                        phase="progress",
                        model="rel_m1",
                        step=k,
                        seconds=k / 10,
                        loss=loss,
                        peak_allocated=1,
                    )
                )
                + "\n"
            )

        for i in range(8):
            lane = root / f"lane{i}"
            lane.mkdir()
            h = lock(lane / "worker.lock")
            path = lane / "events.jsonl"
            path.write_text(row(100) + row(200))
        expect("RUNNING", 0)
        os.utime(path, (now - 700, now - 700))
        expect("STALE lanes [7]", 3)
        path.write_text(row(100) + row(200, float("nan")))
        expect("invalid loss", 4)
        path.write_text(row(100) * 2)
        expect("nonincreasing", 4)
        path.write_text(row(100) + row(200))
        fcntl.flock(h, fcntl.LOCK_UN)
        os.utime(path, (now - 150, now - 150))
        expect("STALE lanes [7]", 3)
        (root / "report.md").write_text("fixture")
        (root / "COMPLETE").write_text('{"report":"corrupt"}')
        expect("digest mismatch", 4)


if __name__ == "__main__":
    test_faults()
