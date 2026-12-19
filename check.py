"""Cheap, non-training integrity and pairing tests. GPU smoke performs all optimizer checks."""

import numpy as np
from prepare import DATA, SHARDS, C, check_shards, N
from curriculum import plan


def check():
    check_shards()
    truth = np.load(DATA / "truth.npy")
    assert truth.shape == (28904, 256)
    assert len(set(map(bytes, np.packbits(truth, axis=-1)))) == len(truth)
    ranges = [(0, 16), (16, 464), (464, 7184), (7184, 23568)]
    used = np.zeros(23568, dtype=np.int64)
    for f in sorted(SHARDS.glob("part-*.npy")):
        shard = np.load(f, mmap_mode="r")
        assert shard.shape == (4, N, 20)
        for level, (lo, hi) in enumerate(ranges):
            a = shard[level]
            ids = a[:, 0] + 256 * a[:, 1].astype("int64")
            assert (ids >= lo).all() and (ids < hi).all() and (a[:, 3] == level).all()
            assert a[:, 2].max() < 8
            used += np.bincount(ids, minlength=len(used))
            assert (np.diff(np.sort(a[::1024, 4:], axis=1), axis=1) != 0).all()
    assert used.min() > 0
    print("training rows:", sum(used), "unique training rules:", len(used), "eight digests OK")
    for name, lo, hi in [
        ("valid", 0, 23568),
        ("id", 0, 23568),
        ("compose", 25544, 28904),
        ("count", 24062, 25544),
        ("parity", 23568, 24062),
    ]:
        a = np.load(DATA / (name + ".npy"))
        ids = a[:, 0] + 256 * a[:, 1].astype("int64")
        assert a.shape == (4096, 20) and ids.min() >= lo and ids.max() < hi
        assert (np.diff(np.sort(a[:, 4:], axis=1), axis=1) != 0).all()
        print(name, len(set(ids)), "rules")
    for schedule in ("rel_m1", "rel_m1_easy", "rel_m1_spaced", "rel_m1_reverse"):
        seen = np.zeros((4, C["steps"][-1] // 4), np.uint8)
        for j in range(1, C["steps"][-1] + 1):
            level, i = plan(schedule, j)
            seen[level, i] += 1
            if j in C["steps"]:
                assert (seen[:, : j // 4] == 1).all()
    print("matched four schedules at every milestone")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Assertions required")
    check()
