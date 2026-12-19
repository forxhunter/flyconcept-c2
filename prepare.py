"""Build deterministic 8-way FlyConcept-C2 indexed episode tables, with no network."""

from pathlib import Path
import hashlib, itertools, json, os, sys
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SHARDS = DATA / "shards"
C = json.loads((ROOT / "protocol.json").read_text())
LEVELS = ("literal", "majority", "clause", "switch")
N = C["train_n"] // 8 // 4
X = (np.arange(256)[:, None] >> np.arange(8) & 1).astype(bool)


def families():
    pools = {}

    def put(name, a):
        store = pools.setdefault(name, set())
        for y in (a, ~a):
            store.add(np.packbits(y, bitorder="little").tobytes())

    for i in range(8):
        put("literal", X[:, i])
    for subset in itertools.combinations(range(8), 3):
        for signs in range(4):
            u = X[:, subset] ^ ((signs >> np.arange(3)) & 1).astype(bool)
            put("majority", u.sum(1) >= 2)
    for subset in itertools.combinations(range(8), 4):
        for j in (1, 2, 3):
            perm = [subset[0], subset[j]] + [subset[k] for k in (1, 2, 3) if k != j]
            for signs in range(16):
                a, b, c, d = (X[:, perm] ^ ((signs >> np.arange(4)) & 1).astype(bool)).T
                put("clause", (a & b) | (c & d))
    # A conditional chooses between two disjoint three-input majorities.
    rng = np.random.Generator(np.random.PCG64(94001))
    while len(pools.get("switch", ())) < 16384:
        idx = np.argsort(rng.bit_generator.random_raw(8))[:7]
        mask = int(rng.bit_generator.random_raw()) & 127
        u = X[:, idx] ^ ((mask >> np.arange(7)) & 1).astype(bool)
        put("switch", np.where(u[:, 0], u[:, 1:4].sum(1) >= 2, u[:, 4:].sum(1) >= 2))
    for k in range(2, 9):
        for subset in itertools.combinations(range(8), k):
            n = X[:, subset].sum(1)
            put("parity", (n % 2) == 1)
            if k > 2:
                for j in range(1, k):
                    put("count", n == j)
    # A held-out composition using AND, OR and majority, with 5 essential variables.
    for subset in itertools.combinations(range(8), 5):
        for m in subset:
            other = [v for v in subset if v != m]
            for pair in itertools.combinations(other, 2):
                a, b = X[:, pair].T
                c, d = X[:, [i for i in other if i not in pair]].T
                left, right = a & b, c | d
                put("compose", (left & right) | (X[:, m] & (left | right)))
    offsets = {}
    all_rules = []
    seen = set()
    for label, group in pools.items():
        if group & seen:
            raise ValueError("Equivalent rules across families")
        offsets[label] = [len(all_rules), len(group)]
        seen.update(group)
        all_rules.extend(sorted(group))
    assert len(all_rules) < 65536
    return (
        np.unpackbits(
            np.frombuffer(b"".join(all_rules), dtype="u1").reshape(-1, 32), axis=1, bitorder="little"
        ),
        offsets,
    )


def raw32(rng, n):
    return (rng.random_raw(n) >> 32).astype("uint32")


def rows(rng, n, key, meta):
    out = np.empty((n, 20), dtype=np.uint8)
    lo, size = meta[key]
    # Rejection rather than rounding the last bucket of IDs.
    a = raw32(rng, n)
    cutoff = (2**32 // size) * size
    bad = a.astype("uint64") >= cutoff
    while bad.any():
        a[bad] = raw32(rng, bad.sum())
        bad = a.astype("uint64") >= cutoff
    ids = lo + a % size
    out[:, 0] = ids & 255
    out[:, 1] = ids >> 8
    out[:, 2] = raw32(rng, n) & 7
    out[:, 3] = list(meta).index(key)
    free = np.arange(n)
    while len(free):
        sample = rng.random_raw((len(free), 2)).astype("<u8", copy=False).view("u1")
        repeat = (np.diff(np.sort(sample, axis=1), axis=1) == 0).any(1)
        out[free, 4:] = sample
        free = free[repeat]
    return out


def build_shard(i, meta):
    rng = np.random.PCG64(95100 + i)
    path = SHARDS / f"part-{i:02}.npy"
    tmp = path.with_suffix(".tmp")
    table = np.lib.format.open_memmap(tmp, mode="w+", dtype="uint8", shape=(4, N, 20))
    for level, key in enumerate(LEVELS):
        for j in range(0, N, 65536):
            table[level, j : j + 65536] = rows(rng, min(N - j, 65536), key, meta)
    table.flush()
    del table
    os.replace(tmp, path)
    print(path.name, flush=True)


def small(meta, key, n, seed):
    rng = np.random.PCG64(seed)
    if key == "mix":
        return np.stack([rows(rng, n // 4, k, meta) for k in LEVELS], axis=1).reshape(n, 20)
    return rows(rng, n, key, meta)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def check_shards():
    entries = (DATA / "shards.sha256").read_text().splitlines()
    if len(entries) != 8:
        raise ValueError("Expected eight shards")
    for line in entries:
        digest, name = line.split(maxsplit=1)
        if sha(ROOT / name) != digest:
            raise ValueError(f"Unexpected data: {name}")


def main():
    SHARDS.mkdir(exist_ok=True, parents=True)
    create = "--author" in sys.argv
    if create:
        truth, meta = families()
        print(meta, flush=True)
        np.save(DATA / "truth.npy", truth)
        (DATA / "families.json").write_text(json.dumps(meta, indent=2) + "\n")
        for j, (name, kind, count) in enumerate(
            [
                ("smoke", "mix", 512),
                ("valid", "mix", 4096),
                ("id", "mix", 4096),
                ("parity", "parity", 4096),
                ("count", "count", 4096),
                ("compose", "compose", 4096),
            ]
        ):
            np.save(DATA / (name + ".npy"), small(meta, kind, count, 96000 + j))
    else:
        meta = json.loads((DATA / "families.json").read_text())
    for i in range(8):
        if not (SHARDS / f"part-{i:02}.npy").exists():
            build_shard(i, meta)
    if create:
        (DATA / "shards.sha256").write_text(
            "".join(
                sha(f) + "  " + str(f.relative_to(ROOT)) + "\n"
                for f in sorted(SHARDS.glob("part-*.npy"))
            )
        )
    check_shards()
    print("Verified all eight training shards", flush=True)


if __name__ == "__main__":
    main()
