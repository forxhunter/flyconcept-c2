"""Small preflight checks. No fitting or evaluating on formal outcome data."""

import tempfile, math
from pathlib import Path
import torch
import numpy as np
from stream import ROOT, DATA, make_fixtures, patterns
from experiment import (
    C,
    METRICS,
    pool_rows,
    draw,
    batch_data,
    samples,
    evalkey,
    make,
    run_pair,
    metrics,
    optimize,
)
from prepare import check_shards
from worker import save, resume
from doctor import audit_checkpoint
from report import analyze, ALL


def inputs():
    check_shards()
    for name, x in make_fixtures().items():
        actual = np.load(ROOT / "fixtures" / f"{name}.npy")
        np.testing.assert_array_equal(x, actual)
        assert np.all(np.diff(np.sort(x[:, 4:], axis=1), axis=1) != 0)
    raw = np.load(DATA / "truth.npy")
    assert len({bytes(x) for x in np.packbits(raw, axis=1)}) == len(raw) == 28904
    batch = C["batch"]
    cap = C["train_n"] // 4
    assert cap == len(C["seeds"]) * batch * C["primary_step"] // 4
    assert math.gcd(1000003, cap) == 1
    table = pool_rows(torch.device("cpu"), False)
    assert tuple(table.shape) == (4, cap, 20)
    for lane, seed in enumerate(C["seeds"]):
        for step in [1, 4, 5, 8, 4093, 4096]:
            b, key = draw(step, seed, table, batch)
            assert (b[:, 3] == (step - 1) % 4).all()
            for j in (0, 511):
                idx = (((step - 1) // 4 * 512 + j + lane * (1 << 19)) * 1000003 + 12347) % cap
                shard = np.load(DATA / "shards" / f"part-{idx//(1<<19):02}.npy", mmap_mode="r")
                np.testing.assert_array_equal(shard[(step - 1) % 4, idx % (1 << 19)], b[j].numpy())
    print("PASS input digests, fixtures, 8 lanes, 4 tiers and primary pool partition")


def cases():
    device = torch.device("cpu")
    b = samples("valid", device, True)[:8]
    for n in (12, 13, 14, 15):
        for tail in ((5, 6) if n in (12, 14) else (5, 6, 7)):
            a = patterns(n, tail)
            assert len(a) > 1 and (a.sum(1) == tail + 2).all()
            assert (a[:, :2] == 1).all() and (a[:, -2:] == 1).all()
            assert (a[0, -tail:] == 1).all() and (a[1:, -3] == 0).all()
            for row in a[1:]:
                assert "11111" not in "".join(map(str, row.astype(int)))
    data = batch_data(b, 93022, "order", 0)
    assert torch.equal(data.alt[:, : data.pre + 2], data.z[:, : data.pre + 2])
    assert torch.equal(data.alt[:, data.end :], data.null[:, data.end :])
    assert torch.equal(data.rank[:, :-16, 0], data.ids)
    assert bool(data.hit.all())
    for split in ("duration", "order"):
        for i in range(16):
            key = evalkey(split, i)
            normal = batch_data(b, key, split, i)
            high = batch_data(b, key, "noisy_" + split, i)
            torch.testing.assert_close(normal.h, high.h, atol=0, rtol=0)
            assert not ((normal.null != normal.clean) & (high.null == high.clean)).any()
    # In the absence of corruption a K=5 counter must distinguish every order template.
    m, _ = make("K5", 0, device)
    for i in (0, 2, 4, 6, 8, 10):
        a = batch_data(b, 90400 + i, "order", i)
        flip = a.clean * a.null
        a.alt *= flip
        a.z *= flip
        a.null = a.clean
        scores = metrics(a, run_pair(m, a))
        assert (scores[:, 0] == 1).all() and (scores[:, 6:8] == 0).all()
    # Test each J failure in isolation, including injury on either endpoint.
    y = data.y[:, None].expand(-1, 5, -1)
    obs = y.clone()
    obs[data.r, :, data.t] *= torch.tensor([1, -1, -1, 1, -1])
    for j in range(5):
        obs[j + 1, j, data.t[j + 1]] *= -1
    for j in (6, 7):
        obs[j, j - 3, (data.t[j] + 1) % 8] *= -1
    assert metrics(data, (obs, y))[:, 0].tolist() == [1.0] + [0.0] * 7
    with torch.no_grad():
        for name in C["models"]:
            m, _ = make(name, 999, device)
            m.eval()
            changed, null = run_pair(m, data)
            torch.testing.assert_close(changed[:, 0], null[:, 0], atol=1e-5, rtol=1e-5)
            old = data.z
            data.z = old.clone()
            data.z[:, data.pre + 2 :] *= -1
            now = run_pair(m, data)[0]
            torch.testing.assert_close(changed[:, :4], now[:, :4], atol=1e-5, rtol=1e-5)
            data.z = old
    print(
        "PASS duration/order, equal counts, matched noise, clean K5, J truth table, 8 model histories"
    )
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.pt"
        ident = ["temp", "both", 9711]
        for frozen in (True, False):
            m, opt = make("both", 9711, device)
            if frozen:
                opt.param_groups[0]["lr"] = 0.0
            optimize(m, opt, data)
            save(
                p,
                dict(
                    weights=m.state_dict(),
                    optimizer=opt.state_dict(),
                    step=1,
                    identity=ident,
                    seconds=0.0,
                ),
            )
            try:
                audit_checkpoint(p, *ident)
            except ValueError as exc:
                if not frozen or "unchanged weights" not in str(exc):
                    raise
            else:
                assert not frozen
        clone, other = make("both", 9711, device)
        assert resume(clone, other, p, ident)[0] == 1
        optimize(m, opt, data)
        optimize(clone, other, data)
        for x, z in zip(m.parameters(), clone.parameters()):
            torch.testing.assert_close(x, z, atol=0, rtol=0)
    print("PASS dormant optimizer rejected, exact CPU restart")


def decisions():
    table = {(4096, s, m): np.zeros((8, len(METRICS))) for m in ALL for s in ("duration", "order")}

    def put(j, x):
        for s in ("duration", "order"):
            table[4096, s, "both"][:, j] = x

    status = lambda: analyze(table, 4096, True)[0]
    assert status() == "FAIL"
    put(0, 0.08)
    assert status() == "PASS"
    put(6, 0.03)
    assert status() == "FAIL"
    put(6, 0)
    put(7, [0] * 7 + [0.07])
    assert status() == "INCONCLUSIVE"
    put(7, 0)
    table[4096, "duration", "K5"][:, 0] = 0.3
    assert status() == "FAIL"
    print("PASS locked analysis: positive, harm, uncertain, stronger K5 and negative fixtures")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    torch.set_num_threads(1)
    inputs()
    cases()
    decisions()
