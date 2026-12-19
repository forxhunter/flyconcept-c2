"""Fast reference cases. Uses smoke examples and a few paired training inputs, never test scores."""

import tempfile
from pathlib import Path
import numpy as np
import torch
from experiment import C, DATA, data, episode, loss, metrics
from worker import make, save, resume, generator
from curriculum import draw, pool_rows, plan


def check(ok, name):
    if not ok:
        raise ValueError(name)


def test_draw():
    table = pool_rows(torch.device("cpu"), False)
    base = C["seeds"][0]
    # Cell and byte layout checked against the file, independently of batching code.
    for lane, seed in enumerate(C["seeds"]):
        first, g = draw("rel_m1", 1, seed, table, 512)
        idx = ((lane * (1 << 19)) * 1000003 + 12347) % (1 << 22)
        src = np.load(DATA / "shards" / f"part-{idx//(1<<19):02}.npy", mmap_mode="r")
        np.testing.assert_array_equal(first[0].numpy(), src[0, idx % (1 << 19)])
    check(len(torch.unique(first[:, 3])) == 1, "wrong difficulty")
    # Most challenging tier, first batch of first cycle. All orders must
    # preserve both specifications and rendered stochastic views.
    ref = None
    for model in ["rel_m1", "rel_m1_easy", "rel_m1_reverse", "rel_m1_spaced"]:
        step = next(s for s in range(1, 1025) if plan(model, s) == (3, 0))
        rows, g = draw(model, step, base, table, 8)
        values = (rows, *episode(rows, g))
        if ref is not None:
            check(
                all(torch.equal(a, b) for a, b in zip(values, ref)),
                model + " paired input mismatch",
            )
        ref = values
    x, z, n, y, t = ref[1:]
    cells = ref[0][:, 4:]
    eq = (x[:, 32:, ::2] == x[:, 32:, 1::2]).all(-1)
    check(torch.equal((eq * (2 ** torch.arange(8))).sum(-1), cells), "symbol rendering")
    a = ref[0].numpy()
    codes = np.load(DATA / "truth.npy")
    answers = codes[(a[:, 0] + 256 * a[:, 1])[:, None], a[:, 4:]].astype(float) * 2 - 1
    np.testing.assert_array_equal(y.numpy(), answers)
    expected = torch.zeros_like(n, dtype=torch.bool)
    expected[:, 16:24] = True
    check(torch.equal(z != n, expected), "reversal must change exactly eight feedback products")
    s = x[:, :32].reshape(8, -1, 32)
    check(
        not ((s[:, :, None] == x[:, 32:].reshape(8, 1, -1, 32)).all(-1)).any(),
        "support/query symbols overlap",
    )
    print("PASS data: 8 file offsets, 4 paired orders, rendered symbols, labels and reversal")


def test_scoring():
    y = torch.ones(8, 16)
    target = torch.zeros(8, dtype=torch.long)
    null = y[:, None].expand(-1, 5, -1)
    probe = null.clone()
    probe[:, [1, 2, 4], 0] = -1
    for k in range(5):
        probe[k + 1, k, 0] *= -1
    probe[6, 3, 1] = -1
    probe[7, 4, 1] = -1
    result = metrics(probe, null, y, target)
    check(result[:, 7].tolist() == [1.0] + [0.0] * 7, "J truth table")
    check(result[:, 6].tolist() == [0.0] * 6 + [1.0, 1.0], "injury truth table")
    probe[0, 0, 8:12] *= -1
    check(metrics(probe, null, y, target)[0, 0] == 0.5, "unseen denominator")
    print("PASS score: all seven individual failure modes and the all-pass case")


def test_canary():
    device = torch.device("cpu")
    rows = data("smoke", device)[:16]
    x, z, n, y, t = episode(rows, generator(device, 456))
    for name in ["rel_m1", "rel_transformer", "rel_lstm", "rel_gru", "rel_vote", "flat_m1"]:
        model, opt = make(name, 5201, device)
        model.eval()
        with torch.no_grad():
            before = model(x, z)
            changed = x.clone()
            changed[:, 18:24] = 0
            bit = z.clone()
            bit[:, 18:24].neg_()
            torch.testing.assert_close(
                before[:, :4], model(changed, bit)[:, :4], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(before[:, 0], model(x, n)[:, 0], atol=1e-5, rtol=1e-5)
            changed = x.clone()
            changed[:, 33:] = 0
            torch.testing.assert_close(
                before[:, :, 0], model(changed, z)[:, :, 0], atol=1e-5, rtol=1e-5
            )
    print("PASS causality: six architectures, future changes, branch isolation and private probes")
    model, opt = make("rel_m1", 5201, device)

    def step(net, optimizer):
        optimizer.zero_grad(set_to_none=True)
        value = loss(net(x, z), y, t)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), C["clip"])
        check(0 < float(norm) < float("inf"), "zero or nonfinite gradient")
        optimizer.step()
        return value.item()

    from doctor import audit_checkpoint

    @torch.no_grad()
    def routes():
        h = model.encoder(x)
        a = torch.nn.functional.normalize(h[:, 32:], dim=-1)
        b = torch.nn.functional.normalize(h[:, :8], dim=-1)
        return (
            (a @ b.transpose(1, 2))
            .argsort(dim=-1, descending=True, stable=True)[:, :, :2]
            .sort(-1)
            .values
        )

    before = routes()
    first = step(model, opt)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "saved.pt"
        ident = ["canary", "rel_m1", 5201]

        def record(net, optimizer):
            save(
                p,
                dict(
                    weights=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    identity=ident,
                    step=1,
                    seconds=0.0,
                ),
            )

        stopped, zero = make("rel_m1", 5201, device)
        zero.param_groups[0]["lr"] = 0.0
        step(stopped, zero)
        record(stopped, zero)
        try:
            audit_checkpoint(p, *ident)
        except ValueError as exc:
            if "unchanged weights" not in str(exc):
                raise
        else:
            raise AssertionError("silent no-op optimizer accepted")
        record(model, opt)
        check(audit_checkpoint(p, *ident) == 1, "active checkpoint")
        print("PASS audit: genuine update accepted, zero-lr Adam step rejected")
        other, second = make("rel_m1", 5201, device)
        check(resume(other, second, p, ident)[0] == 1, "checkpoint step")
        step(model, opt)
        step(other, second)
        check(
            all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters())),
            "resume mismatch",
        )
    for _ in range(10):
        step(model, opt)
    with torch.no_grad():
        last = loss(model(x, z), y, t).item()
    changed = (before != routes()).any(-1).float().mean().item()
    print(
        f"INFO M1 fixed batch loss {first:.6f} -> {last:.6f} after 12 steps, top-2 set changed {changed:.1%}"
    )
    print("PASS restart: identical next CPU update")
    fixed, optimizer = make("rel_m1", 5201, device)
    fixed.encoder.requires_grad_(False)
    for _ in range(12):
        step(fixed, optimizer)
    with torch.no_grad():
        control = loss(fixed(x, z), y, t).item()
    print(f"INFO M1 frozen encoder control after 12 steps: {control:.6f}")
    smooth, optimizer = make("rel_lstm", 5201, device)
    start = step(smooth, optimizer)
    for _ in range(11):
        step(smooth, optimizer)
    with torch.no_grad():
        end = loss(smooth(x, z), y, t).item()
    check(end < start * 0.99, f"LSTM positive control did not learn: {start} -> {end}")
    print(f"PASS fixed batch LSTM positive control: {start:.6f} -> {end:.6f} after 12 steps")


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_draw()
    test_scoring()
    test_canary()
