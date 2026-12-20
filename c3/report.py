"""Locked paired C3 analysis. Only summary() following a common frozen milestone."""

import csv, json, math
import numpy as np
from scipy.stats import t
from run import CONFIG as C, verify, write

MET = C["metrics"]
ALL = C["models"] + C["controls"]
CONTRAST = ["hard"] + C["controls"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_controls(root, split, plan):
    with np.load(root / "lane0" / f"controls_{split}.npz", allow_pickle=False) as f:
        a = f["values"].astype(float)
        check(
            list(f["names"]) == C["controls"]
            and str(f["split"]) == split
            and list(f["metrics"]) == MET
            and str(f["identity"]) == plan["signature"]
            and a.shape == (len(C["controls"]), 16 if plan["smoke"] else C["test_n"], len(MET))
            and ((a >= 0) & (a <= 1)).all(),
            f"bad controls {split}",
        )
        return a


def collect(root, plan, goals):
    seedrows = []
    means = []
    table = {}
    for split in C["test_sets"]:
        controls = load_controls(root, split, plan)
        for step in goals:
            for model in ALL:
                a = []
                for i, seed in enumerate(C["seeds"][: plan["lanes"]]):
                    if model in C["controls"]:
                        X = controls[C["controls"].index(model)]
                        seconds = None
                        params = 0
                    else:
                        path = root / f"lane{i}" / model / f"eval{step}_{split}.npz"
                        with np.load(path, allow_pickle=False) as f:
                            X = f["values"].astype(float)
                            seconds = float(f["seconds"])
                            params = int(f["parameters"])
                            check(
                                X.shape == (16 if plan["smoke"] else C["test_n"], len(MET))
                                and list(f["metrics"]) == MET
                                and str(f["identity"]) == plan["signature"]
                                and (
                                    int(f["step"]),
                                    str(f["split"]),
                                    str(f["model"]),
                                    int(f["seed"]),
                                )
                                == (step, split, model, seed)
                                and ((X >= 0) & (X <= 1)).all()
                                and params > 0
                                and 0 < seconds < math.inf,
                                str(path),
                            )
                    a.append(X.mean(0))
                    seedrows.append(
                        dict(
                            step=step,
                            split=split,
                            model=model,
                            seed=seed,
                            parameters=params,
                            seconds=seconds,
                            **dict(zip(MET, a[-1])),
                        )
                    )
                table[step, split, model] = np.stack(a)
                means.append(
                    dict(step=step, split=split, model=model, **dict(zip(MET, np.mean(a, 0))))
                )
    return seedrows, means, table


def analyze(table, step, formal):
    # Intervals are across training seeds, not pooled task rows or fixed-rule copies.
    combined = {m: (table[step, "duration", m] + table[step, "order", m]) / 2 for m in ALL}
    n = len(combined["both"])
    if formal:
        check(n == 8, "requires all 8 seeds")
    crit = t.ppf(1 - 0.05 / 27, n - 1) if formal else None
    rows = []
    passed = True
    miss = False
    for name in ALL[1:]:
        diff = combined["both"] - combined[name]
        for j, key in enumerate(MET):
            v = diff[:, j]
            mu = v.mean()
            margin = crit * v.std(ddof=1) / np.sqrt(n) if formal else None
            guard = name in CONTRAST and key in ("J", "harm", "null_wrong")
            lower = upper = None
            if guard and formal:
                if key == "J":
                    lower = mu - margin
                    miss |= bool(mu < 0.02)
                    passed &= bool(mu >= 0.02 and lower > 0)
                else:
                    upper = mu + margin
                    miss |= bool(mu > 0.01)
                    passed &= bool(upper <= 0.01)
            rows.append(
                dict(
                    step=step,
                    baseline=name,
                    metric=key,
                    delta=mu,
                    lower=lower,
                    upper=upper,
                    **{f"seed_{s}": x for s, x in zip(C["seeds"], v)},
                )
            )
    label = ("PASS" if passed else "FAIL" if miss else "INCONCLUSIVE") if formal else "SMOKE_ONLY"
    return label, rows, combined


def dump(root, name, rows):
    out = root / (name + ".csv")
    with out.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".tmp").replace(out)


def summarize(root):
    plan = json.loads((root / "run.json").read_text())
    frozen = json.loads((root / "frozen.json").read_text())
    smoke = plan["smoke"]
    goals = frozen["goals"]
    check(
        plan["signature"] == verify() == frozen["signature"]
        and goals
        and goals == ([4] if smoke else C["steps"][: len(goals)])
        and (smoke or plan["lanes"] == 8),
        "invalid seal",
    )
    seeds, means, table = collect(root, plan, goals)
    lines = ["# C3 局部可塑性实验", "", f"封存档位 {goals}，训练种子数 {plan['lanes']}。"]
    result = "SMOKE_ONLY" if smoke else "PRIMARY_INCOMPLETE"
    comparisons = []
    for step in goals:
        status, rows, combined = analyze(table, step, not smoke)
        comparisons.extend(rows)
        if step == C["primary_step"] and not smoke:
            result = status
        if step != C["primary_step"] or smoke:
            continue
        lines += [
            "",
            "## 4096 步主档",
            "",
            "表中均为百分比，主列等权合并时长与顺序两项。噪声列等权合并两个 20% 翻转条件。",
            "",
            "|模型|时长 J|顺序 J|主 J|一次改选|恢复|持久|误伤↓|未变错误↓|噪声 J|感知 J|果蝇输入 J|新组合未示范|",
            "|---|" + "---:|" * 12,
        ]
        for m in ALL:

            def v(k, j="J"):
                return table[step, k, m][:, MET.index(j)].mean()

            a = combined[m].mean(0)
            nums = [
                v("duration"),
                v("order"),
                a[0],
                a[2],
                *a[4:8],
                (v("noisy_duration") + v("noisy_order")) / 2,
                v("percept"),
                v("fly"),
                v("compose", "unseen"),
            ]
            lines += ["|" + m + "|" + "".join(f"{num*100:.2f}|" for num in nums)]
        lines += [
            "",
            "## 配对差和保护上界",
            "",
            "单位为百分点。界限基于八个种子和固定题库，27 个单侧 t 界作 Bonferroni 校正。",
            "",
            "|相对模型|J 差|J 下界|误伤差上界|未变错误差上界|",
            "|---|---:|---:|---:|---:|",
        ]
        for name in CONTRAST:
            a = {r["metric"]: r for r in rows if r["baseline"] == name}
            lines += [
                "|"
                + name
                + "|"
                + "".join(
                    f"{x*100:+.2f}|"
                    for x in (
                        a["J"]["delta"],
                        a["J"]["lower"],
                        a["harm"]["upper"],
                        a["null_wrong"]["upper"],
                    )
                )
            ]
        u = {k: combined[k][:, 0].mean() for k in ALL}
        lines += [
            "",
            f"以 hard 为参照，单独增加读取门 {100*(u['read']-u['hard']):+.2f} 点，单独增加证据衰减门 {100*(u['erase']-u['hard']):+.2f} 点，两门交互差 {100*(u['both']-u['read']-u['erase']+u['hard']):+.2f} 点。",
        ]
        lines += [
            "",
            "## 训练开销",
            "",
            "同一档位所有卡的累计训练更新用时中位数，含在线合成，未计验证、排队与读盘。K 系列无需优化。",
            "",
            "|模型|共享参数|单卡用时中位数（秒）|单卡情境每秒|",
            "|---|---:|---:|---:|",
        ]
        for name in C["models"]:
            sel = [
                r
                for r in seeds
                if r["model"] == name and r["step"] == step and r["split"] == "duration"
            ]
            sec = np.median([r["seconds"] for r in sel])
            lines.append(f"|{name}|{sel[0]['parameters']}|{sec:.2f}|{step*C['batch']/sec:.1f}|")
    lines += [
        "",
        "## 锁定判决",
        "",
        {
            "SMOKE_ONLY": "仅验证程序链路，不能用于性能判断。",
            "PRIMARY_INCOMPLETE": "未到共同主档，主结论未完成。",
            "PASS": "达到本次筛查标准。",
            "FAIL": "至少一项均值未达到筛查门槛。",
            "INCONCLUSIVE": "点估计达标，区间证据不足。",
        }[result],
        "",
        "固定规则跨种子重复列出以配对，只计算一次。指标越大越好，误伤和未变错误越低越好。训练有外层答案监督。果蝇条件只替换输入，未验证动物行为、跨图迁移或真实生命期安全。其余档位均为探索结果，含负结果。",
    ]
    dump(root, "seeds", seeds)
    dump(root, "summary", means)
    dump(root, "paired", comparisons)
    write(
        root / "decision.json",
        dict(status=result, goals=goals, primary=C["primary_step"], signature=plan["signature"]),
    )
    tmp = root / "report.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "report.md")
