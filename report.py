"""Fixed, complete-case comparisons. Never sort models by observed performance."""

import csv, json, os
import numpy as np
from scipy.stats import t
from experiment import C, METRICS


def paired_interval(delta):
    units = delta.mean(axis=0)
    m = units.mean()
    margin = t.ppf(0.975, len(units) - 1) * units.std(ddof=1) / np.sqrt(len(units))
    return float(m), float(m - margin), float(m + margin)


def fmt(triple):
    return "%+.2f [%+.2f, %+.2f]" % tuple(x * 100 for x in triple)


def summarize(root):
    plan = json.loads((root / "run.json").read_text())
    frozen = json.loads((root / "frozen.json").read_text())
    if plan["signature"] != frozen["signature"]:
        raise ValueError("Incorrect freeze")
    smoke = plan["smoke"]
    n = 16 if smoke else C["test_n"]
    lanes = plan["lanes"]
    goals = frozen["goals"]
    if not smoke and (lanes != 8 or goals != C["steps"][: len(goals)]):
        raise ValueError("Incomplete pairs")
    lines = [
        "# C2 " + ("冒烟检查，禁止作研究结论" if smoke else "课程、数据规模与概念迁移"),
        "",
        f"共同完成档位为 {goals}，每组 {lanes} 个初始化。每种测验含 {n} 个情境。",
        "",
    ]
    primary = None
    if not smoke:
        with np.load(root / "lane0/controls.npz", allow_pickle=False) as f:
            arr = f["values"]
            if (
                arr.shape != (n, 4)
                or str(f["identity"]) != plan["signature"]
                or not np.isfinite(arr).all()
            ):
                raise ValueError("Control records incomplete")
        emp, expected, near, constant = arr.mean(0) * 100
        lines += [
            f"奇偶规则下，常数策略 {constant:.2f}%，已知关系的汉明最近邻 {near:.2f}%，已知关系及规则族的贝叶斯预测实测 {emp:.2f}%，后验期望 {expected:.2f}%。后两类对照看到了模型没有的属性。",
            "",
        ]
    seeds = []
    pairs = []
    levels = []
    overall = []
    for goal in goals:
        summary = {}
        for split in C["test_sets"]:
            by_model = {}
            for name in C["models"]:
                group = []
                for lane in range(lanes):
                    p = root / f"lane{lane}" / name / f"eval{goal}_{split}.npz"
                    with np.load(p, allow_pickle=False) as f:
                        a = f["values"].astype(float)
                        if (
                            list(f["metrics"]) != METRICS
                            or a.shape != (n, len(METRICS))
                            or not np.isfinite(a).all()
                            or a.min() < 0
                            or a.max() > 1
                            or str(f["identity"]) != plan["signature"]
                            or int(f["seed"]) != C["seeds"][lane]
                            or str(f["model"]) != name
                            or str(f["split"]) != split
                            or int(f["step"]) != goal
                        ):
                            raise ValueError(f"Unexpected record {p}")
                        group.append(a)
                        seeds.append(
                            dict(
                                step=goal,
                                split=split,
                                model=name,
                                seed=C["seeds"][lane],
                                parameters=int(f["parameters"]),
                                seconds=float(f["seconds"]),
                                **dict(zip(METRICS, a.mean(0).tolist())),
                            )
                        )
                by_model[name] = np.stack(group)
                means = dict(zip(METRICS, by_model[name].mean((0, 1))))
                overall.append(dict(step=goal, split=split, model=name, **means))
                summary[name, split] = means
                if split == "id":
                    for i, lev in enumerate(["literal", "majority", "clause", "switch"]):
                        levels.append(
                            dict(
                                step=goal,
                                model=name,
                                level=lev,
                                **dict(zip(METRICS, by_model[name][:, i::4].mean((0, 1)))),
                            )
                        )
            comparisons = [(m, "rel_m1") for m in C["models"][1:]]
            comparisons += [
                ("rel_lstm_easy", "rel_lstm"),
                ("rel_transformer_easy", "rel_transformer"),
                ("rel_m1_easy", "rel_transformer_easy"),
                ("rel_m1_easy", "rel_lstm_easy"),
            ]
            for left, right in comparisons:
                delta = by_model[left] - by_model[right]
                for j, k in enumerate(METRICS):
                    d = delta[:, :, j]
                    ci = paired_interval(d)
                    pairs.append(
                        dict(
                            step=goal,
                            split=split,
                            model=left,
                            reference=right,
                            metric=k,
                            mean=ci[0],
                            low=ci[1],
                            high=ci[2],
                            seeds_positive=int((d.mean(1) > 0).sum()),
                        )
                    )
                    if (
                        goal == C["primary_step"]
                        and split == "compose"
                        and k == "unseen"
                        and left == "rel_m1_easy"
                        and right == "rel_m1"
                    ):
                        primary = fmt(ci)
        lines += [
            "## 累计 " + str(goal) + " 步",
            "",
            "| 配置 | 同族 | 新组合规则 | 奇偶 | 计数 | 20% 噪声 | 果蝇 | 新组合规则 J | 新组合规则误伤 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in C["models"]:
            v = [summary[name, sp]["unseen"] for sp in C["test_sets"]]
            v.extend(summary[name, "compose"][k] for k in ("J", "harm"))
            lines.append("| " + name + " | " + " | ".join(f"{x*100:.2f}%" for x in v) + " |")
        lines.append("")
    if not smoke:
        lines[4:4] = [
            "**预定主比较**　"
            + (
                "未达到 4096 步，不能判定。"
                if primary is None
                else "4096 步新组合规则未示范准确率，从易到难减交错混合为 " + primary + " 个百分点。"
            ),
            "",
        ]
    lines += [
        "前六列是未示范属性组合的准确率。J 要求同时满足多项行为条件，误伤越低越好。noise、fly 与 parity 使用配对任务。计算成本和模型大小不同。",
        "先按情境平均八种子差，再跨情境计算配对 95% t 区间。结论限于固定模型和规则库。次要比较未校正，不能用最高一行代替预定比较。",
        "",
        "[逐种子数据](seeds.csv) · [配对差](paired.csv) · [全部均值](summary.csv) · [四层结果](levels.csv)",
    ]
    for file, table in [
        ("seeds.csv", seeds),
        ("paired.csv", pairs),
        ("summary.csv", overall),
        ("levels.csv", levels),
    ]:
        with open(root / (file + ".tmp"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        os.replace(root / (file + ".tmp"), root / file)
    (root / "report.tmp").write_text("\n".join(lines) + "\n")
    os.replace(root / "report.tmp", root / "report.md")
