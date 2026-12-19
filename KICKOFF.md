# RESTART HERE

请从仓库根目录执行 C2，一次提交，按顺序完成 T101 和 T102。先读 [AGENT.md](AGENT.md)。这是独立扩展，不需要把 C1 的模型或数据放进来，也不改写原研究。默认数据可以离线恢复。任务预算为单节点 8 张 H100，正式训练最多 56 小时，训练和评估合计最多 60 小时。

1. 先确认是否已有同一任务或上次结果。保持相同持久目录 `C2_OUT`，默认目录为当前项目下的 results。已有任务正在运行，只查状态。有 T102/COMPLETE 则核对后回报，不重复提交。
2. 按 [T101](tasks/T101.md) 准备含 CUDA PyTorch 的 Python 环境。若有 Slurm，在根目录执行一次 `sbatch job.slurm`，可通过 sbatch 参数指定必要的分区、账户和八卡资源名。不要用 8 个 sbatch 或 8 个 torchrun 启动此脚本。
3. 若已经获得一台八卡节点的持久会话，改用下面的三条命令。与 Slurm 方案二选一，任一步失败即停止。

```bash
set -euo pipefail
bash start.sh check
bash start.sh smoke
bash start.sh launch
```

4. 回报作业号、实际卡型、状态和输出路径。按 [T102](tasks/T102.md) 监控和恢复。输出目录下的 T102/report.md 为最终中文报告。等待完整结果，不能仅凭提交回执判定完成。

[实验设计](PROTOCOL.zh.md) · [数据与来源](DATA.md) · [19 组配置](matrix.csv) · [本地检查](evidence/README.md)
