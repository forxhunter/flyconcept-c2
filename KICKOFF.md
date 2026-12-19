# RESTART HERE

先读 [AGENT.md](AGENT.md)。C2 独立执行，单节点八张 H100。新任务使用下面的验收入口。无需下载其他项目或提供 HF 凭据。

1. 按 [T101](tasks/T101.md) 选好环境，固定持久目录 `C2_OUT`，默认是仓库下的 results。先查队列及 `bash health.sh status`。已有作业只监控，已有结果只验收。同一目录不重复提交。没有运行中的作业时才更新代码。
2. **只选一个入口**。Slurm 从仓库根目录执行 `sbatch verified.slurm`，分区、账户、八卡资源参数按集群设置。已在分配好的八卡节点持久会话则执行 `bash health.sh run`。自动按预检、T101、深度验收、T102、交付验收执行，出错停止。不要另跑旧入口或再启动八个副本。
3. 回报作业号、实际卡型、目录和阶段。排队查 `squeue -j 作业号`，作业输出在 c2-作业号.log。另开会话使用相同目录和环境，执行 `bash health.sh status`。首批模型到 200 步后确认进展，500 步存档落盘后执行 `bash health.sh deep`。无需等完整训练结束才发现异常。
4. 正式训练最多 56 小时，含评估通常最多 60 小时。按 [T102](tasks/T102.md) 恢复和交付。查看日志末尾 `PASS COMPLETE` 和数据量判读，或单独执行 `bash health.sh final`。返回中文报告、配套表格、验收输出与原始目录。保留未完成档位及异常。

|状态|含义和动作|
|---|---|
|NOT_STARTED，退出 2|所查目录没有正式运行记录。先查队列、C2_OUT、预检日志和 T101|
|WARMUP_OR_TRANSITION，退出 2|正在初始化、换模型或首个存档待写。等下一次进度再查|
|PASS SMOKE_ONLY|仅小样本链路通过，尚不能宣布正式训练运行|
|RUNNING 或 EVALUATING，退出 0|分卡查看模型、步数、损失、更新时间及速度。deep 在训练有存档后还显示 Adam_step|
|STOPPED、STALE、EXPIRED，退出 3|管理器停工、单卡久无新事件或超时。查对应 T101 或 T102 下的 lane编号.log，禁止盲目重提|
|FAIL，退出 4|检查器发现输入、优化器、结果或环境错误，带上首个错误回报。其他非零退出也需查日志|
|PASS COMPLETE|已封存档通过检查。PRIMARY_INCOMPLETE 表示没有主比较，INSUFFICIENT_COVERAGE 表示无法判断数据量|

[训练情境与验收病例](QUALITY.zh.md) · [实验设计](PROTOCOL.zh.md) · [数据](DATA.md) · [本地记录](evidence/README.md)
