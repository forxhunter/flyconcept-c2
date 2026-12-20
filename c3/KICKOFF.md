# RESTART HERE · C3 单机 8×H100

本轮只跑 C3。必须保留完整仓库，所有命令都从**仓库根目录**执行。根目录的旧启动器会跑另一项实验。接收端请先读 [运行约定](AGENT.md) 和 [冻结方案](PLAN.zh.md)。[可直接转交的短指令](PROMPT.md) 与 [本地小试](evidence/README.zh.md) 单独保存。

## 1　准备同一份代码、环境和持久目录

首次获取仓库用已有 GitHub 账户的读权限。已有副本仅在没有在跑任务、工作区干净时切换到 main 并执行 `git pull --ff-only`。恢复中断作业时沿用原提交、环境和绝对路径，跳过更新。

```bash
git clone --branch main https://github.com/forxhunter/flyconcept-c2.git
cd flyconcept-c2
git rev-parse HEAD
```

在 Linux 集群启用已有 CUDA PyTorch 环境，建议 PyTorch 2.6 以上。需要 NumPy 和 SciPy，版本范围见根目录 requirements.txt。已验证的本地版本为 PyTorch 2.11.0+cu130、NumPy 2.4.4、SciPy 1.17.1，仅测试了 CPU 路径。缺少依赖时可在独立环境中用 `python3 -m pip install -r requirements.txt` 补齐后两项。保持 Python 断言开启。需要 bash、flock、sha256sum、tar 和支持文件锁、原子替换的可写持久磁盘，建议预留 10 GiB。提交目录、解释器和输出目录须在计算节点可见。

```bash
export PYTHON="$(command -v python3)"
export C3_OUT="$PWD/c3/results"
"$PYTHON" -c 'import torch,numpy,scipy; print(torch.__version__, torch.version.cuda, numpy.__version__, scipy.__version__)'
(cd c3 && sha256sum --quiet -c MANIFEST.sha256 PLAN.sha256)
```

可将 C3_OUT 换成专用持久目录的绝对路径。监控和恢复须导出同一值。首次不要拿旧 C2 的目录复用。仓库自带固定题库，启动时会离线生成缺失的 8 个分片到 `data/shards/`，逐片核对原始 SHA-256。无需登录 Hugging Face，无需在提示词或日志中传递任何令牌。若已持有原版分片可直接复用。详见[数据和机制](DESIGN.zh.md)。

## 2　只提交一次

Slurm 用户在仓库根目录运行以下命令。可按本地集群要求用 sbatch 参数指定账户、分区或 GPU 资源名，保持单节点、8 张 H100、一个管理进程、16 CPU 和 63 小时的申请。

```bash
sbatch c3/verified.slurm
```

若已经在有八张专用 H100 的计算节点内，直接运行 `bash c3/start.sh run`，保持管理进程存活。两种启动方式只用一种。无需 torchrun 或额外启动八个作业。程序会依次完成以下工作。

1. 重建并校验数据，检查任务构造、因果性、断点恢复、故障检测和判决逻辑，输出 `PASS PREFLIGHT`。
2. T301 在 8 张 H100 上分别给 8 个模型各跑 4 步，使用真实训练池和批量 512，评估使用 16 条试跑题。验收进程分配、显存、梯度、权重、优化器、逐题成绩和摘要一致性。通过后写入 `T301/accepted.json`。仅有 `SMOKE_ONLY` 不能报训练成功。
3. T302 重新初始化八个独立种子，开始计时。每卡交替推进相同的八个模型至各档。训练至多 56 小时或 524288 步，含评估共 60 小时，停机也计时。仅评估所有卡、所有模型共同完成的档位。4096 为唯一主档。申请时间包含前置检查和打包余量，任务可提前结束。
4. 自动深度复核并生成 `$C3_OUT/C3-report.tar.gz`。保留原始目录和日志。

## 3　判断有没有跑起来、有没有跑对

Slurm 先用 `squeue -j JOBID` 区分排队和运行，查看根目录 `c3-JOBID.log`。进入 T302 后，看两次状态和首次深度验收。

```bash
bash c3/start.sh status
bash c3/start.sh deep
```

每 100 步记录一次进度。至少两次连续进度才可确认在推进。每 500 步、档位结束或约 180 秒存检查点。在首次检查点后执行 deep，核对权重变化、Adam 步数和梯度矩。建议在正式运行约 200 步和 500 步分别回报一次。若检查恰逢切换模型，稍后复查。

|状态或退出码|解释与操作|
|---|---|
|2，NOT_STARTED、WARMUP_OR_TRANSITION、T301 已结束|核对排队、路径及启动日志。等待下一次进度。看到 T302/run.json 才算进入正式阶段。|
|0，RUNNING、EVALUATING|看八路进度、耗时和阶段。不要把只读检查的成功当作科研结果。|
|3，STALE、STOPPED、EXPIRED|约 600 秒无事件、进程锁丢失或预算耗尽等。先核对调度器及对应的 T302/laneN.log 或 T301/laneN.log，禁止盲目重复提交。|
|4，FAIL 或启动器非零退出|核对第一个异常、分片、环境与检查点身份。保留现场，不能绕过验收。|
|0，PASS COMPLETE|产物完整。另读 decision.json 的科研判决。|

单个进程每阶段最多尝试三次。若被抢占，确认原作业已停止且锁释放后，在原环境和原路径重复第 2 步。若 T302 总时间已耗尽且仍有评估待补，在同样的八卡分配内执行 `bash c3/start.sh finish`。仅允许一次额外两小时评估，不延长训练。没有任何共同档位时报告未完成，不拼接子集。已完成但仅缺报告包，可用 `bash c3/start.sh final` 复核并重新打包。

## 4　回传

交付报告包、提交号、作业号、起止时间、八卡型号、T301 验收、T302 共同档位、科研判决、异常及恢复记录。包内含 report.md、seeds.csv、summary.csv、paired.csv、decision.json、run.json、frozen.json、COMPLETE。无法附包时在原会话贴完整报告和授权目录位置。检查点、逐题数据及日志保留在原持久目录。

`PASS` 仅表示达成本轮筛查，`FAIL` 是均值未过线，`INCONCLUSIVE` 是区间证据不足，`PRIMARY_INCOMPLETE` 是未达主档。均应如实回传。
