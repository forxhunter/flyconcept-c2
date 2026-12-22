# C9E3 长期记忆写入实验 · 8 × H200

检验模型能否等到第二次证据再写入长期记忆，同时在真正改变时及时更新。实验覆盖 6 种判断规则的 30 个合成变体，每个变体搭配 8 种背景。32 种方法展开为 94 组配置，首轮用 8 个配对种子，共 752 个训练任务。每种规则完整留出一个变体。模型封存后才计算正式成绩。

[数据划分和泄漏防护](C9E3/DATA.zh.md) · [方法与损失选择](C9E3/JUSTIFICATION.zh.md) · [训练配置](C9E3/matrix.csv) · [验机和统计判据](C9E3/README.zh.md)

## 在 Slurm 登录节点启动

在有 GitHub 访问权限的持久共享目录执行。先加载计算节点可用的 Python 3.10+、PyTorch CUDA、NumPy 环境。需要 Git、已登录 github.com 的 gh、Bash、flock、sha256sum、sbatch 和 squeue。GitHub 账号需能写入私有仓库、发布 Release 和创建 Issue。登录节点需允许长时间后台进程和访问 GitHub。

默认申请单节点 8 张完整 H200、32 核、64 小时墙钟。建议 128 GiB 主存、200 GiB 可用磁盘，启动至少需要 100 GiB。如果集群需要指定账户、分区或时限，预先设置 SBATCH_ACCOUNT、SBATCH_PARTITION 或 SBATCH_TIMELIMIT。保留包内文件原样。

```bash
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' clone --depth 1 -b c9e3-48h https://github.com/forxhunter/flyconcept-c2.git fly-c9e3 && cd fly-c9e3 && bash submit.sh
```

只执行一次。根目录脚本会校验压缩包和源码、检查私有仓库权限、后台提交并等待作业。无需重复执行包内的手动提交步骤。请查看 `cat job.id` 和 `tail delivery.log` 确认调度系统已接收，只有后台进程号还无法确认提交成功。请保持此目录和后台进程可用。

## 运行和回传

- 用 `bash C9E3/start.sh status` 检查每卡进度。验机时任一卡平均利用率低于 90% 会中止。正式训练每路至少 48 小时，另需满足最低卡利用率折算的时长条件。评估和打包另计。已做 3090 小规模验证，实际 H200 吞吐和总用时待测。
- 成功后，登录节点将审计结果包和 SHA-256 文件上传到本私有仓库的预发布版本，回下载比对结果包，随后创建 Issue 提醒 @forxhunter。权重和原始轨迹留在集群。失败时尝试发 Issue。GitHub 授权失效、网络中断或后台进程被终止时，通知可能无法送出。
- 若调度超时或被抢占，确认旧作业已退出且没有活动监听进程，回到同一目录执行 `bash submit.sh` 续跑。若 squeue 已无法查询历史作业，先用 sacct 核实已结束，再将 job.id 改名留存。
- 若已有完整结果包且仅回传失败，恢复 GitHub 登录和网络后在仓库根目录执行 `bash submit.sh --return "$(cut -d';' -f1 job.id)"`。检查 `C9E3/output/delivered` 以及 GitHub Release 和 Issue。
