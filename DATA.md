# C2 数据

[私有数据集](https://huggingface.co/datasets/Anonymoususer2223/flyconcept-c2-v1)固定版本为 `ac48c16df0a82d17a31b9e35a1970a27d418c245`。训练原始表共 320 MiB，8 个分片每片 2,097,152 行。另有轻量验证集、测试集、规则表及校验信息。格式见[数据卡](data/DATASET.md)。

### 默认离线模式

仓库不保留大分片。执行 `bash start.sh check` 会用 prepare.py 和固定 PCG64 随机流在本地生成缺失分片，并按 data/shards.sha256 逐一确认内容。无需登录 HF，也无需联网。不要传递作者维护用的 --author 参数。

### 可选 HF 模式

已拥有该私有数据集读权限并使用自己 HF 登录的接收端，可在根目录执行以下命令，只下载八个大分片。不要将访问令牌放入命令、报告或 Git。

```bash
hf download Anonymoususer2223/flyconcept-c2-v1 --repo-type dataset --revision ac48c16df0a82d17a31b9e35a1970a27d418c245 --include 'data/shards/part-*.npy' --local-dir .
sha256sum -c data/shards.sha256
```

### 八卡如何读

单个分片内部有四层，每层 524,288 行。每卡载入完整 320 MiB 索引，以不同起点和奇数步幅访问。每个完整池配置前 4,096 步，8 张卡各读取不同的 2,097,152 行，合起来遍历全池一次。每个模型同一档只统计这一个配置的覆盖量，不能乘以配置数声称更多独立样本。小池按各自上限循环访问。相同的索引在不同轮次会重新生成输入向量、示范顺序和噪声。

训练、验证、同族测验均使用四个训练规则族，真值表与 compose、parity、count 三个新规则族完全分离。每个情境只采 256 个可能关系向量中的 16 个，八个给示范、另八个只作查询。fly 只更换符号表征，使用 48 个果蝇感觉向量。它们来自上一轮工程的开发库投影，源自 [Janelia MaleCNS](https://male-cns.janelia.org/download/) 和 [DoOR](https://www.nature.com/articles/srep21841)。这里只用作私有模拟研究。HF 只托管合成数据，果蝇特征在私有工程里。未采集真实行为。
