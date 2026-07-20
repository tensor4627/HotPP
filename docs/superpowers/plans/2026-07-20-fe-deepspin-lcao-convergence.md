# Fe DeePSPIN LCAO 短程收敛测试实施计划

> **供执行代理使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或
> `superpowers:executing-plans`，按任务逐项实施本计划。所有步骤使用复选框跟踪。

**目标：** 在单张 RTX 4070 SUPER 上，用 LCAO Fe16 的 4500/500 固定划分完成最多
500 step 的 HotPP `spinmiao` 四目标训练，并产出可判断收敛趋势的中文总结。

**架构：** 所有实验文件放在被 Git 忽略的
`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/` 中；原始 DeePMD 数据通过绝对路径
原地读取。训练作为一个连续进程运行，代理在 step 20、100 和 500 读取 TensorBoard
事件、日志与 GPU 采样，在异常时终止，在正常时继续。

**技术栈：** Python 3.10、PyTorch 2.6、PyTorch Lightning、NumPy、ASE、TensorBoard、
NVIDIA RTX 4070 SUPER。

## 全局约束

- 不修改、移动或复制 `test/spin/Fe-DeepSpin/lcao-datasets` 下的原始数据。
- 训练索引固定为 `0..4499`，验证索引固定为 `4500..4999`，Fe32 不参与训练。
- target 固定为 `energy/forces/virial/magnetic_forces`，不得改成 `spin_torques`。
- 模型固定为 `spinmiao`、`soc: false`、3 个结构层、3 个自旋层、hidden 64。
- 初始 batch size 为 4；只有 CUDA OOM 时才能降为 2，不得同时改模型或 loss 权重。
- 最多运行 500 optimizer steps；step 20 和 100 必须设置人工检查点。
- 实验目录已被 `.gitignore` 的 `test/` 规则忽略，训练产物不得强制加入 Git。
- 两个由用户删除的过时测试 `unittests/test_complete.py` 和
  `unittests/test_qm7.py` 不恢复、不提交。

## 文件结构

- 创建 `test/spin/Fe-DeepSpin/hotpp-lcao-convergence/input.yaml`：唯一训练配置。
- 创建 `test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.idx`：4500 个训练索引。
- 创建 `test/spin/Fe-DeepSpin/hotpp-lcao-convergence/valid.idx`：500 个验证索引。
- 创建 `test/spin/Fe-DeepSpin/hotpp-lcao-convergence/summarize.py`：从 TensorBoard
  事件和 GPU 采样生成中文总结。
- 生成 `outDir/`、`train.log`、`gpu-samples.csv`、`time.txt`、`metadata.yaml` 和
  `convergence-summary.md`。

---

### 任务 1：生成并验证确定性数据划分

**文件：**

- 创建：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.idx`
- 创建：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/valid.idx`

**接口：**

- 消费：LCAO Fe16 reader 的稳定字典序，`set.000` 对应全局索引 `0..4999`。
- 产出：可由 `np.loadtxt(..., dtype=int)` 读取的两个一列整数文件。

- [ ] **步骤 1：创建实验目录并生成索引**

由于索引是 5000 行机械生成文件，使用 NumPy 批量写入：

```bash
mkdir -p /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence")
np.savetxt(root / "train.idx", np.arange(0, 4500), fmt="%d")
np.savetxt(root / "valid.idx", np.arange(4500, 5000), fmt="%d")
PY
```

- [ ] **步骤 2：验证索引数量、边界、互斥性和 Git 忽略状态**

执行：

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence")
train = np.loadtxt(root / "train.idx", dtype=int)
valid = np.loadtxt(root / "valid.idx", dtype=int)
assert train.shape == (4500,)
assert valid.shape == (500,)
assert (train[0], train[-1]) == (0, 4499)
assert (valid[0], valid[-1]) == (4500, 4999)
assert not np.intersect1d(train, valid).size
assert max(train.max(), valid.max()) < 5000
print("split_ok", len(train), len(valid))
PY
git check-ignore -v test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.idx
```

预期：输出 `split_ok 4500 500`，并显示 `.gitignore` 中的 `test/` 规则。

---

### 任务 2：创建训练配置并做单 batch 数据预检

**文件：**

- 创建：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/input.yaml`

**接口：**

- 消费：任务 1 的两个 index 文件和
  `/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/lcao-datasets/Fe16`。
- 产出：HotPP `train` 命令可直接读取的完整 YAML 配置。

- [ ] **步骤 1：用 `apply_patch` 创建配置**

写入以下内容：

```yaml
cutoff: 5.0
maxSpin: 4.0
minSpin: 0.001
SpinRadialLayer:
  type: linearChebyshev
seed: 0
device: cuda
precision: float
strategy: auto
workDir: /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence

Data:
  type: dpmd
  path: /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/lcao-datasets
  name: Fe16
  trainBatch: 4
  testBatch: 4
  trainSplit: /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.idx
  testSplit: /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/valid.idx
  numWorkers: 0
  pinMemory: false
  batchType: structure
  meta: null
  elements: null
  groundEnergy: null
  mean: null
  std: force
  nNeighbor: null

Model:
  net: spinmiao
  Spin: true
  soc: false
  bilinear: false
  shareRadialPara: false
  updateEdge: no_update
  convMode: node_j
  eleMode: none
  nLayer: 3
  nSpinLayer: 3
  activateFn: silu
  nEmbedding: 64
  nHidden: 64
  maxRWay: 2
  maxMWay: 2
  maxOutWay: 2
  maxNBody: 3
  SpinPairBasis:
    includeP0: true
  SpinSelfHead:
    enable: true
    useNodeInfo: true
    nHidden: [64, 64]
    zeroInit: true
  CutoffLayer:
    type: poly
    p: 5
  RadialLayer:
    type: besselMLP
    minDist: 1.0
    nBasis: 8
    nHidden: [64, 64]
    activateFn: silu
  Repulsion: 0

Train:
  warmupSteps: 100
  allowMissing: false
  targetProp: [energy, forces, virial, magnetic_forces]
  weight: [1.0, 1.0, 0.1, 1.0]
  maxEpoch: 100000
  maxStep: 500
  evalStepInterval: 50
  evalEpochInterval: 1
  evalTest: true
  logInterval: 10
  saveStart: 0
  forceScale: 0.0
  huberDelta: -1.0
  gradClip: null
  emaDecay: 0.0
  Optimizer:
    type: AdamW
    amsGrad: true
    weightDecay: 0.0
    learningRate: 0.001
  LrScheduler:
    type: reduceOnPlateau
    lrFactor: 0.8
    patience: 10
```

- [ ] **步骤 2：验证 YAML 合并后的关键字段**

执行：

```bash
python - <<'PY'
from copy import deepcopy
from pathlib import Path
import yaml

from hotpp.entrypoints.train import DefaultPara, update_dict

path = Path("/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/input.yaml")
with path.open() as handle:
    user = yaml.load(handle, Loader=yaml.FullLoader)
config = deepcopy(DefaultPara)
update_dict(config, user)
assert config["Data"]["name"] == "Fe16"
assert config["Data"]["trainBatch"] == 4
assert config["Model"]["Spin"] is True
assert config["Model"]["soc"] is False
assert config["Train"]["targetProp"] == [
    "energy", "forces", "virial", "magnetic_forces"
]
assert config["Train"]["weight"] == [1.0, 1.0, 0.1, 1.0]
assert config["Train"]["maxStep"] == 500
print("config_ok")
PY
```

预期：输出 `config_ok`。

- [ ] **步骤 3：读取数据集并验证一个训练 batch**

执行：

```bash
python - <<'PY'
from copy import deepcopy
from pathlib import Path
import torch
import yaml

from hotpp.data.data_interface import LitAtomsDataset
from hotpp.entrypoints.train import DefaultPara, update_dict

path = Path("/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/input.yaml")
with path.open() as handle:
    user = yaml.load(handle, Loader=yaml.FullLoader)
config = deepcopy(DefaultPara)
update_dict(config, user)
data = LitAtomsDataset(config)
data.setup()
assert len(data.trainset) == 4500
assert len(data.testset) == 500
batch = next(iter(data.train_dataloader()))
expected = {
    "spin": (64, 3),
    "forces_t": (64, 3),
    "magnetic_forces_t": (64, 3),
    "virial_t": (4, 3, 3),
    "energy_t": (4,),
}
for key, shape in expected.items():
    assert tuple(batch[key].shape) == shape, (key, batch[key].shape)
    assert torch.isfinite(batch[key]).all(), key
print("batch_ok", {key: tuple(batch[key].shape) for key in expected})
PY
```

预期：输出 `batch_ok`，训练/验证长度分别为 4500/500，且所有目标为有限值。

---

### 任务 3：启动训练与 GPU 采样，并执行 step 20/100 检查点

**文件：**

- 生成：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/outDir/`
- 生成：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.log`
- 生成：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/gpu-samples.csv`
- 生成：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/time.txt`

**接口：**

- 消费：任务 2 的 `input.yaml`。
- 产出：持续到 500 step 或异常终止的训练进程，以及可轮询的 TensorBoard 事件文件。

- [ ] **步骤 1：确认输出路径未被旧实验占用**

执行：

```bash
test ! -e /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/outDir
test ! -e /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/train.log
```

预期：两条命令退出码均为 0。若路径存在，不删除；改用带时间戳的新实验目录并同步修改
`workDir`、index 路径和后续命令。

- [ ] **步骤 2：启动独立 GPU 显存采样会话**

在实验目录执行：

```bash
nvidia-smi \
  --query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu \
  --format=csv \
  --loop=2 \
  --filename=gpu-samples.csv
```

预期：命令持续运行，每 2 秒向 `gpu-samples.csv` 写一行；记录该会话 ID，训练结束后终止。

- [ ] **步骤 3：启动训练会话**

在实验目录执行：

```bash
PYTHONUNBUFFERED=1 /usr/bin/time -v -o time.txt \
  hotpp train -i input.yaml -o outDir -lp train.log
```

预期：命令进入持续运行状态；日志先出现 `Preparing data...`、数据统计和 sanity
validation，然后 global step 开始增长。

- [ ] **步骤 4：在 step 20 读取 TensorBoard 训练指标**

训练运行期间周期性执行：

```bash
python - <<'PY'
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path("/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-convergence/outDir")
events = sorted(root.rglob("events.out.tfevents.*"))
assert events, "TensorBoard event file has not been created"
acc = EventAccumulator(str(events[-1]))
acc.Reload()
tags = acc.Tags().get("scalars", [])
print("tags", tags)
for tag in ["train_loss", "train_energy", "train_forces", "train_virial", "train_magnetic_forces"]:
    values = acc.Scalars(tag) if tag in tags else []
    if values:
        last = values[-1]
        print(tag, "step", last.step, "value", last.value)
PY
```

重复轮询直到最新 `train_loss` 的 step 不小于 20。验收：五项值均有限，训练进程仍存活，
`nvidia-smi` 没有显示显存耗尽。满足时继续运行；出现 NaN/Inf、进程退出或 OOM 时立即
停止并转入任务 5。

- [ ] **步骤 5：在 step 100 检查训练和验证趋势**

继续轮询同一脚本直到最新 step 不小于 100，并执行：

```bash
tail -40 train.log
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
```

验收：`train.log` 至少含 step 50 和 100 的验证记录；energy、forces、
`magnetic_forces` 没有连续非有限值或数量级爆炸。满足时继续到 500；否则终止训练并
保留所有文件。

---

### 任务 4：完成 500 step 并生成中文收敛总结

**文件：**

- 创建：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/summarize.py`
- 生成：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/convergence-summary.md`

**接口：**

- 消费：任务 3 的 TensorBoard 事件、`gpu-samples.csv`、`time.txt` 和 `train.log`。
- 产出：四个目标首末验证 RMSE、最佳 step、下降比例及资源记录。

- [ ] **步骤 1：等待训练正常结束并停止 GPU 采样**

轮询训练会话直到退出。预期训练退出码为 0，日志包含 `max_steps=500 reached`。随后向
GPU 采样会话发送 Ctrl-C，并确认 `gpu-samples.csv` 已关闭。

- [ ] **步骤 2：用 `apply_patch` 创建总结脚本**

写入：

```python
import csv
import math
import re
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parent
EVENT_ROOT = ROOT / "outDir"
TARGETS = ["energy", "forces", "virial", "magnetic_forces"]


def load_scalars():
    event_files = sorted(EVENT_ROOT.rglob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard events under {EVENT_ROOT}")
    accumulator = EventAccumulator(str(event_files[-1]))
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    return accumulator, tags


def rmse_series(accumulator, tags, tag):
    if tag not in tags:
        raise KeyError(f"Missing scalar tag: {tag}; available={tags}")
    return [
        (event.step, math.sqrt(max(event.value, 0.0)))
        for event in accumulator.Scalars(tag)
        if event.step > 0 and math.isfinite(event.value)
    ]


def peak_gpu_memory_mib():
    path = ROOT / "gpu-samples.csv"
    peak = 0.0
    with path.open(newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 3 or "MiB" not in row[2]:
                continue
            match = re.search(r"([0-9.]+)", row[2])
            if match:
                peak = max(peak, float(match.group(1)))
    return peak


def elapsed_text():
    path = ROOT / "time.txt"
    if not path.exists():
        return "未记录"
    for line in path.read_text().splitlines():
        if "Elapsed (wall clock) time" in line:
            return line.split(": ", 1)[-1]
    return "未记录"


def main():
    accumulator, tags = load_scalars()
    lines = [
        "# Fe DeePSPIN LCAO 短程收敛总结",
        "",
        "- 数据：LCAO Fe16，4500 帧训练 / 500 帧验证",
        "- 模型：spinmiao，soc=false，batch=4",
        "- 最大训练步数：500",
        f"- 峰值 GPU 显存：{peak_gpu_memory_mib():.0f} MiB",
        f"- 墙钟时间：{elapsed_text()}",
        "",
        "| 指标 | 首个验证 step | 首个 RMSE | 最后验证 step | 最后 RMSE | 最佳 step | 最佳 RMSE | 末值/初值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for target in TARGETS:
        values = rmse_series(accumulator, tags, f"val_{target}")
        first_step, first = values[0]
        last_step, last = values[-1]
        best_step, best = min(values, key=lambda item: item[1])
        ratio = last / first if first else float("nan")
        lines.append(
            f"| {target} | {first_step} | {first:.6g} | {last_step} | "
            f"{last:.6g} | {best_step} | {best:.6g} | {ratio:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 判定规则",
            "",
            "- 末值/初值 < 0.8：短程内明显下降。",
            "- 0.8 <= 末值/初值 <= 1.2：短程平台期。",
            "- 末值/初值 > 1.2：短程内恶化，需要调整优化或权重。",
            "",
            "Fe32 未参与本轮训练或验证。",
        ]
    )
    (ROOT / "convergence-summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
```

- [ ] **步骤 3：生成并验证总结**

执行：

```bash
python summarize.py
sed -n '1,160p' convergence-summary.md
test -f outDir/best.ckpt
test -f outDir/best.pt
```

预期：总结包含 energy、forces、virial、`magnetic_forces` 四行，所有 RMSE 为有限值，
并存在最佳 checkpoint 与模型文件。

- [ ] **步骤 4：检查原始数据和 Git 状态**

执行：

```bash
git -C /home/gegejun/work/hotpp status --short
find /home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/lcao-datasets/Fe32 \
  -maxdepth 2 -type f | wc -l
```

预期：Git 状态只保留用户已知的两个过时测试删除；实验文件因 `test/` 忽略规则不出现。
Fe32 文件仍存在且未被训练脚本修改。

---

### 任务 5：仅在 OOM 或非有限 loss 时执行的受控降级

**文件：**

- 修改：`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/input.yaml`
- 保留：失败运行的 `outDir/`、日志、GPU 采样和时间记录。

**接口：**

- 触发条件：日志明确包含 CUDA out of memory，或 TensorBoard 中出现 NaN/Inf。
- 产出：batch size 2 的独立重试；非 OOM 数值异常不得通过降 batch 掩盖。

- [ ] **步骤 1：若为 CUDA OOM，保留失败现场并修改 batch**

先把失败输出重命名为 `outDir-batch4-oom`、日志改名为 `train-batch4-oom.log`，不得
删除。然后用 `apply_patch` 把配置中的两行改为：

```yaml
  trainBatch: 2
  testBatch: 2
```

- [ ] **步骤 2：用新输出目录重新运行**

执行：

```bash
PYTHONUNBUFFERED=1 /usr/bin/time -v -o time-batch2.txt \
  hotpp train -i input.yaml -o outDir-batch2 -lp train-batch2.log
```

继续使用任务 3 的 step 20/100 检查。若 batch 2 仍 OOM，停止并报告，不缩小模型或
修改数据。

- [ ] **步骤 3：若为 NaN/Inf，停止并进入系统化诊断**

不得自动修改学习率、loss 权重、spin 范围或模型结构。保留事件文件和日志，调用
`superpowers:systematic-debugging`，从首个非有限 step 的输入 batch、各分项 loss 和
梯度范数开始定位。
