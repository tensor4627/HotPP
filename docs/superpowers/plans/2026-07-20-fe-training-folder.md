# Fe 训练文件夹实施计划

> **供执行代理使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或
> `superpowers:executing-plans`，逐项实施本计划。所有步骤使用复选框跟踪。

**目标：** 创建 `/home/gegejun/work/hotpp/test/spin/Fe`，使用户进入目录后可以直接
启动论文三目标复现训练或 virial 四目标对照训练。

**架构：** 两个 HotPP YAML 配置直接通过扩展后的 DeePMD reader 读取
`../Fe-DeepSpin/lcao-datasets/Fe16`，共享确定性索引、cutoff 5 Å metadata 和每原子
能量参考平移。目录中只放配置、索引、统计量和说明，不复制原始数据或历史模型。

**技术栈：** YAML、NumPy、PyTorch、HotPP、DeePMD `.npy` 数据、Bash。

## 全局约束

- 主目录固定为 `/home/gegejun/work/hotpp/test/spin/Fe`。
- 训练集固定为全局索引 `0..29999`，测试集固定为 `30000..34227`。
- 原始 `.npy` 文件不修改、不复制，Fe32 不加入训练或 checkpoint 选择。
- `energyReference` 固定为 `-3409.0780382327252 eV/atom`，`groundEnergy` 固定为 0。
- cutoff 固定为 5.0 Å，训练和测试 batch size 固定为 4。
- 主配置只训练 `energy/forces/magnetic_forces`。
- virial 配置训练 `energy/forces/virial/magnetic_forces`，virial 权重为 0.1。
- `force_mag.npy` 只映射为 `magnetic_forces`，不得改成 `spin_torques`。
- 不复制 `test/spin/FeAl` 的 checkpoint、轨迹、图片或历史输出。
- 不恢复或提交用户删除的 `unittests/test_complete.py` 和 `unittests/test_qm7.py`。

---

### 任务 1：创建目录和确定性索引

**文件：**

- 创建：`test/spin/Fe/train.idx`
- 创建：`test/spin/Fe/test.idx`

**接口：**

- 消费：DeePMD reader 对 `set.*` 的稳定字典序。
- 产出：`np.loadtxt(..., dtype=int)` 可读取的一列整数索引。

- [ ] **步骤 1：创建目录和索引**

执行：

```bash
mkdir -p /home/gegejun/work/hotpp/test/spin/Fe
seq 0 29999 > /home/gegejun/work/hotpp/test/spin/Fe/train.idx
seq 30000 34227 > /home/gegejun/work/hotpp/test/spin/Fe/test.idx
```

- [ ] **步骤 2：验证索引边界、互斥性和完整覆盖**

执行：

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("/home/gegejun/work/hotpp/test/spin/Fe")
train = np.loadtxt(root / "train.idx", dtype=int)
test = np.loadtxt(root / "test.idx", dtype=int)
assert train.shape == (30000,)
assert test.shape == (4228,)
assert (train[0], train[-1]) == (0, 29999)
assert (test[0], test[-1]) == (30000, 34227)
assert not np.intersect1d(train, test).size
assert np.array_equal(np.concatenate([train, test]), np.arange(34228))
print("split_ok", len(train), len(test))
PY
```

预期输出：`split_ok 30000 4228`。

---

### 任务 2：创建共享 metadata 和三目标主配置

**文件：**

- 创建：`test/spin/Fe/metadata.yaml`
- 创建：`test/spin/Fe/input.yaml`

**接口：**

- 消费：任务 1 的索引和 `../Fe-DeepSpin/lcao-datasets/Fe16`。
- 产出：`hotpp train -i input.yaml -o outDir -lp log.txt` 可直接使用的配置。

- [ ] **步骤 1：用 `apply_patch` 创建 metadata**

写入：

```yaml
cutoff: 5.0
elements:
- 26
ground_energy:
- 0.0
mean: 0.0
nNeighbor: 51.922716666666666
std: 0.7635784574313711
```

- [ ] **步骤 2：用 `apply_patch` 创建主配置**

写入：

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

Data:
  type: dpmd
  path: ../Fe-DeepSpin/lcao-datasets
  name: Fe16
  energyReference: -3409.0780382327252
  trainBatch: 4
  testBatch: 4
  trainSplit: train.idx
  testSplit: test.idx
  numWorkers: 8
  pinMemory: true
  batchType: structure
  meta: metadata.yaml
  elements: null
  groundEnergy: 0.0
  mean: 0.0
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
  targetProp: [energy, forces, magnetic_forces]
  weight: [1.0, 1.0, 1.0]
  maxEpoch: 100000
  maxStep: 100000
  evalStepInterval: 5000
  evalEpochInterval: 1
  evalTest: true
  logInterval: 20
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
    lrFactor: 0.5
    patience: 3
```

- [ ] **步骤 3：验证主配置合并后的关键字段**

在 `/home/gegejun/work/hotpp/test/spin/Fe` 执行：

```bash
python - <<'PY'
from copy import deepcopy
import yaml
from hotpp.entrypoints.train import DefaultPara, update_dict

with open("input.yaml") as handle:
    user = yaml.load(handle, Loader=yaml.FullLoader)
config = deepcopy(DefaultPara)
update_dict(config, user)
assert config["cutoff"] == 5.0
assert config["Data"]["energyReference"] == -3409.0780382327252
assert config["Data"]["groundEnergy"] == 0.0
assert config["Data"]["trainBatch"] == 4
assert config["Train"]["targetProp"] == [
    "energy", "forces", "magnetic_forces"
]
assert config["Train"]["weight"] == [1.0, 1.0, 1.0]
print("main_config_ok")
PY
```

预期输出：`main_config_ok`。

---

### 任务 3：创建 virial 对照配置

**文件：**

- 创建：`test/spin/Fe/input-virial.yaml`

**接口：**

- 消费：任务 1 的索引、任务 2 的 metadata 和相同 DeePMD 数据。
- 产出：`hotpp train -i input-virial.yaml -o outDir-virial -lp log-virial.txt` 配置。

- [ ] **步骤 1：复制主配置作为结构基线**

执行：

```bash
cp /home/gegejun/work/hotpp/test/spin/Fe/input.yaml \
   /home/gegejun/work/hotpp/test/spin/Fe/input-virial.yaml
```

- [ ] **步骤 2：用 `apply_patch` 只修改目标和权重**

把：

```yaml
  targetProp: [energy, forces, magnetic_forces]
  weight: [1.0, 1.0, 1.0]
```

改为：

```yaml
  targetProp: [energy, forces, virial, magnetic_forces]
  weight: [1.0, 1.0, 0.1, 1.0]
```

- [ ] **步骤 3：验证两个配置除目标和权重外完全一致**

执行：

```bash
python - <<'PY'
from copy import deepcopy
import yaml

with open("input.yaml") as handle:
    main = yaml.load(handle, Loader=yaml.FullLoader)
with open("input-virial.yaml") as handle:
    virial = yaml.load(handle, Loader=yaml.FullLoader)
main_train = deepcopy(main["Train"])
virial_train = deepcopy(virial["Train"])
assert main_train.pop("targetProp") == ["energy", "forces", "magnetic_forces"]
assert main_train.pop("weight") == [1.0, 1.0, 1.0]
assert virial_train.pop("targetProp") == [
    "energy", "forces", "virial", "magnetic_forces"
]
assert virial_train.pop("weight") == [1.0, 1.0, 0.1, 1.0]
assert main_train == virial_train
main["Train"] = main_train
virial["Train"] = virial_train
assert main == virial
print("virial_config_ok")
PY
```

预期输出：`virial_config_ok`。

---

### 任务 4：创建中文使用说明

**文件：**

- 创建：`test/spin/Fe/README.md`

**接口：**

- 消费：任务 2、3 的配置名和训练语义。
- 产出：用户进入目录后可独立操作的命令说明。

- [ ] **步骤 1：用 `apply_patch` 创建 README**

README 必须完整写明：

```markdown
# Fe DeePSPIN 数据训练

本目录直接读取 `../Fe-DeepSpin/lcao-datasets/Fe16`，不修改原始数据。
`set.000` 至 `set.005` 用于训练，`set.006` 用于测试。

reader 使用 `-3409.0780382327252 eV/atom` 作为能量参考，在 float64 阶段执行
`E_shifted = E_original - N_atoms × energyReference`。模型学习平移后的能量；恢复
物理总能量时执行 `E_original = E_model + N_atoms × energyReference`。力、磁力和
virial 不受该常数平移影响。

## 论文三目标训练

```bash
cd /home/gegejun/work/hotpp/test/spin/Fe
hotpp train -i input.yaml -o outDir -lp log.txt
```

目标为 `energy/forces/magnetic_forces`，用于尽量复现论文公开的训练口径。

## virial 对照训练

```bash
cd /home/gegejun/work/hotpp/test/spin/Fe
hotpp train -i input-virial.yaml -o outDir-virial -lp log-virial.txt
```

该实验额外加入 virial，权重为 0.1，不代表论文原始训练配置。不要同时运行两个实验，
否则会竞争同一张 GPU。

## 数据规模

- 训练：30,000 帧，索引 `0..29999`。
- 测试：4,228 帧，索引 `30000..34227`。
- Fe32：不参与训练，可在模型完成后单独测试迁移能力。
```

---

### 任务 5：数据、配置和 reader 交付验证

**文件：**

- 验证：`test/spin/Fe/input.yaml`
- 验证：`test/spin/Fe/input-virial.yaml`
- 验证：`test/spin/Fe/metadata.yaml`
- 验证：`test/spin/Fe/train.idx`
- 验证：`test/spin/Fe/test.idx`

**接口：**

- 消费：任务 1–4 的全部文件。
- 产出：可开始训练的已验证目录。

- [ ] **步骤 1：验证三目标和四目标首个 batch**

在 Fe 目录执行：

```bash
python - <<'PY'
from copy import deepcopy
import torch
import yaml
from hotpp.data.data_interface import LitAtomsDataset
from hotpp.entrypoints.train import DefaultPara, update_dict

expected = {
    "input.yaml": ["energy", "forces", "magnetic_forces"],
    "input-virial.yaml": ["energy", "forces", "virial", "magnetic_forces"],
}
for filename, targets in expected.items():
    with open(filename) as handle:
        user = yaml.load(handle, Loader=yaml.FullLoader)
    config = deepcopy(DefaultPara)
    update_dict(config, user)
    data = LitAtomsDataset(config)
    data.setup()
    assert len(data.trainset) == 30000
    assert len(data.testset) == 4228
    batch = next(iter(data.train_dataloader()))
    for target in targets:
        tensor = batch[f"{target}_t"]
        assert torch.isfinite(tensor).all(), (filename, target)
    assert torch.isfinite(batch["spin"]).all()
    print(filename, "batch_ok", batch["n_atoms"].tolist())
PY
```

预期：两个配置都输出 `batch_ok`，每个 batch 含 4 个 16 原子结构。

- [ ] **步骤 2：验证训练集平移后平均能量**

执行：

```bash
python - <<'PY'
from copy import deepcopy
import numpy as np
import yaml
from hotpp.data.parser import DeePMDParser
from hotpp.entrypoints.train import DefaultPara, update_dict

with open("input.yaml") as handle:
    user = yaml.load(handle, Loader=yaml.FullLoader)
config = deepcopy(DefaultPara)
update_dict(config, user)
dataset = DeePMDParser(config).get_dataset()
energy = np.array([
    frame.info["energy"].item() / len(frame)
    for frame in dataset.frames[:30000]
])
assert abs(energy.mean()) < 1e-9
assert np.max(np.abs(energy)) < 0.5
print("energy_shift_ok", energy.mean(), energy.min(), energy.max())
PY
```

预期：平均值量级约 `1e-13 eV/atom`，范围约 `[-0.2515, 0.4074] eV/atom`。

- [ ] **步骤 3：从仓库根目录运行有效单元测试**

执行：

```bash
cd /home/gegejun/work/hotpp
pytest -q unittests
```

预期：26 个测试通过；两个用户删除的过时测试不恢复。

- [ ] **步骤 4：验证 Git 忽略和工作区范围**

执行：

```bash
git check-ignore -v test/spin/Fe/input.yaml
git status --short
```

预期：Fe 训练目录被 `.gitignore` 的 `test/` 规则忽略；工作区只保留用户已知的两个
旧测试删除，不新增意外的跟踪文件。

---

### 任务 6：停止代理训练并释放 GPU

**文件：** 无。

**接口：**

- 消费：当前代理启动的命令行精确包含
  `hotpp train -i input.yaml -o outDir -lp train.log`。
- 产出：GPU 上不再运行代理启动的 HotPP 训练，用户可以自行进入 Fe 目录训练。

- [ ] **步骤 1：精确解析代理训练进程**

执行：

```bash
python - <<'PY'
import subprocess

needle = "hotpp train -i input.yaml -o outDir -lp train.log"
output = subprocess.check_output(
    ["ps", "-eo", "pid=,args="], text=True
)
matches = []
for line in output.splitlines():
    if needle in line and "python - <<" not in line:
        pid, command = line.strip().split(maxsplit=1)
        matches.append((int(pid), command))
assert len(matches) <= 1, matches
print(matches)
PY
```

- [ ] **步骤 2：若进程存在，发送 SIGINT 并等待优雅退出**

执行以下脚本；它重新做同样的唯一性检查，不接受外部 PID 参数：

```bash
python - <<'PY'
import os
import signal
import subprocess
import time

needle = "hotpp train -i input.yaml -o outDir -lp train.log"
output = subprocess.check_output(
    ["ps", "-eo", "pid=,args="], text=True
)
matches = []
for line in output.splitlines():
    if needle in line and "python - <<" not in line:
        pid, command = line.strip().split(maxsplit=1)
        matches.append((int(pid), command))
assert len(matches) <= 1, matches
if not matches:
    print("no_agent_training_process")
    raise SystemExit(0)

pid, command = matches[0]
print("sending_sigint", pid, command)
os.kill(pid, signal.SIGINT)
for _ in range(15):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        print("training_stopped", pid)
        break
    time.sleep(2)
else:
    raise RuntimeError(f"process {pid} did not stop within 30 seconds")
PY
```

不得使用 `pkill`、`kill -9` 或宽泛匹配。

- [ ] **步骤 3：验证 GPU 已交接**

执行：

```bash
ps -eo pid,etime,cmd | rg '/hotpp train' | rg -v 'rg ' || true
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
```

预期：不存在代理 HotPP 训练进程，显存不再包含训练模型占用。

---

### 任务 7：最终目录清单和交付

**文件：**

- 验证：`test/spin/Fe/README.md`
- 验证：`test/spin/Fe/input.yaml`
- 验证：`test/spin/Fe/input-virial.yaml`
- 验证：`test/spin/Fe/metadata.yaml`
- 验证：`test/spin/Fe/train.idx`
- 验证：`test/spin/Fe/test.idx`

- [ ] **步骤 1：列出最终目录并确认无训练产物**

执行：

```bash
find /home/gegejun/work/hotpp/test/spin/Fe -maxdepth 1 -type f -printf '%f\n' | sort
```

预期仅输出：

```text
README.md
input-virial.yaml
input.yaml
metadata.yaml
test.idx
train.idx
```

- [ ] **步骤 2：向用户交付进入目录和两条训练命令**

报告目录、三目标/四目标差异、测试证据和 GPU 已释放状态；不宣称训练已完成。
