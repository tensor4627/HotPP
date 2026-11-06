---
name: hotpp-delivery
description: 安装、配置并运行 HotPP 训练/评估/导出（Studio engine routes hotpp.train、hotpp.eval、hotpp.export）的交付与操作 skill。
---

# HotPP 交付与操作 skill

本 skill 面向需要在本机或计算节点上安装、配置并运行 HotPP 的用户与 Agent。它说明真实安装入口、三个已声明功能的调用方法、输入输出、工作目录、最小接入测试入口和完成/失败判定。

机器可读声明是同一目录下的 `manifest.json`；人类精简手册见 [manual.md](manual.md)；测试总入口见 [tests/README.md](tests/README.md)。三者路径均相对于本文件。

## 1. 适用任务与边界

适用于以下三类任务（Studio engine 标识与功能 id 相同）：

| 功能 | Studio engine | 真实程序 | 产物 |
| --- | --- | --- | --- |
| 训练 | `hotpp.train` | `hotpp train` | `model/best.pt`、`model/best.ckpt`、`metadata.yaml` |
| 评估 | `hotpp.eval` | `hotpp eval` | `output_energy.npy`、`output_forces.npy`、`target_*.npy`、`n_atoms.npy` |
| 导出 | `hotpp.export` | `hotpp freeze` | `ase-infer.pt`、`lammps-infer.pt` |

本 skill 只覆盖上述三个功能的接入与最小运行验证，不承担代码正确性、数值精度、收敛性或科学结论。HotPP 的完整回归、边界与精度测试属于上游仓库的发布流程。

## 2. 所需上下文

- 本仓库（HotPP 源码）的 `hotpp/` 包、`setup.py`、`requirements.txt`、`uv.toml`、`README.md` 的「Installation」章节；
- 目标机器已具备 NVIDIA GPU 与匹配的 CUDA 驱动；Studio 的 `hotpp.eval`/`hotpp.export` 适配器固定 `--device cuda`，训练设备由配置的 `device` 字段决定；
- 用户环境中的一个 Python 解释器（hotpp-fast 验证栈为 Python 3.12），以及为该解释器安装好的依赖。

## 3. 安装

在仓库根目录执行（命令不绑定任何开发者机器路径）：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
source .venv/bin/activate
uv pip check
hotpp -v
```

仅使用 pip 时按 `README.md` 的 From Source 章节执行 `pip install -e .`。注意：发行包名是 `miaonet`，但 import 名与命令名是 `hotpp`（`setup.py` 的 console_scripts 条目 `hotpp = hotpp.entrypoints.main:main`）。安装完成的判据是 `hotpp -v` 输出非空版本字符串，且 `python -c "import hotpp"` 成功。

调度器、集群、离线安装与缓存目录按 `docs/CLUSTER_INSTALL_UV_CN.md` 处理；不要假定登录节点可见 GPU。

## 4. 真实调用方法与参数

三个功能的操作声明都使用 `{python}`（选定的环境解释器）加模块入口 `hotpp.entrypoints.main`，等价于安装后的 `hotpp` console script；`{entrypoint}` 即 `hotpp/entrypoints/main.py`。工作目录统一为 `{workdir}`，命令都在该目录执行，产物写在该目录内。

### 4.1 训练（hotpp.train）

```text
python -m hotpp.entrypoints.main train -i input.yaml -o model
```

- 必需输入：名为 `input.yaml` 的 YAML 配置（Studio hotpp.train 适配器的 required_inputs）。配置支持 `Data`/`Model`/`Train` 字段，训练数据由配置里的 `Data.type`、`Data.path`、`Data.trainSet`、`Data.testSet` 引用，必须能在工作目录中解析。
- 可选输入：Lightning `.ckpt` 续训文件。存在时适配器向命令追加 `--load_checkpoint <文件基名>`；省略时从随机初始化开始训练。
- 产出：`model/best.pt`（eager 模型，`torch.load(..., weights_only=False)` 可载入）、`model/best.ckpt`、`metadata.yaml`（cutoff/elements/ground_energy/std/mean/nNeighbor）、`log.txt`。
- `Train.maxEpoch`/`Train.maxStep` 是训练预算字段，源默认值很长；短验证必须显式给小预算，不要沿用 10000 epoch / 1e6 step。

### 4.2 评估（hotpp.eval）

```text
python -m hotpp.entrypoints.main eval -m <model_file> -d <dataset_file> --device cuda --datatype ase
```

- 必需输入：`model_file`（完整 eager 模型，通常就是训练产出的 `model/best.pt`）与 `dataset_file`（ASE 可读的 `.xyz`/`.traj`）。Studio 适配器用两者的文件基名填充 engine 参数 `model_file` 与 `dataset_file`，命令里分别落在 `-m`/`-d`。
- 设备与数据类型由适配器固定为 `cuda` 与 `ase`；`properties` 保持 CLI 默认的 `energy` 与 `forces`，Studio 当前不传 properties 覆盖。
- 产出（写在工作目录）：`output_energy.npy`、`output_forces.npy`、`target_energy.npy`、`target_forces.npy`、`n_atoms.npy`。

### 4.3 导出（hotpp.export）

```text
python -m hotpp.entrypoints.main freeze <model_file> -s <symbols...> -o infer.pt --double -d cuda
```

- 必需输入：`model_file`（完整 eager 模型）。
- 必需参数：`symbols`（化学元素符号数组，覆盖训练元素并按 LAMMPS 类型顺序给出）。适配器把该数组展开为 `-s` 之后的多个 argv（等价 `*model.symbols`）。
- `--double` 与 `-d cuda` 是 Studio 适配器的固定行为；不要以教程中的 CPU/float32 默认值替代。
- 产出：`ase-infer.pt`（ASE 原子序数语义，保存时未做嵌入重映射）与 `lammps-infer.pt`（按 symbols 重映射嵌入的 LAMMPS 语义产物）。两者语义不同，不能互换使用。

## 5. 工作目录与资源管理

- 每个任务必须使用独立、全新或已确认未被占用的工作目录；命令输出（`model/`、`*.npy`、`*infer.pt`、`metadata.yaml`、`log.txt`）都落在其中。
- 输入配置与数据集可位于工作目录或由绝对路径引用，但必须真实存在且与任务声明一致；不要修改或覆盖随包/随仓库的输入资源。
- `hotpp train` 在输出目录已存在时会先移动旧目录（`model` → `model1` 等）；续跑前先确认目录状态，不要提交来源不明的输出。
- 训练会写 TensorBoard 事件与 `log.txt`；保留它们与退出码作为结果证据。

## 6. 测试入口

从仓库根执行（或在交付包中执行 `<id>-tests/` 下对应目录）：

```text
python aimlab-tools/tests/train/run-test.py
python aimlab-tools/tests/eval/run-test.py
python aimlab-tools/tests/export/run-test.py
```

每个用例把固定命名的隔离目录（`run-train/`、`run-eval/`、`run-export/`）建在当前工作目录下，因此建议在一个新的空目录中执行。用例说明、资源位置、预期输出与逐项通过标准见 [tests/README.md](tests/README.md) 及各用例目录的 `README.md`。

环境缺依赖或没有 CUDA 设备时用例以退出码 2 报告 `blocked`；执行或产物检查失败时以退出码 1 报告 `failed`；全部通过时为 0 和 `status=passed`。

## 7. 完成与失败判定

- 训练完成：退出码 0，且 `model/best.pt`、`model/best.ckpt`、`metadata.yaml` 真实存在；`best.pt` 可被 `torch.load` 载入且 `cutoff`/`all_elements` 与配置一致。
- 评估完成：退出码 0，且上列 `.npy` 存在、可被 `numpy.load` 读取，`n_atoms.npy` 与评估数据集结构一致。
- 导出完成：退出码 0，且 `ase-infer.pt`、`lammps-infer.pt` 存在并可被 `torch.jit.load(..., map_location="cpu")` 载入。
- 失败处理：保留退出码、日志和已生成产物；先核对配置文件、数据/模型路径、CUDA 设备与依赖，再重试。环境缺项记为 `blocked`，不要伪造 `passed`。
- 注意：`metadata.yaml`、`.npy` 与 TorchScript 产物只能证明运行可执行与产物结构；是否达到科学精度或收敛要求需另行评估。
