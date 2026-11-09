---
name: hotpp-delivery
description: 安装、配置并运行 HotPP 训练/评估/导出（Studio engine routes hotpp.train、hotpp.eval、hotpp.export）的交付与操作 skill。
---

# HotPP 交付与操作 skill

本 skill 面向需要在本机或计算节点上安装、配置并运行 HotPP 的用户与 Agent。它说明真实安装入口、三个已声明功能的调用方法、输入输出、工作目录、最小接入测试入口和完成/失败判定。

机器可读声明是同一目录下的 `manifest.json`；人类精简手册见 [manual.md](manual.md)；测试总入口见 [tests/README.md](tests/README.md)。三者路径均相对于本文件。

涉及 MD 联用时必须读取 [联用接口、模式与环境要求](runtime-composition.md)，区分 ASE/LAMMPS TorchScript、普通 PyDyn 与优化 PyDyn eager 路线。开发者交付接口事实、使用指导和最小用例；Studio 负责用户所选完整依赖组的兼容环境及真实联合验收。配对通过不等于 HotPP + MD + 采样三方通过。

## 1. 适用任务与边界

适用于以下三类任务（Studio engine 标识与功能 id 相同）：

| 功能 | Studio engine | 真实程序 | 产物 |
| --- | --- | --- | --- |
| 训练 | `hotpp.train` | `hotpp train` | `model/best.pt`、`model/best.ckpt`、`metadata.yaml` |
| 评估 | `hotpp.eval` | `hotpp eval` | `output_energy.npy`、`output_forces.npy`、`target_*.npy`、`n_atoms.npy` |
| 导出 | `hotpp.export` | `hotpp freeze` | `ase-infer.pt`、`lammps-infer.pt` |

本 skill 覆盖上述三个功能及其声明的导出产物 MD 消费测试，不承担代码正确性、数值精度、收敛性或科学结论。HotPP 的完整回归、边界与精度测试属于上游仓库的发布流程。

## 2. 所需上下文

- 本仓库（HotPP 源码）的 `hotpp/` 包、`setup.py`、`requirements.txt`、`uv.toml`、`README.md` 的「Installation」章节；
- 目标机器已具备 NVIDIA GPU 与匹配的 CUDA 驱动；工具接入契约声明 hotpp.eval/hotpp.export 固定 `--device cuda`，训练设备由配置的 `device` 字段决定；
- 用户环境中的一个 Python 解释器（hotpp-fast 验证栈为 Python 3.12），以及为该解释器安装好的依赖；
- Studio 环境需注册可执行文件 `hotpp`（`setup.py` 的 console_scripts：`hotpp = hotpp.entrypoints.main:main`）。生产调用声明用 `{executable:hotpp}` 引用它，由契约 `{executable:hotpp}` token 绑定。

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

## 4. 生产调用声明与参数

`manifest.json` 的 `functions[].operation.command` 描述**生产调用**，其 token 规则与 Studio 内部标准的 §3.5 一致：

- `{executable:hotpp}`：Studio 用户环境中注册的 `hotpp` 可执行文件（`setup.py` 的 console_scripts 条目 `hotpp = hotpp.entrypoints.main:main`，由契约 `{executable:hotpp}` token 绑定）；
- `{input-yaml}`、`{model-file}`、`{dataset-file}`、`{checkpoint}`、`{symbols}`：本功能声明的输入/参数值。其中 `model-file`、`dataset-file`、`checkpoint` 是 engine-contracts.json 的 `input_file_parameters`：值是任务 files entries 中真实文件的**保留基名**；
- 数组参数 `symbols` 按元素展开为多个 argv token；
- 可选参数 `checkpoint` 省略时，`--load_checkpoint` 与 `{checkpoint}` 两个 token 都不出现（工具接入契约对可选参数省略时 flag 与值一并省略的规则）；
- 工作目录统一为 `{workdir}`，生产命令在该目录执行，产物写在该目录内。

安装后也可直接以 `hotpp ...` 运行同一条命令；第 6 节的接入测试用例使用等价的 `python -m hotpp.entrypoints.main ...` 做环境/可运行性检查，不冒充生产调用。

### 4.1 训练（hotpp.train）

```text
生产声明：{executable:hotpp} train -i {input-yaml} -o model [--load_checkpoint {checkpoint}]
直接运行：hotpp train -i input.yaml -o model
```

- 必需输入：`input.yaml`（声明 input id `input-yaml`；engine-contracts.json hotpp.train 的 required_inputs）。配置支持 `Data`/`Model`/`Train` 字段，训练数据由配置里的 `Data.type`、`Data.path`、`Data.trainSet`、`Data.testSet` 引用，必须能在工作目录中解析。
- 可选参数：`checkpoint`（Lightning `.ckpt` 续训文件的保留基名）。存在时生产命令追加 `--load_checkpoint {checkpoint}`；省略时从随机初始化开始训练。
- 产出：`model/best.pt`（eager 模型，`torch.load(..., weights_only=False)` 可载入）、`model/best.ckpt`、`metadata.yaml`（cutoff/elements/ground_energy/std/mean/nNeighbor）、`log.txt`。
- `Train.maxEpoch`/`Train.maxStep` 是训练预算字段，源默认值很长；短验证必须显式给小预算，不要沿用 10000 epoch / 1e6 step。

### 4.2 评估（hotpp.eval）

```text
生产声明：{executable:hotpp} eval -m {model-file} -d {dataset-file} --device cuda --datatype ase
直接运行：hotpp eval -m model/best.pt -d data/test.xyz --device cuda --datatype ase
```

- 必需参数：`model-file`（完整 eager 模型的保留基名，通常就是训练产出的 `model/best.pt`）与 `dataset-file`（ASE 可读 `.xyz`/`.traj` 的保留基名）。两者分别对应 engine 参数 `model_file` 与 `dataset_file`，在生产命令里落在 `-m`/`-d`。
- 设备与数据类型由适配器固定为 `cuda` 与 `ase`；`properties` 保持 CLI 默认的 `energy` 与 `forces`，Studio 生产命令当前不传 properties 覆盖。
- 产出（写在工作目录）：`output_energy.npy`、`output_forces.npy`、`target_energy.npy`、`target_forces.npy`、`n_atoms.npy`。

### 4.3 导出（hotpp.export）

```text
生产声明：{executable:hotpp} freeze {model-file} -s {symbols} -o infer.pt --double -d cuda
直接运行：hotpp freeze model/best.pt -s C N O H -o infer.pt --double -d cuda
```

- 必需参数：`model-file`（完整 eager 模型的保留基名，作为 freeze 的位置参数）与 `symbols`（化学元素符号数组，覆盖训练元素并按 LAMMPS 类型顺序给出；数组按元素展开到 `-s` 之后，等价 `*model.symbols`）。
- `--double` 与 `-d cuda` 是 Studio 适配器的固定行为；不要以教程中的 CPU/float32 默认值替代。
- 产出：`ase-infer.pt`（ASE 原子序数语义，保存时未做嵌入重映射）与 `lammps-infer.pt`（按 symbols 重映射嵌入的 LAMMPS 语义产物）。两者语义不同，不能互换使用。

- `torch.jit.load` 成功不证明 MD 可运行；须在实际目标重新加载同一哈希产物并经过真实受力接口。普通 PyDyn 模型输入默认 FP32，而本导出固定 FP64，兼容性仍须验证；不得静默转精度或替换归档。优化 PyDyn 使用可信 eager 模型和 `PreparedInference`，不是上述 TorchScript 归档。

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

导出后按 [真实 MD 消费用例](tests/joint-md/README.md) 选择 ASE 或已配置的 LAMMPS 目标，指定产物、SHA256、dtype/device 和全新输出目录。PyDyn 消费端及三方组合按联用指导在对应完整运行环境验证；不将单工具测试结果升级为组级就绪。

环境缺依赖或没有 CUDA 设备时用例以退出码 2 报告 `blocked`；执行或产物检查失败时以退出码 1 报告 `failed`；全部通过时为 0 和 `status=passed`。

## 7. 完成与失败判定

- 训练完成：退出码 0，且 `model/best.pt`、`model/best.ckpt`、`metadata.yaml` 真实存在；`best.pt` 可被 `torch.load` 载入且 `cutoff`/`all_elements` 与配置一致。
- 评估完成：退出码 0，且上列 `.npy` 存在、可被 `numpy.load` 读取，`n_atoms.npy` 与评估数据集结构一致。
- 导出完成：退出码 0，且 `ase-infer.pt`、`lammps-infer.pt` 存在并可被 `torch.jit.load(..., map_location="cpu")` 载入。
- 失败处理：保留退出码、日志和已生成产物；先核对配置文件、数据/模型路径、CUDA 设备与依赖，再重试。环境缺项记为 `blocked`，不要伪造 `passed`。
- 注意：`metadata.yaml`、`.npy` 与 TorchScript 产物只能证明运行可执行与产物结构；是否达到科学精度或收敛要求需另行评估。
