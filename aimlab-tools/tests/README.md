# HotPP AimLab 接入测试总介绍

新增导出产物的 [ASE/LAMMPS 联合消费入口](joint-md/README.md)，对应 `hotpp.export.ase-md` / `hotpp.export.lammps-md`。它们依赖先完成 `hotpp.export.basic`，重新加载指定哈希产物并执行真实 MD；现有三个单工具用例仍各自独立。具体接口和运行依赖见 [联用指导](../runtime-composition.md)。本轮声明更新未运行科学测试，不能用定义检查代替联合验收。

本目录是 `aimlab-tools` 声明中的测试总入口，随 HotPP 仓库提交。测试只验证**用户运行环境可用**与**声明的计算可运行**：安装与依赖、CUDA 设备、真实入口调用、退出状态和产物结构。它们不验证代码正确性、数值精度、收敛性或科学结论；这些由 HotPP 仓库自身的发布/回归流程负责（本仓库的 pytest 套件位于 `unittests/`，是有意不纳入本最小接入包的代码正确性回归；`test/` 下是本地被 git 忽略的实验产物，不属于声明闭包）。

## 1. 功能 → 用例目录

| 功能 id | Studio engine | 真实 CLI | 用例 id | 用例目录 | wrapper 入口 |
| --- | --- | --- | --- | --- | --- |
| `hotpp.train` | `hotpp.train` | `hotpp train` | `hotpp.train.basic` | `aimlab-tools/tests/train/` | `aimlab-tools/tests/train/run-test.py` |
| `hotpp.eval` | `hotpp.eval` | `hotpp eval` | `hotpp.eval.basic` | `aimlab-tools/tests/eval/` | `aimlab-tools/tests/eval/run-test.py` |
| `hotpp.export` | `hotpp.export` | `hotpp freeze` | `hotpp.export.basic` | `aimlab-tools/tests/export/` | `aimlab-tools/tests/export/run-test.py` |
| `hotpp.export` | `hotpp.export` | ASE MiaoCalculator + VelocityVerlet | `hotpp.export.ase-md` | `aimlab-tools/tests/joint-md/` | `aimlab-tools/tests/joint-md/run-test.py --consumer ase` |
| `hotpp.export` | `hotpp.export` | LAMMPS pair_style miao + nve | `hotpp.export.lammps-md` | `aimlab-tools/tests/joint-md/` | `aimlab-tools/tests/joint-md/run-test.py --consumer lammps` |

共用的环境探测与隔离目录逻辑在 `aimlab-tools/tests/hotpp_test_common.py`；每个用例目录另有自己的说明 `README.md` 和最小训练配置 `input.yaml`。

生产调用与测试入口是分开的：`manifest.json` 的 `functions[].operation.command` 描述生产 argv，以 `{executable:hotpp}` 调用用户环境注册的 `hotpp` 可执行文件，并用 `{input-yaml}`/`{model-file}`/`{dataset-file}`/`{checkpoint}`/`{symbols}` token 绑定声明值（`symbols` 数组按元素展开，可选 `checkpoint` 省略时不出现 `--load_checkpoint`）。本目录的 wrapper 只用于最小环境/可运行性检查，不是生产调用的实现。

## 2. 所需环境与设备

- 已安装的 HotPP 环境：在仓库根执行 `pip install -e .` 或按 `README.md` 的 uv 流程安装；发行包名 `miaonet`，import/CLI 名 `hotpp`。Studio 生产调用使用环境中注册的 `hotpp` 可执行文件（`setup.py` console script），本目录用例用等价的 `python -m hotpp.entrypoints.main` 入口做检查。
- Python >= 3.8（验证栈 Python 3.12）；`numpy`、`ase`、`PyYAML`、`torch`、`pytorch_lightning`、`hotpp` 均可导入。
- **NVIDIA GPU 与匹配的 CUDA 驱动**：三个用例都要求 `torch.cuda.is_available()` 为真，因为 Studio `hotpp.eval`/`hotpp.export` 适配器固定 `--device cuda`，训练配置 `input.yaml` 也使用 `device: cuda`。没有 CUDA 设备时用例以退出码 2 报告 `blocked`。
- 并行：单进程串行（`Data.numWorkers: 0`；eval 用例额外传 `--num_workers 0` 以避免为 3 个结构启动 worker 进程）。不需要多卡/MPI。

## 3. 测试资源

用例所需资源全部随仓库取得，均为已跟踪文件：

| 资源（仓库相对路径） | 内容 | 用途 |
| --- | --- | --- |
| `example_lr/charged-dimer/data/train-id0.xyz` | 10 个 extxyz 结构，23 原子（C/H/N/O），含 energy 与 forces 标签 | 训练集 |
| `example_lr/charged-dimer/data/test-id0.xyz` | 3 个 extxyz 结构，23 原子，含 energy 与 forces 标签 | 验证/评估集 |
| `aimlab-tools/tests/*/input.yaml` | 各用例目录内的 1-epoch 最小训练配置 | 训练/评估/导出的前置配置 |
| `aimlab-tools/tests/hotpp_test_common.py` | 环境探测、隔离目录、产物检查的共享 helper | 三个 wrapper 共用 |

配置来源：`Model`/优化器形状取自仓库跟踪的 `benchmarks/training_fast_20260911/best_input.yaml`（nEmbedding 16、nLayer 1、nHidden 16、besselMLP nBasis 8）；`Data` 字段遵循 `hotpp/data/parser.py` 的 ase 解析器和 `examples/carbon/input.yaml`；预算被压缩为 1 epoch、batch 4/3，只用于证明可运行。`eval` 与 `export` 用例需要完整 eager 模型，而本仓库没有跟踪此类模型文件，因此两个用例都会先执行同一最小训练生成 `model/best.pt` 作为前置（前置不属于被验证功能，检查只针对 eval/freeze 命令与前置退出码）。

## 4. 执行方式与顺序

三个用例相互独立、可任意顺序执行；建议顺序为 train → eval → export，便于先确认训练环境。建议在一个全新的空工作目录中运行（wrapper 会在当前工作目录创建固定命名的隔离目录；已存在的同名目录会被拒绝，保留原证据并选择新的工作目录）：

```text
cd <empty work dir>
python <repo-root>/aimlab-tools/tests/train/run-test.py
python <repo-root>/aimlab-tools/tests/eval/run-test.py
python <repo-root>/aimlab-tools/tests/export/run-test.py
```

在交付包布局（`<id>-package/hotpp-tests/...`）中改为执行对应的 `<id>-tests/<case>/run-test.py`。若自动布局推断失败，可显式传入 `--repo-root <path to the hotpp checkout>`。wrapper 使用当前 Python 解释器 `python -m hotpp.entrypoints.main ...` 调用真实 CLI，等价于安装后的 `hotpp` 命令。

每个用例的输出目录：`run-train/`、`run-eval/`、`run-export/`（相对当前工作目录）。

## 5. 预期输出与通过标准

逐项通过标准以 `manifest.json` 的 `tests.cases[].pass_criteria` 为准，摘要如下。

### hotpp.train.basic → `run-train/`

- 环境检查通过（含 CUDA 设备）与 `python -m hotpp.entrypoints.main -v` 退出码 0；
- `train -i input.yaml -o model` 退出码 0；
- `run-train/model/best.pt` 存在且非空，可 `torch.load(..., map_location="cpu", weights_only=False)`，`cutoff` = 5.0，`all_elements` 为 1/6/7/8；
- `run-train/model/best.ckpt` 存在且非空；
- `run-train/metadata.yaml` 可解析且含 `cutoff/elements/ground_energy/std/mean/nNeighbor`；
- wrapper 退出码 0，最后一行 `HOTPP_AIMLAB_TEST_RESULT {...}` 的 `status` 为 `passed`。

### hotpp.eval.basic → `run-eval/`

- 环境检查通过（含 CUDA 设备）；前置最小训练退出码 0 且 `run-eval/model/best.pt` 存在；
- `eval -m model/best.pt -d data/test-id0.xyz --device cuda --datatype ase --num_workers 0` 退出码 0；
- `run-eval/output_energy.npy`、`output_forces.npy`、`target_energy.npy`、`target_forces.npy`、`n_atoms.npy` 均存在且可 `np.load(..., allow_pickle=True)`；
- `n_atoms.npy` 等于 `[23, 23, 23]`（与 `test-id0.xyz` 三个结构一致）；`output_energy.npy` 条目数为 3，`output_forces.npy` 行数为 69；
- wrapper 退出码 0 且 `status=passed`。

### hotpp.export.basic → `run-export/`

- 环境检查通过（含 CUDA 设备）；前置最小训练退出码 0 且 `run-export/model/best.pt` 存在；
- `freeze model/best.pt -s C N O H -o infer.pt --double -d cuda` 退出码 0（符号顺序是测试选择，不是科学推荐）；
- `run-export/ase-infer.pt` 与 `run-export/lammps-infer.pt` 存在且非空，均可 `torch.jit.load(..., map_location="cpu")` 载入并含参数；
- `ase-infer.pt` 的模型参数为 float64（对应适配器固定的 `--double`）；
- wrapper 退出码 0 且 `status=passed`。

## 6. 结果记录与未通过处理

- 每次执行保留完整 stdout/stderr（训练日志会直接输出）与 wrapper 的最终 `HOTPP_AIMLAB_TEST_RESULT {...}` JSON 行；记录用例 id、状态、退出码、运行环境（Python/torch/CUDA 版本与设备名，JSON 中 `environment` 字段）、运行目录和产物路径。
- 状态与退出码：`passed`=0、`failed`=1、`blocked`=2。`blocked` 表示环境缺依赖/缺 CUDA/入口不可用；`failed` 表示真实执行或产物检查不满足；不得把 `blocked` 记成 `passed`，也不得用文档或声明检查代替真实测试。
- 未通过时保留 `run-*/` 目录、日志与失败退出码，先排查数据/模型路径、CUDA 与依赖版本、输入配置字段，再重新执行（wrapper 会拒绝已有同名目录，应选择新的空工作目录）；重试记录应保留之前的失败事实。
- 运行产物只写入当前工作目录的 `run-*/`，不要写入或覆盖仓库内已跟踪的资料文件。
