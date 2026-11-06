# hotpp.eval.basic — 最小评估接入用例

## 功能

调用与生产声明等价的最小评估入口（生产声明为 `{executable:hotpp} eval -m {model-file} -d {dataset-file} --device cuda --datatype ase`；wrapper 以当前解释器执行等价的 `python -m hotpp.entrypoints.main ...`，并额外传测试用的 `--num_workers 0`），在跟踪的测试子集上评估模型并检查承诺产物。检查范围是：用户环境安装/依赖、CUDA 设备、真实入口、退出状态和产物结构；不检查代码正确性、数值精度或收敛。

由于本仓库没有跟踪完整 eager 模型文件，用例会先执行与 `hotpp.train.basic` 相同的一次 1-epoch 最小训练，把生成的 `model/best.pt` 作为**前置**（前置的退出码也被检查，但它不属于被验证功能；断言针对 eval 命令与产物）。

## 输入

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 前置训练配置 | `aimlab-tools/tests/eval/input.yaml` | 与 train 用例相同的 1-epoch 最小配置（`device: cuda`） |
| 前置训练集 | `example_lr/charged-dimer/data/train-id0.xyz`（随包） | 10 个 extxyz 结构，23 原子 C/H/N/O，含 energy 与 forces |
| 评估集 | `example_lr/charged-dimer/data/test-id0.xyz`（随包） | 3 个 extxyz 结构，23 原子，含 energy 与 forces |
| 共享 helper | `aimlab-tools/tests/hotpp_test_common.py` | 环境探测、隔离目录与产物检查 |

wrapper 把配置复制为 `run-eval/input.yaml`，数据复制到 `run-eval/data/`；只复制，不修改仓库内资源。

## 最简配置

- 设备：`--device cuda`（与 adapter 固定值一致）；`--datatype ase`；
- `properties` 使用 CLI 默认 `energy forces`（Studio 当前不传覆盖）；
- `--num_workers 0`：仅为 3 个测试结构避免启动 DataLoader worker 进程，是测试环境设置，不是科学参数；
- batch 默认 32（3 个结构一批）；
- 前置训练：1 epoch、batch 4/3、单 GPU；
- 参考用时：前置训练秒到分钟级，eval 本身为秒级；本用例未在声明提交时实际执行（只做了声明与文件闭包检查）。

## 执行

```text
cd <empty work dir>
python <repo-root>/aimlab-tools/tests/eval/run-test.py
```

交付包布局下执行 `<id>-tests/eval/run-test.py`；自动布局推断失败时加 `--repo-root <path to the hotpp checkout>`。输出目录为当前工作目录下的 `run-eval/`（已存在时 wrapper 会先删除重建）。

环境缺依赖或缺 CUDA 设备时 wrapper 退出码 2（`blocked`），不伪报成功。

## 预期输出

工作目录 `run-eval/` 下：

- `model/best.pt`：前置最小训练生成的 eager 模型；
- `output_energy.npy`：每个结构的能量预测（3 条）；
- `output_forces.npy`：每个原子的力预测（69 行 = 3×23）；
- `target_energy.npy`、`target_forces.npy`：与预测对齐的目标值；
- `n_atoms.npy`：每个结构的原子数 `[23, 23, 23]`。

## 通过标准

逐项标准与 `manifest.json` 中 `tests.cases[id=hotpp.eval.basic].pass_criteria` 一致：

1. 环境检查通过：Python>=3.8；numpy/ase/yaml/torch/pytorch_lightning/hotpp 可导入；`torch.cuda.is_available()` 为真且至少 1 个 CUDA 设备；
2. 前置最小训练退出码 0 且 `run-eval/model/best.pt` 存在；
3. `eval -m model/best.pt -d data/test-id0.xyz --device cuda --datatype ase --num_workers 0` 退出码 0；
4. `output_energy.npy`、`output_forces.npy`、`target_energy.npy`、`target_forces.npy`、`n_atoms.npy` 存在且可 `np.load(..., allow_pickle=True)`；
5. `n_atoms.npy` 等于 ase 读取 `test-id0.xyz` 得到的结构原子数 `[23, 23, 23]`；
6. `output_energy.npy` 条目数为 3，`output_forces.npy` 行数为 69；
7. wrapper 退出码 0 且最后一行 `HOTPP_AIMLAB_TEST_RESULT` 的 `status` 为 `passed`。

## 结果记录

保存完整 stdout/stderr、最终 `HOTPP_AIMLAB_TEST_RESULT {...}` JSON（含环境版本、CUDA 设备、运行目录、产物形状与检查列表）以及退出码。未通过时保留 `run-eval/` 目录并记录失败原因；重跑前核对该目录将重建。测试通过只证明 eval 命令在用户环境可运行并产出承诺数组，不证明数值精度、科学正确性或 properties 的完整覆盖（默认仅 energy/forces，不含 dipole/virial 等）。
