# hotpp.export.basic — 最小导出接入用例

## 功能

调用与生产声明等价的最小导出入口（生产声明为 `{executable:hotpp} freeze {model-file} -s {symbols} -o infer.pt --double -d cuda`，符号数组按元素展开；wrapper 以当前解释器执行等价的 `python -m hotpp.entrypoints.main freeze ... -s C N O H ...`），把 eager 模型导出为 ASE 与 LAMMPS 两个 TorchScript 产物并检查承诺产物。检查范围是：用户环境安装/依赖、CUDA 设备、真实入口、退出状态和产物可载入性；不检查代码正确性、推理数值正确性或收敛。

由于本仓库没有跟踪完整 eager 模型文件，用例会先执行与 `hotpp.train.basic` 相同的一次 1-epoch 最小训练，把生成的 `model/best.pt` 作为**前置**（前置的退出码也被检查，但它不属于被验证功能；断言针对 freeze 命令与产物）。

## 输入

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 前置训练配置 | `aimlab-tools/tests/export/input.yaml` | 与 train 用例相同的 1-epoch 最小配置（`device: cuda`） |
| 前置训练集 | `example_lr/charged-dimer/data/train-id0.xyz`（随包） | 10 个 extxyz 结构，23 原子 C/H/N/O，含 energy 与 forces |
| 前置验证集 | `example_lr/charged-dimer/data/test-id0.xyz`（随包） | 3 个 extxyz 结构，同上 |
| 共享 helper | `aimlab-tools/tests/hotpp_test_common.py` | 环境探测、隔离目录与产物检查 |

符号数组固定为测试选择 `["C", "N", "O", "H"]`（覆盖数据中的 C/H/N/O；顺序即 LAMMPS 类型顺序，是测试选择而非科学推荐）。wrapper 把配置复制为 `run-export/input.yaml`，数据复制到 `run-export/data/`；只复制，不修改仓库内资源。

## 最简配置

- 设备：`-d cuda`（与 adapter 固定值一致）；
- 精度：`--double`（与 adapter 固定值一致；教程中的 CPU/float32 默认不适用于本 Studio 路由）；
- 输出：`-o infer.pt`，实际产物为 `ase-infer.pt` 与 `lammps-infer.pt`；
- 符号：`-s C N O H`；
- 前置训练：1 epoch、batch 4/3、单 GPU；
- 参考用时：前置训练秒到分钟级，freeze 本身为秒级；本用例未在声明提交时实际执行（只做了声明与文件闭包检查）。

## 执行

```text
cd <empty work dir>
python <repo-root>/aimlab-tools/tests/export/run-test.py
```

交付包布局下执行 `<id>-tests/export/run-test.py`；自动布局推断失败时加 `--repo-root <path to the hotpp checkout>`。输出目录为当前工作目录下的 `run-export/`（已存在时 wrapper 会先删除重建）。

环境缺依赖或缺 CUDA 设备时 wrapper 退出码 2（`blocked`），不伪报成功。

## 预期输出

工作目录 `run-export/` 下：

- `model/best.pt`：前置最小训练生成的 eager 模型；
- `ase-infer.pt`：ASE 原子序数语义的 TorchScript 归档；
- `lammps-infer.pt`：按 `-s` 顺序重映射嵌入的 LAMMPS 语义 TorchScript 归档（与 `ase-infer.pt` 不可互换）。

## 通过标准

逐项标准与 `manifest.json` 中 `tests.cases[id=hotpp.export.basic].pass_criteria` 一致：

1. 环境检查通过：Python>=3.8；numpy/ase/yaml/torch/pytorch_lightning/hotpp 可导入；`torch.cuda.is_available()` 为真且至少 1 个 CUDA 设备；
2. 前置最小训练退出码 0 且 `run-export/model/best.pt` 存在；
3. `freeze model/best.pt -s C N O H -o infer.pt --double -d cuda` 退出码 0；
4. `ase-infer.pt` 与 `lammps-infer.pt` 存在且非空；
5. 两个产物均可用 `torch.jit.load(..., map_location="cpu")` 载入且含参数；
6. `ase-infer.pt` 的第一个参数为 float64（对应适配器固定的 `--double`）；
7. wrapper 退出码 0 且最后一行 `HOTPP_AIMLAB_TEST_RESULT` 的 `status` 为 `passed`。

## 结果记录

保存完整 stdout/stderr、最终 `HOTPP_AIMLAB_TEST_RESULT {...}` JSON（含环境版本、CUDA 设备、运行目录、产物路径与检查列表）以及退出码。未通过时保留 `run-export/` 目录并记录失败原因；重跑前核对该目录将重建。测试通过只证明 freeze 在用户环境可运行并产出可载入的 TorchScript 文件，不证明 ASE/LAMMPS 消费端的数值正确性、性能或跨后端兼容性。
