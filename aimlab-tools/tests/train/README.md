# hotpp.train.basic — 最小训练接入用例

## 功能

调用与生产声明等价的最小训练入口（生产声明为 `{executable:hotpp} train -i {input-yaml} -o model`；wrapper 以当前解释器执行等价的 `python -m hotpp.entrypoints.main train -i input.yaml -o model`），在跟踪的小数据集上训练 1 个 epoch，并检查承诺产物。检查范围是：用户环境安装/依赖、CUDA 设备、真实入口、退出状态和产物结构；不检查代码正确性、数值精度或收敛。

## 输入

| 资源 | 位置 | 说明 |
| --- | --- | --- |
| 训练配置 | `aimlab-tools/tests/train/input.yaml` | 1-epoch 最小配置；`Data.path: data`，`trainSet: train-id0.xyz`，`testSet: test-id0.xyz`，`device: cuda` |
| 训练集 | `example_lr/charged-dimer/data/train-id0.xyz`（随包） | 10 个 extxyz 结构，23 原子 C/H/N/O，含 energy 与 forces 标签 |
| 验证集 | `example_lr/charged-dimer/data/test-id0.xyz`（随包） | 3 个 extxyz 结构，同上标签 |
| 共享 helper | `aimlab-tools/tests/hotpp_test_common.py` | 环境探测、隔离目录与产物检查 |

wrapper 把配置复制为 `run-train/input.yaml`，把数据复制到 `run-train/data/{train-id0.xyz,test-id0.xyz}`；只复制，不修改仓库内资源。

## 最简配置

- 数据规模：10 训练结构 + 3 验证结构（23 原子/结构）；
- 模型：`nEmbedding 16`、`nLayer 1`、`nHidden 16`、`besselMLP nBasis 8`（取自 `benchmarks/training_fast_20260911/best_input.yaml` 的已验证小配置）；
- 预算：`maxEpoch: 1`，batch 4/3，`warmupSteps: 0`，`LrScheduler: constant`；
- 设备与并行：单 GPU（`device: cuda`），`Data.numWorkers: 0`，单进程；
- 参考用时：1 个 epoch 的微型训练在单卡上通常为秒到分钟级；本用例未在声明提交时实际执行（只做了声明与文件闭包检查）。

## 执行

```text
cd <empty work dir>
python <repo-root>/aimlab-tools/tests/train/run-test.py
```

交付包布局下执行 `<id>-tests/train/run-test.py`；自动布局推断失败时加 `--repo-root <path to the hotpp checkout>`。输出目录为当前工作目录下的 `run-train/`（已存在时 wrapper 会先删除重建）。

环境缺依赖或缺 CUDA 设备时 wrapper 退出码 2（`blocked`），不伪报成功。

## 预期输出

- `run-train/model/best.pt`：验证集最优的完整 eager 模型（`torch.save`）；
- `run-train/model/best.ckpt`：与 best.pt 同一次验证保存的 Lightning checkpoint；
- `run-train/metadata.yaml`：含 `cutoff`、`elements`、`ground_energy`、`std`、`mean`、`nNeighbor`；
- 复制出的配置里 `-o model` 对应目录名即 `model/`；训练日志（`log.txt`、TensorBoard 事件）也落在 `run-train/`。

## 通过标准

逐项标准与 `manifest.json` 中 `tests.cases[id=hotpp.train.basic].pass_criteria` 一致：

1. 环境检查通过：Python>=3.8；numpy/ase/yaml/torch/pytorch_lightning/hotpp 可导入；`torch.cuda.is_available()` 为真且至少 1 个 CUDA 设备；
2. `python -m hotpp.entrypoints.main -v` 退出码 0 且输出非空版本字符串；
3. `train -i input.yaml -o model` 退出码 0；
4. `model/best.pt` 存在、非空、`torch.load(map_location="cpu", weights_only=False)` 成功，`cutoff` 等于 5.0，`all_elements` 为 1/6/7/8；
5. `model/best.ckpt` 存在且非空；
6. `metadata.yaml` 可解析且含上述键；
7. wrapper 退出码 0 且最后一行 `HOTPP_AIMLAB_TEST_RESULT` 的 `status` 为 `passed`。

## 结果记录

保存完整 stdout/stderr、最终 `HOTPP_AIMLAB_TEST_RESULT {...}` JSON（含环境版本、CUDA 设备、运行目录、产物路径与检查列表）以及退出码。未通过时保留 `run-train/` 目录并记录失败原因；重跑前核对该目录将重建。测试通过只证明训练在用户环境可运行并产出承诺文件，不证明模型精度或收敛。
