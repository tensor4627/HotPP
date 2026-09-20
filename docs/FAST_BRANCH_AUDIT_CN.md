# fast 分支发布核对（2026-09-20）

本地开发分支为 `hotpp-fast`，发布目标为 `tensor4627/fast`。
本次核对的实现基线为 `37dc63676fce590d5651ca1e8d67f491c2eb0c73`。
对比本地 `NetQ`、`LES-NetQ` 的差异，并检查正式开发报告、实现入口和回归测试后，
确认此前正式保留的通用加速策略已包含在该基线中，无需补合并电荷研究分支。

## 包含的策略

| 范围 | 已包含的实现 | 主要代码 |
|---|---|---|
| 短程推理 | 节点/耦合线性映射重排、高维 Linear 展平、跳过无用边嵌入和径向阶、原生 FP64 能量归约 | `hotpp/inference.py` |
| 推理运行时 | `torch.compile`、CUDA Graph、边容量及分散 padding、持久输入缓冲、可选径向线性折叠、重捕获和编译缓存边界检查 | `hotpp/inference.py` |
| 可选读出 | quadratic、cubic、DPA4C 紧凑不变量读出；能量与电荷/偶极头共用主干 | `hotpp/layer/tensor_readout.py`、`hotpp/model/miao.py` |
| 长程推理 | Ewald 波矢/PME 网格缓存、固定晶胞 Green 函数缓存、PME 电荷/偶极共用散射、频域能量及 rFFT 重数、Ewald 实数结构因子和三分量点积 | `hotpp/long_range_inference.py` |
| 训练 | 参数共享的布局重排、函数式力/应变导数、动态 N/E 编译、按原始 PME 网格分组、多极矩/显式长程导数/神经网络响应拆分编译、偏置归约修正 | `hotpp/training.py`、`hotpp/training_long_range.py`、`hotpp/training_pme.py` |
| 数据及优化器 | PT 数据 CPU 视图缓存、persistent workers/prefetch 配置、single/foreach/fused 优化器选择、原 checkpoint 键兼容 | `hotpp/data/`、`hotpp/model/model_interface.py` |
| 一致性整理 | 普通模型、缓存推理、批训练共用 PME 几何/Green/自能表达，ASE 传入晶胞 | `hotpp/model/electrostatics.py`、`interface/ase/hotase.py` |

历史提交依次包括 `1c8f137`（推理）、`e520a7c`（读出）、`1e83e3b`（回归与文档）、
`81a428b`（长程）、`629e9a6`（训练）、`37dc636`（一致性及环境整理）；均为发布基线的祖先或基线本身。

“包含”指已实现并正式保留，并非所有选项默认开启。训练默认仍为
`Train.acceleration.mode: none`；推理通过 `PreparedInference` 显式启用。
可选新读出需要重新训练，不能视为旧模型的等价提速。

径向插值表、分段聚合、未启用的历史缓存候选以及未通过精度验证的 TF32/BF16 路线
未列入生产策略。NetQ 的条件化、软电荷损失，以及 LES-NetQ 的硬投影及相关编译规避
属于电荷模型功能，不是该纯加速分支缺失的通用优化。

## 本次验证与整理

在现有 WSL 环境执行：

```bash
python3 -m pytest unittests/test_inference.py unittests/test_long_range.py \
  unittests/test_long_range_inference.py unittests/test_training_acceleration.py \
  unittests/test_pme_audit.py -q
```

结果为 **77 passed，10 skipped**。覆盖读出不变性及导数、模型序列化、布局等价性、
长程能量及导数、训练参数梯度、checkpoint 键/恢复及独立 FP64 PME 倒空间求和。
10 项跳过均为未启用的 GPU 测试；本次没有重跑 GPU 编译、CUDA Graph 或速度基准，
不将历史速度报告作为本次新测结果。JUnit 保存在被忽略的
`test/hotpp_fast_release_20260920/cpu.xml`。

新出现的本地模型比较脚本、转换模型及数据划分移入
`test/hotpp_fast_release_20260920/local_artifacts/`，逐文件核对移动前后 SHA256；
清单为同级 `archive_manifest.json`。此前实验材料仍在 `test/local_archive_20260918/`。
历史脚本可能含原始绝对路径，复用前需调整。归档文件不随 Git 发布。
正式源码和已跟踪回归/基准文件未改动；本次提交仅整理文档及忽略规则说明。
