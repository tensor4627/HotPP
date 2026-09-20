# HotPP 推理提速开发与合并审查报告

## 1. 交付范围

审查基线：`spintorque` 的 `0b8d88c173b8377a8043fea258398e0282605e59`。
合并审查分支：`hotpp-fast`。

2026-09-11 更新：该分支另合入了 `origin/lr` 的 Ewald/PME 长程功能及其上游示例。
以下速度数字仍只对应原短程模型；长程功能的配置、修复、测试与使用范围见
[长程合并说明](LONG_RANGE_MERGE_CN.md)。

本次整理包括两类独立的改动：

1. **同一势函数的实现优化**：可选 `hotpp.inference.PreparedInference`，保持原模型参数和物理输出，
   改写消息计算布局，使用稳定总能量归约、编译、固定容量及 CUDA Graph。
2. **需要重新训练的读出架构**：`tensorReadout=quadratic/cubic/dpa4c`。
   保留最终张量通道，让其参与能量预测。默认 `none` 继续使用原标量读出。

已有训练、数据转换、ASE/TorchScript 默认入口不自动切换到优化推理。
新增架构不是对原已训练势的等价替换，也不能将其精度/速度与同权重优化混为一个倍数。
原推理优化提交不修改相邻 PyDyn、GPUMD 或 DeepMD 仓库，不纳入本地 checkpoint、训练数据、缓存、日志和历史实验源码副本。
这些本地材料于 2026-09-18 归档到被 Git 忽略的 `test/local_archive_20260918/`，
归档内保留原目录层次；可合并内容集中于生产模块、独立回归检查和本报告。

## 2. 计算链与实际瓶颈

原模型路径为：邻居/输入 → 径向基与几何矩 → 多层张量消息 → 原子特征读出 → 能量归约 → 坐标/形变反向求导。
小体系主要受大量小算子和 Python/autograd/kernel 调度影响；大体系更多受边数、通道宽度、张量阶数及层数影响。
初始碳模型五层、宽度 64、cutoff 3 Å。64 原子 profiler 约 1711 个 CUDA 事件，
设备事件合计约 4.10 ms，而无 profiler 的 eager 调用约 22 ms；单独增加 Graph 对 4096 原子收益很小。

因此优化顺序是减少边上重复线性运算、改善矩阵布局，再减少调度；固定图和邻居更新策略属于运行时层。
HotPP 的 `PreparedInference` 接收已经准备好的物理邻居；邻居列表/MD 积分由调用者管理。

## 3. 全部优化点与取舍

| 优化点 | 做法与前提 | 当前状态 |
|---|---|---|
| 冻结参数、一阶推理 | eval、requires_grad=False、create_graph=False；保留对几何求导 | 原接口已有；不是人为增加的慢基线 |
| 去除无用 edge 初始化 | no_update 模型不再计算随后不使用的初始边嵌入 | 保留 |
| 节点线性前移 | U(h[j]) = U(h)[j]，从每条边计算改成每个节点计算 | 保留，限 node_j |
| 耦合线性后移 | 无偏置线性与邻居求和交换，先 scatter 后线性 | 保留；逐耦合路径 scatter 数量增加，单项不保证更快 |
| 高维 Linear 展平 | 前导维合并成二维 GEMM，再恢复形状 | 默认保留，可关闭 |
| 未使用径向阶剪枝 | 仅构造实际张量耦合用到的径向阶 | 保留 |
| 共享径向计算缓存 | 同一径向模块的结果复用 | 历史消融候选，生产未启用；本轮删除休眠分支 |
| torch.compile | 固定形状，融合前向和反向中的元素操作 | 默认保留，可关闭以降低启动成本 |
| CUDA Graph | 捕获模型和一阶求导，重放时更新输入 | 保留；每个并发调用者使用独立 runtime |
| 稳定能量归约 | 物化原子输出后，在编译图外使用原生 FP64 求和，仍被 CUDA Graph 捕获 | 保留；网络本身仍为 FP32 |
| 形变准备边界 | 保留原 force/virial 定义，将 add_scaling 放在编译边界外 | 保留；未用 allow_unused/补零掩盖求导问题 |
| 固定边容量 | 默认 20% 余量、256 倍数；cutoff 外自环补齐；容量不足重捕获 | 保留 |
| 分散补齐边 | 虚边自环分散到所有原子，避免全部 scatter 到原子 0 | 默认保留；缩短物理边列表时恢复虚边 |
| 持久输入 staging | 在已分配图缓冲区直接复制/转换输入，支持容量内变长边 | 保留；PyDyn 使用该接口 |
| 编译缓存门槛 | 捕获作用域将 recompile_limit 提至 64，超限报错，退出恢复原设置 | 保留，防止静默回退 eager |
| 径向线性折叠 | 最后 MLP 线性层与后续无偏置 mixing 合并；系数 FP64 计算后转回模型 dtype | 可选 fuse_radial；模型相关，默认关闭 |
| 径向插值表 | C2 五次 Hermite，间隔 0.02/0.01/0.005 Å，保留解析 cutoff | 数值通过，但无稳定跨规模优势，未并入生产 |
| 分段聚合 | 改变邻居归约实现 | 数值通过但变慢，未并入生产 |
| 收紧容量 | GaN 专项尝试 1.05；碳尝试 1.1 | 可能触发昂贵重捕获；默认仍 1.2 |
| TF32 / BF16 | 放宽矩阵运算精度 | 力误差不合格，拒绝；当前要求 FP32 matmul highest |
| 二次/三次读出 | rank 0/1/2 的投影与显式标量收缩 | 可选新架构，已有单种子训练结果 |
| DPA4C 风格紧凑读出 | 压缩角向通道、Gram、投影 112/222、复用 Qv 的 quartic | 可选新架构，仅完成数值和随机权重速度验证 |
| 通用 trace-cube 展开 | 对原 cubic 的任意 3×3 张量展开 tr(Q³) | 历史实验脚本未执行，不计入已获得收益 |
| 手写 mega-kernel、蒸馏 | 可能的后续方案 | 未实现，不计入交付收益 |

相邻 PyDyn 的配套优化包括 skin/Verlet 邻居缓存、一次 flatnonzero 压缩、融合 cutoff/位移检查、
fresh 力求值、DLPack/持久输入、明确输出复制所有权，以及纯 NVE 的融合半 kick/drift。
它们属于端到端结果的组成部分，**不在这个 HotPP 分支中交付**。
标准系综、历史偏置和会修改几何的 observer 应遵守 PyDyn 对应接口；不能用纯 NVE 假设替代通用计算路径。

## 4. 速度证据：基线必须逐组解释

### 4.1 初始碳模型消融

RTX 4090，严格 FP32 网络，E+F。早期候选通常每项三个窗口；下表倍数是各候选相对同组 eager，不能相乘。

| 候选 | 64 原子 | 4096 原子 |
|---|---:|---:|
| TorchScript | 1.26× | 1.03× |
| 去除初始 edge | 0.97× | 0.99× |
| 节点线性前移 | 0.93× | 1.05× |
| 耦合线性后移 | 0.91× | 1.88× |
| 两项重排 | 0.92× | 2.00× |
| Linear 展平 | 0.93× | 1.57× |
| 重排 + 展平 | 0.98× | 2.16× |
| 原结构 + Graph | 6.11× | 1.02× |
| 重排 + Graph | 7.94× | 2.16× |
| 重排 + 展平 + Graph | 8.51× | 2.38× |
| 原结构 + compile + Graph | 13.14× | 1.98× |
| 重排 + compile + Graph | 15.03× | 5.68× |
| 重排 + 展平 + compile | 3.58× | 9.25× |
| 重排 + 展平 + compile + Graph，早期 | 16.58× | 9.68× |
| 加稳定归约后的最终组合，三次独立进程 | 17.52× | 9.75× |

最终 GPU 常驻 E+F：

| 原子数 | eager ms | 最终组合 ms | 三进程配对加速比中位数 |
|---:|---:|---:|---:|
| 64 | 22.572 | 1.288 | 17.52× |
| 256 | 22.102 | 1.431 | 15.30× |
| 1152 | 27.826 | 3.054 | 9.11× |
| 4096 | 99.219 | 10.182 | 9.75× |

倍数是每次进程前后 eager 平均值与候选耗时之比的中位数，因此不一定等于两列汇总耗时直接相除。
数据：本地 `test/local_archive_20260918/benchmarks/inference_20260904/final_repeat_{1,2,3}.json`、同目录 `all_attempts.csv`。

径向插值表与编译组合，64 原子 E/F/virial 为 1.236 vs 精确计算 1.351 ms（额外约 1.09×）；
4096 原子为 11.454 vs 11.411 ms，没有收益。TF32 的 64/4096 原子最大力误差为 0.00392/0.00644 eV/Å，
BF16 为 0.691/13.915 eV/Å，超过预设阈值，未采用。
水原生 dipole/polarizability 的历史实验分别为 11.38×/10.14×（96 原子），
但生产 `PreparedInference` 只承诺 E/F/virial/stress，不把这些张量实验当作该 API 已支持的功能。

### 4.2 邻居与 MD 端到端

首次 ASE 风格 CPU 坐标 → 邻居 → GPU → CPU 输出的移动帧测试，对同设备 FP32 TorchScript：

| 原子数 | 原路径 ms | 优化模型但逐步建邻居 ms | 优化 + skin ms | 端到端倍数 |
|---:|---:|---:|---:|---:|
| 64 | 20.255 | 3.859 | 2.312 | 8.76× |
| 256 | 22.335 | 6.876 | 3.622 | 6.17× |
| 1152 | 40.800 | 19.228 | 8.840 | 4.62× |
| 4096 | 154.464 | 93.786 | 31.517 | 4.90× |

数据：本地 `test/local_archive_20260918/benchmarks/inference_20260904/end_to_end.json`，包含重建及重捕获计数。

9 月 8 日与 PyDyn 联合优化的碳结果，对照是**当时已优化的实现**，每版五次 200 步实际移动 NVE：

| 原子数 | 旧 ms/步 | 新 ms/步 | 进一步加速 |
|---:|---:|---:|---:|
| 64 | 3.231 | 2.298 | 1.41× |
| 256 | 3.474 | 2.535 | 1.37× |
| 1152 | 5.911 | 4.361 | 1.36× |
| 4096 | 15.832 | 12.543 | 1.26× |
| 13824 | 54.211 | 44.633 | 1.21× |

GaN 单层部分配对为 1000/8000/16000 原子 1.39×/2.07×/2.10×（4/4/3 对），用户停止后未补齐完整矩阵。
该轮早期 S01–S08 是累计方案；S09–S12 对 S08，不代表独立优化点的因果倍数。
分段聚合在 GaN 8000 原子一/二层为 0.74×/0.48×；径向折叠对 S08 的一/二/五层为 1.27×/0.91×/0.92×。
同图、同几何、同容量交错诊断中，仅分散虚边使 GaN 五层 8000 原子 Graph 从 51.513 降为 21.915 ms（2.35×）。
来源：相邻仓库 `pydyn/docs/HOTPP_REVIEW_20260908.md` 与 `pydyn/benchmarks/hotpp_review_20260908/all_attempts.csv`。
这些数据包括 PyDyn 更改，不与首次 HotPP 倍数相乘，也不归因于本分支单个模块。

### 4.3 读出架构实验

相同 GaN 划分（train/valid/test 为 2528/282/723）、宽度 16、一个消息层、种子 20260910。
按验证损失选 checkpoint，test 不参与选择。带 virial 的 test 为 434 帧；不将缺失 virial 当零标签。

| 读出 | 参数量 | test E eV/atom | test F eV/Å | test virial eV/atom | 8000 原子优化 E+F ms |
|---|---:|---:|---:|---:|---:|
| 原标量 | 3585 | 0.170865 | 0.813080 | 0.267752 | 0.9714 |
| quadratic | 6433 | 0.096336 | 0.653136 | 0.233085 | 2.6758 |
| cubic | 6945 | 0.092346 | 0.617224 | 0.216880 | 5.1298 |

数据：本地 `test/local_archive_20260918/benchmarks/single_layer_readout_20260910/runs/*/{selection,test_metrics}.json` 和该实验目录下的 `speed/*_r1.json`。
新读出提高本次拟合精度，同时增加保留 rank 1/2 的成本；不能声称其比原标量单层快。
双层、剩余重复、训练后命令行验收及新展开实验按用户要求取消；未完成部分不作为证据。

`dpa4c` 适配器宽度 16 时，保留 16 个原标量和 16 个迹标量，向量/STF 压缩为 4/4 通道，
Gram 为 10+10 项，高阶投影为 4/2 通道，112/222/quartic 为 20/4/8 项，输入能量 MLP 共 84 项。
STF 使用正交 5 分量；反对称 rank-2 不进入读出；只在读出入口压缩，消息阶段仍是 HotPP 全宽通道。
112 使用 -1/sqrt(5)，222 未做 DPA4C Gaunt 单位范数归一化；参数化、排序和基底不保证与 DeepMD 一致。
它不支持加载 DPA4C 权重，也没有 l=3/4 特征。

相同随机主干的 8000 原子短测：quadratic 2.7827 ms、cubic 5.0812 ms、dpa4c 2.7881 ms。
新方案与二次基本同速，比三次约快 1.82×，参数量 5865；一次进程三个窗口、尚未训练，无新 RMSE。
数据：本地 `benchmarks/dpa4c_readout_20260910/{speed_probe,validation}.json`。

### 4.4 最近 100/1000 原子测试的适用限制

本地 `benchmarks/hotpp_before_after_20260910.json` 使用已训练 cubic_1l，同权重 eager → PreparedInference：

| 原子数 | 物理有向边 | eager ms | 优化 ms | 加速比 |
|---:|---:|---:|---:|---:|
| 100 | 1628 | 4.8463 | 0.3199 | 15.15× |
| 1000 | 47000 | 5.5464 | 0.7119 | 7.79× |

这是一次进程三个稳态窗口，**未使用新 DPA4C 读出**。100 原子通过截取大结构得到，但保留大晶胞，
每原子仅约 16.3 条边，而 1000 原子约 47 条边，因此不是同密度周期体相的规模曲线。
结果仍能说明这两个具体输入上的同权重运行时收益；不用于推断统一密度下的尺寸依赖或完整 MD 吞吐。
启动前成功两次门禁为 8%/1%。前一次启动实际上在第一次门禁的 28% 时退出，早先描述为“第二次门禁失败”不准确。

## 5. 数值、生命周期与调用契约

- 精度门槛：完整同权重 FP64 为参考，E ≤ 1e-4 eV/atom、F ≤ 1e-3 eV/Å、virial ≤ 1e-3 eV/atom。
- 首轮整图编译曾出现 1152 原子能量偏差约 0.187 eV/atom，而力仍正确；稳定归约边界修复后复验。
- 原 FP32 总能量归约在 4096 原子的误差约 8.10e-4 eV/atom，改 FP64 归约后约 2.51e-7；不能用原有较差求和当真值。
- 形变、平移/旋转、邻居变化、非单位 scaling 和移动坐标必须参与验证。
- 历史 100 步 × 0.1 fs 双轨迹 NVE 属于短回归，不是长期 MD 稳定性认证。
- Graph 输出由下一次调用覆盖；需要保存时 clone。静态输入键变化须重建 runtime；一个 runtime 不支持并发调用。
- staged virial/stress 要求 scaling 静态；非 staged 可变化。边数容量内变化不重捕获，超容量或原子数变化重捕获。
- 初始化开销包括复制、编译和捕获。稳态倍数不等于首次调用倍数；缓存命中启动也不等于冷启动。
- Graph 私有池、Torch reserved 和邻居后端内存池的统计边界不同，不据 allocated 单项宣称总显存降低。
- 支持普通 MiaoNet、node_j、无 edge update、冻结参数和一阶 E/F/virial/stress；无自旋或训练优化承诺。

## 6. 本次从头审阅与简化

审阅对象包括 `inference.py` 的全部布局变换、归约、捕获、重放、容量/补齐和径向折叠，
三个新读出的输入表征与收缩，以及 `get_model`/`MiaoNet` 的接入和旧模型加载。
也核对了 PyDyn 对公开构造参数、graph/key/capacity 失效处理的实际依赖。

- 删除生产从未启用的 node_linear_first/linear_after_scatter/skip_unused_edge/cache_shared_radial 消融分支；
  保留当前实际使用的代数改写。历史消融脚本不修改。
- 模型只深复制一次。Linear 布局替换作用于已分离的推理副本，不再复制整个模型第二次。
- 将新张量读出放入独立 `tensor_readout.py`；原 `readout.py` 仅增加兼容导出，保留旧 pickle 加载路径。
- 二次、三次和 DPA4C 读出共享能量 MLP 的 forward，保持已有参数名、维度和收缩顺序。
- 保留 Graph padding、数值编译边界和 staged 输入契约；不为减少行数移除已验证的数值防护。
- 原始与本次验证材料均保存在本地 `benchmarks/merge_review_20260910/`，不把历史日志或训练产物塞入合并差异。

## 7. 合并与复现

建议先审查运行时优化提交，再审查可选读出提交。两类更改的科学含义不同，允许人工分别检查。
生产 API：

```python
from hotpp.inference import PreparedInference

# model 为已恢复的 CUDA eager HotPP 模型，batch 为单结构 CUDA 张量字典。
runtime = PreparedInference(model, properties=("energy", "forces"))
prediction = runtime(batch)
forces = prediction["forces_p"].clone()  # 保存时复制 Graph 输出。
```

新架构训练配置（其它数据、损失与训练设置按项目正常配置）：

```yaml
Model:
  net: miao
  eleMode: none
  nLayer: 1
  nEmbedding: 16
  nHidden: 16
  maxRWay: 2
  maxOutWay: 2
  tensorReadout: dpa4c
```

运行环境为既有 WSL Python 3.12 / PyTorch 2.11.0+cu128 / RTX 4090，ASE 3.26；不改变全局依赖。
可选推理模块使用当前 PyTorch 的编译配置接口，未验证任意旧 PyTorch 版本；原项目基础安装要求不因此扩大。

可合并的回归检查不依赖本地训练数据或绝对路径：

```bash
python -m pytest unittests/test_inference.py -q
# GPU 确认空闲后，显式开启编译、staging 和重捕获检查：
HOTPP_TEST_CUDA=1 python -m pytest unittests/test_inference.py -q
```

本机使用已有 `test/local_archive_20260918/benchmarks/inference_20260904/run_wsl.sh` 环境入口。新 CPU 检查与既有数据转换、
元素顺序、自旋扩展检查合计 36 项通过（另 3 项 CUDA 检查在 CPU 命令中按设计跳过）。
精简前快照与当前实现的四种读出模式在一致冻结状态下，CPU FP64 E/F/virial/stress 逐元素完全一致。
三个已经训练的 scalar/quadratic/cubic `.pt` 均实际加载成功，并通过重排后的完整输出检查。
本地原始验收记录为 `benchmarks/merge_review_20260910/{cpu_tests.xml,audit.json}`。

GPU 两次间隔检查为 14%/9%，随后 3 项 CUDA 回归全部通过，覆盖未编译/编译两种 Graph 路径、
FP64 坐标与 int32 边输入 staging、非单位 scaling、移动坐标、输出缓冲区所有权、容量内边数缩短/恢复、
超容量及原子数变化重捕获，以及完整 FP64 E/F/virial/stress 对照。
记录：`benchmarks/merge_review_20260910/{cuda_gate.json,cuda_tests.xml}`。

复现本轮完整 CPU 命令：

```bash
python -m pytest unittests/test_inference.py unittests/test_stats_element_order.py unittests/test_transform.py unittests/test_spinmiao_extensions.py unittests/test_element_spin_radial.py -q
```

截至 `902c4fa` 的原推理优化提交只涉及 8 个可合并文件：新增 `hotpp/inference.py`、`hotpp/layer/tensor_readout.py`、
`unittests/test_inference.py`、本报告，以及 `train.py`、`miao.py`、`readout.py`、`README.md` 的小范围接入。
相对本轮开始前的实现，推理模块由 625 行精简为 564 行；原有生产文件中仅保留配置、构造和兼容导出的必要差异。
本轮发现的两个测试假设已修正：原模型包含本来就冻结的参数，应比较前后标志；
精简前后对照应使用相同 requires_grad 状态，不能把不同后端计算路径的舍入差当成改写误差。

审查上述原推理优化提交可使用（之后的长程合并另见专项说明）：

```bash
git diff --stat 0b8d88c..902c4fa
git diff 0b8d88c..902c4fa -- hotpp
git log --oneline 0b8d88c..902c4fa
```

历史速度反映相应日期的实现和硬件，不自动视为清理后代码的重新测速。
