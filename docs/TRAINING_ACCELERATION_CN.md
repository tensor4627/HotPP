# HotPP 训练加速实验：PME 优先（2026-09-11）

本报告比较 `hotpp-fast` 上本轮修改前的普通训练路径（基准提交 `81a428b`）和新增的可选训练运行时。
固定 MiaoNet **1 层、16 通道、DPA4C 类读出**，不做双层实验。推理加速比不用于代替训练加速比。

本轮重点为 **PME**。最终选中“完整 batch 神经网络 + 按原网格分组的 PME + 链式求导拆分编译”：
稳定训练由 **69.98 降至 10.71 s/epoch，6.53×**；计入首次编译、验证和存盘，
5 轮由 **398.12 降至 250.55 s，1.59×**。这是所测模型、数据和硬件范围内的选择。

Ewald 不再扩展实验。PME 使用原网格策略、0.28 Å 网格参数、
7 阶插值、电荷与偶极、自能项。原始训练集有 572 种网格，batch 16 通常含 13–15 个网格组。
分组只用于 batch 内部执行，预测值按原结构与原子顺序拼回后求一次原始损失。

## 计算框架与实现

PT 数据保存已生成的邻居边、周期偏移和标签。`PtData` 首次按结构建立 CPU 视图缓存，
`atoms_collate_fn` 合并结构并平移边索引，Lightning 负责传输、反传、裁剪、优化器和验证。
基线中训练力需要先计算 `-dE/dr`，随后力损失反传需要 `d²E/(dθ dr)`；virial 同样涉及参数与应变的混合二阶导数。
因此，冻结权重、折叠可学习径向矩阵或直接复用推理 CUDA Graph 均不能作为等价训练优化。

新增的 `hotpp.training.TrainingRuntime` 采用以下路径：

1. 重排无偏置线性映射与 gather/scatter 的顺序，跳过不使用的初始边嵌入。
2. 使用 `torch.func.grad` 展开力和应变导数，再让 `torch.compile` 捕获预测、原有损失及其反传。
   显式提供结构数，避免能量聚合为确定输出大小而读取 GPU 标量。
   PME 分别编译多极矩、显式长程导数和神经网络响应；合并后使用原损失。
3. 参数和 buffer 仍由普通模型拥有，运行时借用同一对象；不冻结训练参数、不折叠随更新变化的权重。
   checkpoint 的原有键和普通 `.pt` 模型格式保持兼容。
4. 优化器可选择 `auto / single / foreach / fused`；数据加载可配置 persistent workers 和 prefetch。
   默认 `Train.acceleration.mode: none`，现有配置保持普通训练路径。
5. PME 只合并相同原始网格的结构，完整预测按原顺序拼回后求一次原始损失。
   常数能量均值和输出偏置用 `n_atoms` 的实际张量值累加，偏置仍由原优化器训练。

借鉴的是本地 DPA4C `deepmd/pt_expt/train/training.py` 中先展开训练导数图再编译的思路；
HotPP 实现使用函数式求导，不对整张图盲目删除 `detach`。
有关二阶求导和编译限制，可参照 [PyTorch double backward](https://docs.pytorch.org/tutorials/intermediate/custom_function_double_backward_tutorial.html)
与 [compiler FAQ](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_faq.html)。实际兼容性以本次安装版本实测为准。

本机 PyTorch 2.11 的 PME 动态图触发了 `SLoc(None, None)` 诊断字符串错误。
运行时按 [PyTorch 上游 SLoc 实现](https://github.com/pytorch/pytorch/blob/main/torch/_guards.py)
对空源码位置补空字符串，仅在检测到旧实现出错时在当前 Python 进程应用。
该处理不修改编译形状约束、数值运算或已安装的 PyTorch 文件。

## 动态原子数、边数

编译选项为 `dynamic=True, fullgraph=True`。`fullgraph` 是完整捕获程序，**不是固定数组形状**。
每个 batch 的总原子数 N、总边数 E 可变，不做固定最大图 padding。
短程已在 461/23568、443/23106、450/23772、527/28780 等不同 N/E 上验证连续更新，
切换后的耗时约 6–7 ms。PME 完整训练覆盖 572 种原始网格，最终仅 4 张 Dynamo 图：
多极矩、神经网络响应、单结构 PME 组、多结构 PME 组；0 次 graph break。
正式对照使用原始变尺寸结构和每轮重新打乱的数据。
新的控制流、布局、dtype 或 PME 网格分组仍可能产生新的编译特化；首次编译与重编译必须计入短任务成本。

## 实验条件

- RTX 4090，WSL Ubuntu，PyTorch 2.11.0+cu128；CPU 数学库与 PyTorch 线程均为 1。
- 每个独立 GPU 实验前记录两次不高于 10% 的占用率，间隔约 36 秒；实验串行进行。
- GaN 训练集 2,528 帧，验证集 282 帧；单结构 4–64 原子，训练集共 75,429 原子、4,102,302 条有向边。
- 1,555 个训练结构有 virial 标签；保留原始 missing-value 权重与原损失的分母语义。
  能量、力、virial 权重为 0.5 / 1 / 0.2，cutoff 5 Å。
- 初始权重种子 20260911，DataLoader generator 种子 20260912；AdamW、AMSGrad、学习率、
  原版 warmup、裁剪、每轮验证及模型选择规则一致。
- 短程对照固定 50 epoch、7,900 次更新；PME 对照固定 5 epoch、790 次更新；均为 batch 16。
  采用真实 `LitAtomicModule` / Lightning 路径；
  两边关闭 TensorBoard/进度条，使用相同的 RMSE 与最佳 checkpoint 回调。
- 训练集 SHA256：`3f3e728836f14486a4967c246ac628464a53e72b3ed7fa012387612c558886a1`；
  验证集：`f926098247fde96f3fe5a045f608a99649945b52ecb89841e7c088d2ba6222b6`。
  短程相同初始权重 SHA256：`ed56d691397fd62ab27f15662f43f3d2b8f15f1d3d22ba138173b90035b48d5f`。
  PME 相同初始权重 SHA256：`8f9ca39245317f02a5354e176fa814b5c37e1e395ff89f81e65bd36bc35b609b`。

训练时间从 epoch 开始到验证开始，包含数据拼批、传输和完整参数更新；总 wall time 还包含验证、
存盘和 Trainer 准备。Python 导入、原始数据预处理与 GPU 空闲等待另列于进程记录，不混入更新耗时。
这不是从原始 XYZ 每轮重新生成邻居的测速。

## PME 完整训练对照与最终选择

四条路线使用相同的初始权重、数据顺序和 790 次更新，保留 PME 网格、插值阶数及所有物理项。
编译方使用各自空的 Inductor/Triton 缓存；CUDA 驱动缓存共享。

| 指标 | 原版 PME | 布局优化，不编译 | 整体按网格分组编译 | 最终拆分编译 |
|---|---:|---:|---:|---:|
| 第 2–5 轮训练中位数 | 69.98 s | 42.91 s | 27.59 s | **10.71 s** |
| 稳定训练加速比 | 1.00× | 1.63× | 2.54× | **6.53×** |
| 第 2–5 轮训练 + 验证中位数 | 73.82 s | 46.62 s | 31.37 s | **14.62 s（5.05×）** |
| 第 1 轮训练 | 97.03 s | 59.91 s | 213.31 s | 183.24 s |
| 5 轮含验证/存盘总时间 | 398.12 s | 255.82 s | 347.41 s | **250.55 s** |
| 5 轮总时间加速比 | 1.00× | 1.56× | 1.15× | **1.59×** |
| 峰值 PyTorch 分配显存 | 598.97 MiB | 597.32 MiB | 485.90 MiB | 484.77 MiB |

最终路线训练累计 226.49 s、验证累计 23.29 s、最佳 checkpoint 存盘累计 0.198 s。
总时间还包括 Trainer 准备和最后一次存盘；没有扣掉首轮编译。
拆分编译相对无编译布局的冷启动总时间在本次第 5 轮才反超，而且差距仅约 2%；
因此很短的试跑优先 `mode: layout, longRange: true`，持续训练选 `compile`。

第 5 轮验证 E/F/virial RMSE：原版为 0.773159 / 1.912346 / 0.645887，
最终方案为 0.773158 / 1.912357 / 0.645886；单位依次为 eV/atom、eV/Å、eV/atom。
本组实验验证固定预算内的训练轨迹及性能；**5 轮仍在 warmup 阶段，不用于声称最终收敛精度**。

![PME 相同预算训练与验证曲线](../benchmarks/training_fast_20260911/pme_training_comparison.svg)

驻留 GPU 的 batch 4 筛选如下，均包含完整 E/F/virial 参数更新。
加速比使用各次试验的前后基线均值，不将不同时段的绝对耗时硬拼在一起。

| PME 尝试 | 更新耗时 | 结论 |
|---|---:|---|
| 原版（各次夹测） | 119–129 ms | 基线 |
| 密集网格批处理 + 布局重排 | 85.08 ms | 1.41×，可用于短任务 |
| 修正后的整体分组编译 | 35.13 ms | 3.63×，通过精度检查 |
| 一维网格 + 倒空间度量，不编译 | 101.91 ms | 慢于密集网格布局，未入选 |
| 一维网格 + 倒空间度量，编译 | 35.77 ms | 未改善分组编译速度，未入选 |
| 神经网络 / PME 链式求导拆分编译 | **20.96 ms** | **6.08×，最终入选** |
| 未修正偏置的分组编译 | 34.16 ms | 能量与参数梯度错误，无有效加速比 |

PME 路线还发现并保留了两类失败记录：

- 原始分组编译被 PyTorch 的空源码位置诊断错误中断；仅回补字符串格式化处理后继续。
- 直接编译能量偏置归约虽达到约 34 ms/更新，但能量误差最高 6.24 eV，参数梯度未通过。
  偏差与“原子数差 × 输出偏置 × std”一致。AOT eager 正确，关闭 Inductor 原地缓冲复用仍有偏差。
  已将常数项移出力求导图，按每个结构真实原子数累加；修正后通过全部梯度检查。
  **错误版本的速度不计入有效加速比。**

## PME 神经网络与长程求导拆分

按网格分组并编译整个模型会重复执行神经网络。最新路径把神经网络限制为每个完整 batch 两次前向，
PME 仍按原网格分组。设可学习电荷、偶极为 q(R)、d(R)，则力包含四项：

```
F = -∂E_short/∂R - ∂E_PME/∂R|q,d
    -(∂q/∂R)^T (∂E_PME/∂q) -(∂d/∂R)^T (∂E_PME/∂d)
```

第一遍神经网络输出整个 batch 的 q、d；各 PME 组输出长程能量、显式几何导数以及对 q、d 的导数。
第二遍神经网络用这些系数计算短程及链式法则贡献，再组合成完整 E/F/virial/stress。
训练损失反传继续穿过所有系数和第一遍神经网络，保留 PME Hessian 项及全部参数梯度；**没有冻结电荷或偶极**。
三个编译边界都只需要一次外层反传，因此不依赖已编译函数再做不受支持的 double backward。

同一份已训练 PME checkpoint 的 batch 4（112 原子）完整更新由约 127.4 ms 降至 **20.96 ms，6.08×**。
FP64 E/F/virial、损失和全部参数梯度检查通过；CPU 测试为 24 项通过、1 项 GPU 可选测试跳过。
PME 编译筛选的 E/F/virial 最大绝对差分别为 2.76e-5 eV、1.61e-5 eV/Å、1.62e-4 eV（总量），
损失相对误差 5.82e-7。完整训练记录为 `train_pme_split5`。
筛选门槛为：损失 `atol=rtol=1e-4`；每原子 E/virial 及力分量 `atol=1e-4, rtol=1e-3`；
所有参与训练参数梯度 `atol=2e-5, rtol=3e-3`。CPU FP64 等价测试采用约 1e-9 至 1e-8 的容差。

一维网格缓存加倒空间度量重排也已测试：不编译约 101.9 ms、编译约 35.8 ms；
均未优于先前布局/分组编译，因此未作为最终速度方案。

## 短程已筛选路线

驻留 GPU 的完整更新包含 E/F/virial、损失二阶反传、梯度裁剪和 optimizer.step。
每条路线预热 20 次，再测 3 个窗口，每个窗口 40 次更新。

| 路线 | batch 16 更新耗时 | 结论 |
|---|---:|---|
| 普通 eager FP32 | 24.62 ms | 第一轮基线 |
| 仅布局重排 | 25.16 ms | 无明显收益 |
| 仅 fused AdamW | 24.46 ms | 收益很小 |
| 函数式导数 + 编译 + fused | 5.84 ms | 初筛 4.21×，进入正式对照 |
| 已训练权重 FP32 编译 | 5.87 ms | E/F/virial、损失、参数梯度通过 FP64 检查 |
| TF32 编译 | 6.10 ms | 比完整 FP32 编译更慢，且未过本轮严格误差门槛 |
| BF16 autocast 编译 | 未取得有效稳定耗时 | 力相对 L2 误差约 6.8%，随后 CUDA 内核断言 |
| `reduce-overhead` / CUDA Graph 候选 | 未取得有效结果 | 当前环境进程 SIGSEGV；不推荐 |

BF16 失败污染了同一进程的 CUDA context，紧随其后的 eager 行也失败，不能作为性能结果。
该进程的退出码为 0 只代表筛选脚本完成了错误记录，不代表所有候选通过。

数据管线使用同一已编译模型、相同初始权重和数据顺序；每种运行 4 轮，统计后 3 轮：

| 数据路径 | 完整更新耗时 | 相对普通加载 |
|---|---:|---:|
| 普通 CPU 缓存、无 pinning（前后夹测） | 8.356 / 8.376 ms | 1.00× |
| 普通 CPU 缓存、pinMemory | 7.209 ms | 1.16× |
| CPU batch gather 原型 | 8.416 ms | 0.99× |
| 全量 GPU 数据 + batch gather 原型 | 7.823 ms | 1.07× |

全量 GPU 数据多占约 113 MiB，仍慢于 pinning，因此不接入推荐配置。
只计 CPU 数据加载时，0 worker 缓存后约 0.049 s/epoch，2–4 worker 约 1.57–1.59 s/epoch。
这与预处理 PT 数据的工作量很小有关，不能推广为原始 XYZ 数据也应禁用 workers。

## 短程完整训练与精度

| 指标 | 原版 | 入选配置 | 加速比 |
|---|---:|---:|---:|
| 第 2–50 轮训练时间中位数 | 4.5727 s/epoch | 1.5472 s/epoch | **2.96×** |
| 第 1 轮（含首次编译） | 5.4257 s | 101.7193 s | 初次编译有成本 |
| 50 轮训练累计 | 231.085 s | 177.997 s | 1.30× |
| 50 轮验证累计 | 11.610 s | 12.282 s | 验证使用普通路径 |
| 50 轮总 wall time | 244.296 s | 191.813 s | **1.27×** |
| 训练过程峰值 PyTorch 分配显存 | 387.56 MiB | 315.81 MiB | — |

入选配置这次使用空的 Inductor/Triton 缓存目录；首次编译的约 100 秒没有从总时间中扣除。
第 2–50 轮的累计训练时间由 225.659 s 降至 76.278 s。
编译统计为 `unique_graphs=1`、`aot_autograd.total=1`、`graph_break={}`：
7,900 次变尺寸更新复用同一张 Dynamo 图。底层仍有多个前向/反向 GPU kernel，不能把“一张图”理解成“一个 kernel”。

短任务未必值得首次编译。例如首次达到验证力 RMSE ≤ 1 eV/Å，两边都是第 16 轮，
原版用时 79.407 s，编译版因初始化用时 130.391 s；首次综合验证损失 ≤ 1 都在第 20 轮，
分别为 99.147 s / 137.527 s。按本次稳定耗时估计，大约 30–35 轮才能摊平从零编译的成本。
这只是本机该模型的预算判断，不是跨数据集的固定阈值。

| 第 50 轮验证 RMSE | 原版 | 入选配置 |
|---|---:|---:|
| Energy（eV/atom） | 0.236468 | 0.235308 |
| Forces（eV/Å） | 0.875568 | 0.880428 |
| Virial（eV/atom，完整 3×3 分量） | 0.362095 | 0.357735 |

按原有综合 `val_loss` 选出的最佳值为 0.750013 / 0.746463，对应第 46 / 49 轮。
不同最佳轮次的分项 E/F/V 为 0.220015/0.831933/0.331047 和 0.256766/0.824167/0.357324，
不能说每个分项都提高了。最后 10 轮平均 E/F/V 为 0.239433/0.878097/0.364476 和
0.231634/0.871933/0.354083。曲线总体接近，存在 FP32 归约/优化器实现带来的轨迹差异；
本次是同预算的实现验证，不是多种子统计或最终收敛精度认证。

![相同预算的训练与验证曲线](../benchmarks/training_fast_20260911/training_comparison.svg)

## 短程更大 batch 的适用范围

同一份普通训练得到的 `train_eager50/best.pt`，batch 64 初始图为 **1,881 原子 / 99,226 边**：

| 路线 | 完整更新中位数 |
|---|---:|
| 原版前后夹测 | 24.872 / 25.401 ms |
| 编译 + 原自动优化器 | 6.275 ms |
| 编译 + fused AdamW | 5.746 ms |

按两侧基线中位数均值计算，编译 + fused 为 **4.37×**；编译后 fused 相对自动优化器另有约 **1.09×**。
连续切换至 1,915/102,110、1,927/105,358、1,702/91,938 的图时，更新耗时为 6.25–6.64 ms。
FP64 E/F/virial、损失与全部参与反传参数的梯度检查通过。
这是同 batch 的实现加速比；没有把 batch 64 相对 batch 16 更少的更新次数算成实现加速。
增大训练 batch 后如何调整学习率/预算、单个超大结构、其他通道数/层数/硬件，均不由本次数据保证。

## 推荐配置

在原有模型/数据配置上增加以下选项，适合有足够迭代预算的 PME 训练：

```yaml
precision: float
Data:
  trainBatch: 16
  numWorkers: 0
  pinMemory: true
Model:
  longRange:
    method: pme
    targetProp: [charge, dipole]
Train:
  acceleration:
    mode: compile
    compileMode: default
    longRange: true
  Optimizer:
    type: AdamW
    implementation: fused
```

其余优化器超参数、损失权重、warmup、训练轮数沿用原任务设置。
完整本地配置为 `benchmarks/training_fast_20260911/best_pme_input.yaml`。
短程模型使用 `longRange: false`，并沿用原本的短程模型定义；完整示例为同目录的 `best_input.yaml`。
保持完整 FP32（`torch.set_float32_matmul_precision('highest')`），本轮不推荐 TF32/BF16 或 `reduce-overhead`。
很短、编译缓存不可复用的 PME 任务使用 `mode: layout, longRange: true`，继续开启 pinMemory。
短程仅布局重排无明显收益，短程临时任务使用 `mode: none`。
原生 Windows、DDP、多设备切换期间复用同一个 runtime 尚未作为性能路线验证；本次使用单 GPU WSL。
运行时须在 model 最终 device/dtype 放置后创建；重新 `Trainer.fit` 会清除旧运行时并重新准备。

## 运行环境和复现

训练仍使用 Python / PyTorch / Lightning。此次未升级 PyTorch、CUDA 或驱动，没有新增自定义 CUDA 扩展。
编译需要当前 GPU 对应的 Inductor/Triton 工具链和可写缓存目录；缓存与软件版本、设备有关，
普通 `.pt` / `.ckpt` 保存原模型和优化器状态，加载后按当前环境重新建立训练运行时。
本机正式入口验证另在实验目录安装 TensorBoardX 2.6.5，补齐原训练入口的日志依赖；性能对照关闭日志器，
其 protobuf 7.36.1 依赖也安装在同一实验目录，均不参与已报告的计时结果。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hotpp train -i benchmarks/training_fast_20260911/best_pme_input.yaml -o out
```

完整配置包含本地绝对路径，其他机器需要修改 `workDir` 和 `Data` 路径。
数据已预处理为 PT；长程训练使用另存的 `train_with_cells.pt` / `valid_with_cells.pt`，
晶胞恢复逐帧核对坐标和原子顺序，审计为 `cells_audit.json`，原 PT 文件不变。
早期 fit manifest 的 `config.Data` 保留建模输入配置；实际长程数据选择由脚本固定为上述带晶胞 PT 文件，
与 `cells_audit.json` 对应。初始权重哈希已单独验证一致。

复现脚本、命令及每次实验索引见 [实验目录说明](../benchmarks/training_fast_20260911/README.md)。
汇总为 `summary.json`；各完整 fit 的 `manifest.json / curve.json / completed.json / selection.json`
记录参数、源码哈希、耗时、编译图数和模型选择结果。原始 checkpoint、编译缓存和数据留在本地。

最终验证：`unittests/test_training_acceleration.py` 为 **24 passed, 1 skipped**，
包括电荷/偶极组合、不同晶胞与网格、非单位应变、缺失标签、冻结参数和优化器恢复后的下一步一致性。
PME GPU 编译候选通过独立普通 FP64 模型的预测、损失和全部参数梯度检查。
正式 `hotpp.entrypoints.train.main` 在 `cli_smoke_pme_r2` 完成 **158 次更新、两次训练中验证**，
TensorBoard 事件文件和普通 `best.pt / best.ckpt` 均已生成并重新加载，checkpoint 为 75 个原有键，
不含 runtime 键，模型类型仍为普通 `MiaoNet`。两次先前 CLI 失败仅为缺失日志依赖，记录保留。
最后仅删除 `training_pme.py` 文件末尾空行，非尾部内容与实测版本一致，见 `final_source_format.json`。

此前 Ewald 筛选记录保留在 `screen_ewald_b4_r*.json`：把变化波矢/形状从模型属性移到输入后，
消除了所测变尺寸 batch 上 61–81 s 的再次编译，完整更新约 7.90 ms。
用户指定 PME 优先后未扩展 Ewald 实验；两者的绝对耗时也不能用于比较物理参数不同的 PME/Ewald 优劣。
