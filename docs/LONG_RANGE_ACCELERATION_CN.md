# 单层 DPA4C 类读出的长程推理加速

## 实现与使用

本轮统一使用 **MiaoNet 1 层、16 通道、DPA4C 类能量读出**，并添加共享同一主干的
电荷和偶极读出。没有为了加速删除长程项、降低 PME 网格密度、减少插值阶数或缩短 Ewald 截断。
已有 DPA4C 能量读出的参数路径保持不变，额外的参数位于 `multipole_readout`。
训练入口支持该组合；没有修改旧配置缺省值，旧短程模型仍能加载。

```yaml
cutoff: 5.0
Model:
  net: miao
  nLayer: 1
  nEmbedding: 16
  nHidden: 16
  maxRWay: 2
  maxOutWay: 2
  eleMode: none
  convMode: node_j
  tensorReadout: dpa4c
  RadialLayer:
    type: besselMLP
    nBasis: 8
    nHidden: [16, 16]
    activateFn: silu
  longRange:
    targetProp: [charge, dipole]
    method: pme  # 或 ewald
```

加速入口仍为 `hotpp.inference.PreparedInference`。固定晶胞的部署示例：

```python
from hotpp.inference import PreparedInference

runtime = PreparedInference(
    model.cuda().eval().requires_grad_(False),
    properties=("energy", "forces"),
    compile_model=True,
    fuse_radial=True,
    staged_inputs=True,
    optimize_long_range=True,
    static_input_keys=("cell", "scaling", "atomic_number", "batch", "n_atoms", "volume"),
)
result = runtime(batch)
```

`batch` 采用已有快速入口的单结构 GPU 输入，另需 `cell: [1,3,3]`。
坐标为 `[N,3]`，`idx_i/idx_j` 为有向物理邻居，`offset` 为笛卡尔周期镜像偏移，
`scaling` 为 `[1,3,3]` 单位矩阵；其他字段含 `atomic_number`、`batch`、`n_atoms` 和 `volume`。
只求 E/F 时也保留该 `scaling` 字段。邻居表仍由调用方提供。

上述静态字段必须真的不变；改变它们时重建 runtime。未把 `cell` 声明为静态的普通用法会读取晶胞值、
自动检测变化并重新准备和捕获，保证正确性，但逐步同步和重捕获会增加开销。
求 virial／stress 时保留晶胞的应变导数；`scaling` 变化也会触发相应的准备。
变晶胞时调用者需同步更新 `volume` 和周期邻居偏移。返回张量由 Graph 持有，下次调用会覆盖，
需要留存时使用 `detach().clone()`。本次没有实现长程 TorchScript/LAMMPS 部署。

## 加速来自哪里

- 共用主干和坐标几何：DPA4C 能量头与电荷／偶极头都使用同一层节点特征。
- 缓存 Ewald 波矢、PME 网格、插值索引布局及固定晶胞下的 Green 函数，移出逐步 CPU 读取与网格构造。
- PME 的电荷和偶极共用插值权重，只做一次网格散射。用频域平方和计算能量，
  正确处理 rFFT 共轭重数，去掉原显式逆 FFT；自动微分仍包含正确的力和晶胞导数。
- Ewald 可将复数结构因子改写为实数 cos/sin 求和，并融合三分量点积；
  结构因子使用与参考复数实／虚分量一致的精度。
- 接入原有消息布局优化、径向线性折叠、编译、边容量和 CUDA Graph；总能量及长程能量归约保留原生 FP64 求和。
- PME 的临时插值／autograd 缓存不再进入 deepcopy/pickle，允许在普通推理之后准备快速模型。

`optimize_long_range=False` 保留“只缓存”的求和路线，便于对照；默认 `True` 启用求和改写。
这种实现优化保持给定权重的势函数。新增长程读出头本身仍需训练，不能当作旧短程 checkpoint 的等价替换。

## 测速口径

RTX 4090（驱动 581.29）、Threadripper PRO 7975WX、WSL、PyTorch 2.11.0+cu128，
PyTorch CPU 线程数为 1。严格 FP32 权重和几何计算，关闭 TF32/半精度；
优化中的归约使用 FP64。所有路径对照同一个完整 FP64 模型。基准组合尚未训练，
只用于测量该架构的运行开销，不代表已达到某个精度，也不用于生产 MD。

100 和 1000 原子为完整周期 GaN 晶体，体积／原子一致，分别有 4700、47000 条有向邻居边，
包含所需周期镜像。每种后端分别保持同一权重、截断、平滑参数、插值阶数和网格。
Ewald 与 PME 的上游默认归一化和平滑宽度不同，不用后端之间的时间比冒充同精度加速比。

计时范围为已驻留 GPU 的**完整模型 E+F 调用**，包含正常输入复制与 Graph 重放，
不包含邻居生成、CPU/GPU 数据上传和积分。每组有 2 个独立进程重复，每条路线预热 20 次，
计时 3 个窗口，每窗口至少 100 步且按约 0.7 秒目标扩展。
每个进程在优化前后各测一次 eager，取两次中位数的均值作为本进程基线；最终取两个进程结果的中位数。
准备／编译不计入稳态时间，单列记录；第二进程可能复用本机编译缓存，准备时间不是统一冷启动指标。

第一阶段的完整矩阵如下，单元格为“毫秒 / 相对同后端 eager 的加速比”。
PME 的最终实现沿用这一阶段；Ewald 随后针对三分量点积和结构因子归约继续做了补充实验。

| 后端 | 原子数 | 原始 eager (ms) | 缓存+Graph | 改写+Graph | 改写+编译+Graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ewald | 100 | 12.5136 | 1.3138 / 9.52× | 1.3508 / 9.26× | 0.4503 / 27.79× |
| Ewald | 1000 | 16.6127 | 9.4401 / 1.76× | 10.9580 / 1.52× | 7.0496 / 2.36× |
| PME | 100 | 20.8877 | 2.7363 / 7.63× | 1.9324 / 10.81× | 0.4266 / 48.97× |
| PME | 1000 | 21.7303 | 4.7486 / 4.58× | 3.3746 / 6.44× | 1.1469 / 18.95× |

PME 网格分别为 80×90×80 和 120×200×192，插值阶数始终为 7。模型均为 6490 个参数。
第一阶段 Ewald 的实数改写单独使用反而比“只缓存”慢约 3%（100 原子）和 16%（1000 原子），
说明代数改写必须结合实际内存开销和编译效果判断。

PME 编译路线每次准备约 7.3–39.2 秒，进程在该路线期间的最大已分配显存约 156 MiB（100 原子）、
302 MiB（1000 原子）；它们包含进程常驻模型等分配，不是整张显卡的占用。
完整窗口、逐重复准备时间、峰值显存、移动坐标误差及 E/F/virial 对照保存在各 worker JSON 中。

### 最终结果与方案

Ewald 进一步融合三分量点积、取消结构因子中不必要的 FP64 提升，仍保留 FP64 能量归约。
用另外两个独立进程重新测完整 Ewald 对照，得到最终结果：

| 后端 | 原子数 | 原始 eager (ms) | 缓存+Graph | 改写+Graph | 最终编译路线 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ewald | 100 | 12.6019 | 1.3092 / 9.63× | 1.3682 / 9.21× | **0.4022 / 31.33×** |
| Ewald | 1000 | 16.8852 | 9.5167 / 1.77× | 11.2302 / 1.50× | **4.6526 / 3.63×** |
| PME | 100 | 20.8877 | 2.7363 / 7.63× | 1.9324 / 10.81× | **0.4266 / 48.97×** |
| PME | 1000 | 21.7303 | 4.7486 / 4.58× | 3.3746 / 6.44× | **1.1469 / 18.95×** |

在这组测试中，最优组合是**固定晶胞缓存 + 求和改写 + 消息布局／径向折叠 + 编译 + CUDA Graph**。
若开始训练新的长程模型并优先考虑速度，建议以 **1L16 + DPA4C 能量头 + charge/dipole + PME** 为基准。
100 原子下两后端最终延迟接近；1000 原子下 PME 的绝对延迟明显更低。
已有 Ewald 权重应保持训练时的后端及参数，使用 Ewald 编译路线，不能直接改成默认 PME 就认为势函数相同。

最后的 Ewald 改写相对第一阶段编译路线，在 1000 原子将 7.0496 ms 降到 4.6526 ms，
额外约 1.52×；峰值已分配显存从约 995 MiB 降到 814 MiB。它仍保留密集的原子×波矢计算，
因此此处的大体系收益小于 PME。Ewald 的“不编译”改写仍比只缓存慢，部署时应结合编译使用。

最终编译路线相对完整 FP64 模型的最大绝对误差（包含移动坐标校验，virial 按原子数归一）：

| 后端 | 原子数 | E (eV/atom) | F (eV/Å) | virial (eV/atom) |
| --- | ---: | ---: | ---: | ---: |
| Ewald | 100 | 7.53e-8 | 1.42e-6 | 5.15e-8 |
| Ewald | 1000 | 7.46e-8 | 4.59e-6 | 9.29e-8 |
| PME | 100 | 2.18e-8 | 1.18e-8 | 4.80e-10 |
| PME | 1000 | 9.70e-8 | 4.56e-8 | 9.22e-10 |

这些是随机初始化组合的实现等价误差，不是对 DFT 标签的拟合误差，也不代表训练后长时间 MD 稳定性。
没有把同一加速比外推到更多原子数、不同通道宽度、不同网格，或把本表当作含邻居与积分的端到端 MD 速度。

## 已遇到的失败与边界

初次“仅缓存 PME”路线还调用了旧插值函数中的 `int(GPU_tensor)`，导致捕获失败并影响同进程后续捕获。
已把尺寸读取移到准备阶段，补上缓存路线 GPU 回归。失败日志保留在
`benchmarks/long_range_fast_20260911/initial_capture_failure/`，不计入正式计时。

普通 Ewald 的历史 checkpoint 仍存在归一化元数据缺失问题，见
[长程合并说明](LONG_RANGE_MERGE_CN.md)。优化读取原模型中的实际参数，不替用户猜测或修改旧训练约定。

测试源码：`unittests/test_long_range_inference.py`，包括核函数 FP64 能量及坐标／晶胞梯度、
单层 DPA4C+长程的训练反传、Graph 移动输入、变边数和变晶胞重捕获。
最终全套 CPU 回归 **82 项通过、10 项条件跳过**（9 项 CUDA、1 项缺少本地 Fe 数据）；
空闲 GPU 上补跑 **9 项全部通过**。完整测速共 12 个成功的独立 worker 进程，
最终使用 PME 的第 1/2 次重复及 Ewald 的第 3/4 次重复；第一阶段 Ewald 结果单独保留。
本机基准脚本与原始 JSON 已归档到 `test/local_archive_20260918/benchmarks/long_range_fast_20260911/`。
下列基准命令保留历史执行路径；重新运行前需调整脚本中的本机环境和数据路径。

```bash
python -m pytest unittests/test_long_range_inference.py unittests/test_long_range.py unittests/test_inference.py -q
# GPU 空闲时：
HOTPP_TEST_CUDA=1 python -m pytest unittests/test_long_range_inference.py unittests/test_inference.py -k cuda -q
# 本机数据及环境下复现正式矩阵：
bash benchmarks/inference_20260904/run_wsl.sh python benchmarks/long_range_fast_20260911/benchmark.py
# 重现 Ewald 补充矩阵并汇总本轮最终记录：
bash benchmarks/inference_20260904/run_wsl.sh python benchmarks/long_range_fast_20260911/benchmark.py --ewald-fusion
python benchmarks/long_range_fast_20260911/summarize.py --final
```
