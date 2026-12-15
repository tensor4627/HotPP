# lr 合入 hotpp-fast：功能和验证

下文记录 `024ed84` 合并时的状态。后续已接入单层 DPA4C+长程读出及 CUDA Graph 加速，
当前使用方法与测速见[长程推理加速](LONG_RANGE_ACCELERATION_CN.md)。

当前 MiaoNet 按上游 `lr` 的约定使用 Ewald 的 `norm_factor=1.0`。下文的历史测试数据沿用当时的参数。
四极矩配置与权重迁移注意事项见[多极矩训练与推理](CDQ_PME_CN.md)。

合并日期：2026-09-11。来源为官方远端 `origin/lr` 的
`314472772ea3235a1ae86b984cbf7dec4edc8ad8`，已通过 `git ls-remote` 核对。
合并前 `hotpp-fast` 为 `902c4fa`。采用保留双方历史的 merge，保留 `lr`
自带的 `example_lr/` 数据、checkpoint、示例输出和第三方版权声明。

## 功能

MiaoNet 从原子特征读出潜在电荷 `charge` 和可选的原子偶极 `dipole_pme`。
长程模块用周期晶胞计算平滑倒空间能量及可选自相互作用修正，再与短程原子能量相加。
支持直接倒空间 Ewald 和基于 FFT 的 PME。

这是可学习潜变量的长程模型。当前代码没有 QEq 电荷平衡或总电荷约束，
也没有独立的裸点电荷实空间求和项；不能把这些潜在电荷直接解释成经过校准的物理电荷。
该实现按三维周期晶胞求和，输入必须提供非奇异的 `cell`；不支持自动按非周期或二维边界改变求和方法。

普通 MiaoNet 配置示例，其他网络及训练参数沿用自己的配置：

```yaml
Model:
  net: miao
  tensorReadout: none
  longRange:
    targetProp: [charge, dipole]  # 也可以只给 charge 或只给 dipole
    method: pme                 # 或 ewald
Train:
  targetProp: [energy, forces, virial]
```

不指定 `longRange` 时默认关闭。启用长程需使用相应的读出权重训练；
不能把它直接加到旧的短程 checkpoint 上并认为原预测保持不变。

`energy_p` 含短程和长程，`energy_lr` 为形状 `[n_structures]` 的长程分量；
`site_energy_p` 仍只含短程原子能量，不提供长程能量的逐原子分解。
`charge_p` 和 `dipole_pme_p` 是模型预测的原子潜变量。
`forces_p`、`virial_p`、`stress_p` 从包含长程项的总能量求导。

## 合并中的必要修复

- 去掉指向不存在文件的 `LongRangeCoulomb` / `SimpleCoulomb` 导入，导出实际的 Ewald 和 PME。
- 补齐 Ewald 中未初始化的常量，保持单结构返回值为长度 1 的向量。
- 修正默认 `lr_method=None` 的处理，保留旧短程配置、pickle 和张量读出。
- 长程能量作为模型输出传递并在复合模型中相加；按各组件实际输出收集电荷／偶极，
  不再依赖组件名字必须含 `ground_energy`。
- 即使只请求力、virial 或 stress，也对总能量求导，不依赖本次同时请求 `energy_p`。
  保留短程原来的求导归约，并移除无条件 `retain_graph=True`。
- 应变同时作用于坐标、周期偏移和晶胞，补全长程 virial／stress 的晶胞导数。
- PME 尊重显式传入的 `norm_factor`；默认值保留上游实际采用的 `1/(2π)`。
  保留原 checkpoint 的参数键与张量形状。
- 解决数据读取及自旋径向函数冲突时，保留 fast 一侧已有的 DeePMD、能量参考值及元素相关自旋修复。

上游 Ewald 与 PME 的默认平滑参数和归一化不同。加载已训练模型时需保留原方法及参数；
验证两种算法时先统一这些参数，不能直接切换默认后比较结果。

## 与 fast 的关系

| 使用方式 | 本次状态 |
| --- | --- |
| 原短程模型及 quadratic/cubic/dpa4c 读出 | 保留；CPU 与已有 CUDA Graph 回归通过 |
| 长程模型常规 PyTorch 推理 | 支持；能量、力、virial、stress 已数值验证 |
| 长程模型训练 | CPU 上能量／力／virial 损失反传已验证，未进行新训练 |
| 长程模型 pickle / state_dict | 保存加载已验证 |
| 长程模型 PreparedInference / CUDA Graph | 未接入；入口明确报错并指向常规推理 |
| 长程模型 TorchScript 冻结 / LAMMPS 部署 | 本次未支持 |
| 长程与 compact tensorReadout 同时启用 | 本次未支持；长程模型用 `tensorReadout: none` |

当前长程实现逐结构动态读取原子数、生成倒空间索引或 FFT 网格，含 `.item()` / `.tolist()`
及动态形状操作。原 `PreparedInference` 只从 `site_energy` 构造总能量，
直接套用会遗漏长程项，因此在准备阶段明确拒绝长程模型。
后续若优化长程，需要单独设计固定晶胞／固定网格的缓存与捕获，并重新验证晶胞变化及力导数。
原短程速度数字不能视为长程模型的加速比，本次未进行新的性能基准测试。

## 验证与复现

环境：现有 WSL Ubuntu，PyTorch 2.11.0+cu128；数值检查使用 CPU FP64。

```bash
python -m pytest unittests/test_long_range.py -q
python -m pytest unittests/test_inference.py unittests/test_stats_element_order.py \
  unittests/test_transform.py unittests/test_spinmiao_extensions.py \
  unittests/test_element_spin_radial.py unittests/test_dpmd.py -q
# 仅在 GPU 空闲时补跑：
HOTPP_TEST_CUDA=1 python -m pytest unittests/test_inference.py -k cuda -q
```

- 长程测试：17 项通过。覆盖 charge / dipole / charge+dipole 的 Ewald 与 PME，
  力与全部 9 个应变分量有限差分、单独请求导数量、多结构不同晶胞、组件重命名／排序、
  训练反传及 pickle 保存加载；独立完整倒空间求和检查 Ewald 半壳层，
  同参数下 PME/Ewald 的能量、坐标梯度和晶胞梯度对照。
- 原有 CPU 回归：51 项通过，4 项条件跳过（3 项 CUDA、1 项缺少本地 Fe 数据）。
- 空闲 GPU 补跑：3 项 CUDA Graph 回归通过；两次相隔 35 秒的 GPU 占用均为 4%。
- 上游四个 charged-dimer checkpoint 均可 `strict=True` 加载；在原始 23 原子、
  30 Å 周期晶胞上，FP64 能量、力与 virial 均为有限值。旧 Ewald 数值复现存在下述参数问题。

### 旧 Ewald checkpoint 的归一化差异

代码历史 `61aeb96` 的 Ewald 默认 `norm_factor=1`，到 `a81c8df` 改成了 `90.0474`。
该值是普通 Python 属性，不在 Ewald 的 `state_dict` 中，示例 YAML 也没有记录它。
`024ed84` 合并时使用了 `90.0474`。**加载成功不等于复现了旧训练势**。

第一帧二聚体（23 原子）对照，单位为总能量 eV：

| 示例 | 存档输出（FP32） | 合并时的默认值（FP64） | 用历史 norm=1 重算能量 |
| --- | ---: | ---: | ---: |
| charge / Ewald | -13963.1328125 | -13713.9111536 | -13963.1316413 |
| charge+dipole / Ewald | -13963.1357422 | -13957.1688275 | -13963.1361900 |
| charge / PME | -13963.1279297 | -13963.1280587 | 不适用 |
| charge+dipole / PME | -13963.1367188 | -13963.1363289 | 不适用 |

历史归一化下的能量由同一次计算的短程／长程分量线性重组得到；接近存档是对旧参数约定的证据，
尚不是旧 checkpoint 全部能量／力的复现验证。使用这些旧 Ewald 权重前，需核实训练时的平滑宽度、
归一化、自相互作用设置，再显式设置 `model.models["main"].lr_model.norm_factor` 等属性。
保存 `state_dict` 时应同时保存这些构造参数。不能只根据文件名或加载成功就用于 MD。

本机测试记录在 `benchmarks/lr_merge_20260911/`，没有把这些本地日志作为源码提交。
这些检查验证实现和兼容性，不代表新的训练精度、长期 MD 稳定性或长程加速结果。
