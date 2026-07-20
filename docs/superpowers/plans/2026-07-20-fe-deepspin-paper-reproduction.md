# Fe DeePSPIN 论文结果复现计划

**目标：** 使用公开的 LCAO Fe 数据和 HotPP `spinmiao`，在不混入测试集的前提下，尽量复现论文中能量、原子力和磁力精度，并以作者发布的 `lcao_model.pth` 在同一测试集上的结果作为可比基线。

**数据约定：** 论文没有公开训练 JSON 或逐帧划分。本实验采用旧版 DeePMD 的数据集约定：`set.000` 至 `set.005` 为训练集，`set.006` 为留出测试集。该约定是复现假设，不宣称是论文作者明确公开的划分。

**实验目录：** `/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin/hotpp-lcao-paper-reproduction/`。目录受仓库 `test/` 忽略规则保护，模型、日志和索引不提交到 Git。

## 固定口径

- 训练集：LCAO Fe16 全局索引 `0..29999`，共 30,000 帧。
- 测试集：LCAO Fe16 全局索引 `30000..34227`，共 4,228 帧。
- 外推集：LCAO Fe32 的 99 帧，不参与训练或 checkpoint 选择。
- 训练目标：`energy`、`forces`、`magnetic_forces`。
- `force_mag.npy` 只映射为 `magnetic_forces`，不改名为 `spin_torques`。
- 论文主精度口径：能量 RMSE 使用 eV/atom；原子力使用 eV/Å 的笛卡尔分量 RMSE；磁力使用 eV/μB 的笛卡尔分量 RMSE。
- virial 不参与第一轮训练，仅作为可选诊断量；论文公开模型基线仍记录 virial 误差。
- 原始数据不修改、不复制、不重新排序。
- reader 在内存中使用 `E' = E - N_atoms × E_ref` 平移能量，其中训练集
  `E_ref = -3409.0780382327252 eV/atom`；模型侧 `groundEnergy` 固定为 0，避免
  float32 对约 `-5.45×10^4 eV/结构` 的大数做差。

## 模型与训练假设

- HotPP 网络：`spinmiao`，`soc: false`，启用 `SpinPairBasis.includeP0` 和 `SpinSelfHead`。
- 截断半径设为 5.0 Å。作者公开 DeePSPIN 模型使用 8.0 Å，但本轮按用户对 HotPP
  模型的判断使用 5.0 Å，并将此项作为与论文模型结构的明确差异。
- 单卡 RTX 4070 SUPER；初始训练 batch 为 1、测试 batch 为 2。只有实测显存允许时才增大 batch。
- 优化器 AdamW，初始学习率 `1e-3`，100 step warmup，基于测试误差的平台调度仅用于本次复现近似。
- 总预算 100,000 optimizer steps；每 5,000 step 完整评测一次 `set.006`。
- 原始训练 JSON 未公开，因此 loss 权重、学习率和总步数均为 HotPP 复现设置，不冒充作者参数。

## 检查点

1. **数据检查点：** 索引数量、边界、互斥性、集合文件长度全部通过；明确记录公开数据 34,228 帧与论文 34,703 帧的 475 帧差异。
2. **基线检查点：** 用 `lcao_model.pth` 只评测 `set.006` 和 Fe32，生成统一 RMSE JSON。
3. **启动检查点（step 20）：** 训练无 OOM、NaN、Inf，梯度目标齐全，显存峰值可接受。
   cutoff 8 Å 的初次试跑在 step 1,719 按用户要求终止并归档，不参与正式结果。
4. **早期收敛检查点（step 5,000）：** 完成第一次完整测试集评测，和公开模型基线比较。
5. **中期检查点（step 20,000/50,000）：** 检查三个目标是否继续下降，并根据预先规定的条件决定是否续跑。
6. **最终检查点（step 100,000）：** 在 `set.006` 和 Fe32 上汇总最佳模型误差、耗时和与公开模型的差距。

## 停止与调整条件

- 出现 OOM：先保持模型不变，将测试 batch 降为 1；训练 batch 已为 1 时不擅自缩短 cutoff，而是暂停讨论。
- 出现 NaN/Inf：保留现场，检查首个异常 step、batch 和学习率，不自动跳过数据。
- step 20 前误差完全不下降：检查标签量纲、能量归一化和磁力符号。
- step 20,000 后连续四次完整评测无改善：允许学习率按配置降低；不更改测试划分。
- 任何模型或 loss 结构调整都新建实验目录，不覆盖本轮结果。

## 工作区约束

- 不恢复或提交用户删除的 `unittests/test_complete.py` 和 `unittests/test_qm7.py`。
- 只运行当前有效的 `unittests/` 定向测试；仓库中被忽略的历史测试不作为本实验门禁。
