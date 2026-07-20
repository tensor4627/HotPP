# Fe DeePSPIN LCAO 短程收敛测试设计

## 目标

使用论文发布的 LCAO Fe16 数据，对 HotPP `spinmiao` 模型做一次短程收敛诊断。
本轮回答四个问题：数据是否能进入训练、四类能量梯度是否数值稳定、单卡显存是否足够、
训练与验证误差是否呈下降趋势。本轮不以复现论文最终精度为验收目标。

## 数据范围与划分

- 数据源：`test/spin/Fe-DeepSpin/lcao-datasets/Fe16`。
- 读取顺序由 DeePMD reader 固定为 `set.*` 字典序，因此 `set.000` 对应全局索引
  `0..4999`。
- 训练集：索引 `0..4499`，共 4500 帧。
- 验证集：索引 `4500..4999`，共 500 帧。
- 划分使用两个文本 index 文件，随机种子固定为 0；本轮不调用已有缺陷的
  `split_by_number()`。
- `lcao-datasets/Fe32` 完全不参与训练或验证，留作后续尺寸外推测试。
- 不修改、不移动、不复制任何原始 `.npy` 数据。

## 模型

- 网络：`spinmiao`。
- `Model.Spin: true`。
- `soc: false`：纯 Fe 的 SOC 能量小于论文模型的内禀误差，本轮先验证各向同性自旋模型。
- 截断半径：5 Å。
- 结构层 3 层，自旋层 3 层。
- embedding 维度和 hidden 维度均为 64。
- `maxSpin: 4.0`，`minSpin: 0.001`。
- spin radial 使用 `linearChebyshev`。
- 启用现有 `SpinPairBasis.includeP0` 和 `SpinSelfHead` 配置，与 FeAl 自旋测试保持一致。

## 训练目标与优化

训练目标固定为：

1. `energy`
2. `forces`
3. `virial`
4. `magnetic_forces`

`force_mag.npy` 直接作为 `magnetic_forces`，不得转换为 `spin_torques`。

- 初始 loss 权重为 `[1.0, 1.0, 0.1, 1.0]`。virial 权重降低到 0.1，避免九个
  virial 分量在短程诊断中主导更新；各目标的未加权 RMSE仍单独记录。
- 优化器：AdamW，初始学习率 `1e-3`，无 weight decay。
- 学习率调度：`reduceOnPlateau`，factor 0.8，patience 10。
- 精度：float32。
- 初始 batch size 为 4，验证 batch size 为 4；若 CUDA OOM，唯一允许的自动调整是
  同时降为 2，模型结构和 loss 权重保持不变。
- 单卡 RTX 4070 SUPER 运行。

## 分阶段运行

训练最多运行 500 optimizer steps，并设置三个检查点：

1. **20 step 稳定性检查**：确认数据字段、loss、梯度和显存正常，无 NaN/Inf 或 OOM。
2. **100 step 趋势检查**：确认训练总 RMSE以及至少 energy、forces、
   `magnetic_forces` 三项不持续恶化。
3. **500 step 收敛诊断**：比较首个有效验证点和最后一个验证点的四项 RMSE，记录下降
   比例、最佳 step、峰值显存和单 step 用时。

每 10 step 写训练日志，每 50 step 做一次验证。20-step 检查通过后继续到 100，
100-step 检查通过后继续到 500。若出现非有限 loss、连续 OOM 或 loss 明显爆炸，则停止
后续阶段，保留日志并进入系统化诊断。

## 产物目录

所有本轮生成物位于：

`test/spin/Fe-DeepSpin/hotpp-lcao-convergence/`

目录包含：

- `input.yaml`：训练配置；
- `train.idx` 和 `valid.idx`：确定性划分；
- `metadata.yaml`：HotPP 统计量；
- `outDir/`：checkpoint、TensorBoard 日志和最佳模型；
- `convergence-summary.md`：各阶段结果、RMSE 趋势、显存、吞吐和异常记录。

训练产物不提交 Git；只提交可复用的小型配置、索引和总结时，需先检查仓库的忽略规则。

## 验收标准

- 20 step 内无数据字段错误、NaN/Inf 和不可恢复 OOM。
- 至少产生两个有效验证点。
- 训练与验证日志分别包含 energy、forces、virial、`magnetic_forces` 指标。
- 500 step 结束后能够判断每个目标是明显下降、平台期还是恶化；不以总 loss 单独代替
  分项判断。
- 真实 Fe32 数据保持未参与训练。

## 已知问题与范围外事项

- `DatasetParser.split_by_number()` 中访问 `self.dataset` 的既有 bug 本轮不修复，使用
  index 文件绕开。
- 本轮不比较 PW 与 LCAO。
- 本轮不启用 SOC、不转换 torque、不搜索 loss 权重，也不调大网络。
- 本轮不运行论文级长时间训练或 Curie 温度模拟。
