# Fe 训练文件夹设计

## 目标

在 `/home/gegejun/work/hotpp/test/spin/Fe` 创建一个仿照 `test/spin/FeAl`
使用方式的独立训练目录。用户进入该目录后即可直接运行 HotPP 训练，不需要复制、修改
或预转换公开 Fe DeePMD 数据。

## 数据与划分

- 数据源固定为 `../Fe-DeepSpin/lcao-datasets/Fe16`。
- reader 类型使用 `dpmd`，继续验证本项目扩展后的 DeePMD reader。
- `set.000` 至 `set.005` 作为训练集，对应全局索引 `0..29999`，共 30,000 帧。
- `set.006` 作为测试集，对应全局索引 `30000..34227`，共 4,228 帧。
- Fe32 不加入训练和 checkpoint 选择，后续仅作为额外迁移测试集。
- 原始 `.npy` 文件不修改、不复制。

## 能量平移

两个配置都通过 reader 参数
`energyReference: -3409.0780382327252` 在 NumPy/float64 读取阶段执行：

`E_shifted = E_original - N_atoms × energyReference`

训练集平移后的平均能量约为 0。模型侧 `groundEnergy` 固定为 `0.0`，防止再次
加入约 `-3409 eV/atom` 的大基准能量。模型输出物理总能量时，需要加回
`N_atoms × energyReference`；原子力、磁力和 virial 不受常数平移影响。

## 配置文件

### `input.yaml`：论文复现主配置

- cutoff：5.0 Å。
- 网络：`spinmiao`，3 个结构层、3 个自旋层、hidden 64。
- 启用 `SpinPairBasis.includeP0` 和 `SpinSelfHead`。
- batch size：训练 4、测试 4。
- 目标：`energy`、`forces`、`magnetic_forces`。
- 权重：`[1.0, 1.0, 1.0]`。
- 总预算：100,000 optimizer steps。
- 每 5,000 step 对完整 `set.006` 评测并保存候选 checkpoint。

该配置遵循论文对最终 DeePSPIN-DZP/PW 模型的明确表述：使用能量、原子力和磁力矩
训练。论文只将 stress 描述为可选量，没有报告 DeePSPIN virial/stress 误差。

### `input-virial.yaml`：四目标对照配置

模型、数据划分和能量平移与主配置完全相同，只增加 `virial`：

- 目标：`energy`、`forces`、`virial`、`magnetic_forces`。
- 权重：`[1.0, 1.0, 0.1, 1.0]`。
- 输出目录和日志名称必须与主配置不同。

该配置用于判断 virial 监督是否改善变胞相关性质，不作为论文原始训练配置。

## 文件布局

目录包含：

- `input.yaml`：三目标主配置。
- `input-virial.yaml`：四目标对照配置。
- `train.idx`：30,000 个训练索引。
- `test.idx`：4,228 个测试索引。
- `metadata.yaml`：cutoff 5 Å、训练集对应的统计量。
- `README.md`：中文说明、训练命令、能量恢复公式和输出目录约定。

训练模型、TensorBoard 事件、日志和 checkpoint 由训练命令生成，不预先复制 FeAl 的
历史训练产物。

## 启动方式

进入目录后，主实验运行：

```bash
hotpp train -i input.yaml -o outDir -lp log.txt
```

virial 对照实验运行：

```bash
hotpp train -i input-virial.yaml -o outDir-virial -lp log-virial.txt
```

## 验证与交付

- 验证两个索引文件的数量、边界、互斥性和完整覆盖。
- 合并配置后验证 cutoff、batch、目标、权重、能量参考和 metadata 路径。
- 用两个配置分别读取首个 batch，检查所有目标存在且数值有限。
- 验证平移后 30,000 帧的平均能量接近 0。
- 从仓库根目录运行当前有效的 `unittests/`；不恢复用户删除的两个过时测试。
- 交付前停止当前由代理启动的 Fe 后台训练，释放 GPU，保留其日志和归档结果。

## 非目标

- 不推测或伪造论文未公开的原始 JSON、loss 调度和随机种子。
- 不把 `force_mag.npy` 映射成 `spin_torques`。
- 不把 Fe32 混入训练或主测试集。
- 不复制 FeAl 的模型、checkpoint、轨迹或图片。
