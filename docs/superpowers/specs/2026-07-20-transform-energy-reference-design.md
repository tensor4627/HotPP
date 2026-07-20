# Transform ground energy 平移与指定 PT 输出设计

## 目标

扩展 `hotpp transform`，使所有受支持的数据格式在转换成 HotPP PT 格式时，可以按
每原子 ground energy 平移总能量，并允许调用者显式指定输出文件。对于原始原子格式，
平移发生在 NumPy/ASE 数值转换成 HotPP float32 tensor 之前。
随后把公开 LCAO Fe16 的全部 34,228 帧转换为一个预计算 cutoff 5 Å 邻居信息的 PT
文件，供用户自行训练。

## 命令行接口

新增两个可选参数：

```text
--ground-energy FLOAT
-o PATH / --output PATH
```

Fe 数据的完整转换命令为：

```bash
cd /home/gegejun/work/hotpp/test/spin/Fe
hotpp transform \
  -c 5.0 \
  -t dpmd \
  -p energy forces virial magnetic_forces \
  --spin \
  --ground-energy -3409.0780382327252 \
  -o Fe16-lcao-cutoff5.pt \
  ../Fe-DeepSpin/lcao-datasets/Fe16
```

`--ground-energy` 的单位为 eV/atom，转换公式为：

`E_pt = E_source - N_atoms × ground_energy`

参数不提供时保持现有能量值不变。该参数适用于 transform 当前支持的 ASE、ASE-DB、
rMD17、DeePMD 和 PT 输入，不限制 `--datatype`。所有 reader 使用同一个“每原子标量
基准”语义。

`--output` 提供时，`torch.save` 写入该精确路径；不提供时沿用当前
`<datapath>-<properties>-<cutoff>.pt` 命名，保证旧脚本兼容。输出路径的父目录必须已
存在，不在 transform 内自动创建目录。

## 数据流

1. CLI 将 `ground_energy` 和 `output` 传给 `hotpp.entrypoints.transform.main`。
2. transform 将 `ground_energy` 传给 `hotpp.data.get_dataset`。
3. `get_dataset` 将参数传给具体 dataset；ASE、ASE-DB、rMD17 和 DeePMD 最终都在
   `AtomsDataset.atoms_to_data` 中执行同一个能量平移逻辑。
4. `atoms_to_data` 从原始 `Atoms.info["energy"]` 构造一个新的平移值，不修改源
   `Atoms`，然后才转换成 HotPP tensor，同时生成邻接表。
5. 对已经是 PT 的输入，`PtData` 在返回 frame tensor 时创建平移后的 `energy_t`，不
   原地修改输入 PT；由于输入已经序列化，计算沿用其已有 dtype。若目标是避免大能量
   转 float32 的精度损失，应从 ASE、ASE-DB、rMD17 或 DeePMD 原始格式转换。
6. transform 汇总所有 frame tensor 并写入指定 PT。

原始 `.npy` 文件只读，不修改、不复制。能量常数平移不改变原子力、磁力或 virial。

## PT metadata

PT 文件的 metadata 至少包含：

```python
{
    "cutoff": 5.0,
    "n_data": 34228,
    "ground_energy": -3409.0780382327252,
}
```

未提供 ground energy 时，`ground_energy` 记录为 `None`。这项 metadata 用于审计和恢复
物理总能量；PT parser 不再执行能量平移，避免重复处理。

## Fe PT 训练配置

在 `/home/gegejun/work/hotpp/test/spin/Fe` 新建 `input-pt.yaml`，不覆盖用户当前的
`input.yaml`。网络和训练参数与三目标配置相同，仅将 Data 改为：

```yaml
Data:
  type: pt
  path: .
  name: Fe16-lcao-cutoff5.pt
  trainBatch: 4
  testBatch: 4
  trainSplit: train.idx
  testSplit: test.idx
  numWorkers: 8
  pinMemory: true
  batchType: structure
  meta: null
  elements: null
  groundEnergy: 0.0
  mean: 0.0
  std: force
  nNeighbor: null
```

PT 文件保留原始 set 的稳定顺序，因此现有 `train.idx`（`0..29999`）和 `test.idx`
（`30000..34227`）继续有效。`input-pt.yaml` 不包含额外能量平移参数；能量已经固化为
平移后的 tensor。

第一次训练时 `meta: null` 会从 PT 重新计算 `nNeighbor`、force 标准差和元素列表；
`groundEnergy: 0.0` 必须保留。统计完成后 HotPP 在当前工作目录生成 `metadata.yaml`，
后续可将 `meta` 改为该文件以避免重复统计。

## 验证

采用 TDD：

- CLI 能解析新增参数，并保持旧参数默认值为 `None`。
- 两帧 DeePMD 数据在指定 `ground_energy` 后，PT 能量满足逐结构平移公式。
- 最小 ASE 和 rMD17 数据也满足相同的每原子平移语义，证明实现没有绑定 DeePMD。
- 不指定参考能量时，转换结果与旧行为逐 tensor 相同。
- 原始 `energy.npy` 在转换前后不变。
- spin、forces、virial、magnetic_forces 和邻接信息 round-trip 完全一致。
- PT metadata 记录 cutoff、frame 数量和 ground energy。
- PT→PT 转换不原地修改输入 PT，并按输入 tensor dtype 正确平移。
- `--output` 确实控制输出路径，默认命名仍然有效。

全量转换后验证：

- PT metadata 的 `n_data` 为 34,228、cutoff 为 5.0。
- 首帧 PT 能量约为 `1.9373 eV/结构`，而不是原始约 `-54543 eV/结构`。
- 三目标训练/测试 batch 均可读取，索引边界保持 30,000/4,228。
- 从仓库根目录运行当前有效 `unittests/`；不恢复用户删除的两个过时测试。

## 非目标

- PT 训练 reader 不根据输出 metadata 自动再次平移能量。
- 不改变默认输出命名或未指定参考能量时的旧行为。
- 不在本任务中改变 PT 内存布局、分片或懒加载机制。
- 不启动长时间训练；只完成数据转换和首 batch 验证。
