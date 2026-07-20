# DeePMD 自旋读取器设计

## 目标

扩展 HotPP 的 DeePMD 读取器，使论文发布的 Fe DeePSPIN 数据集无需转换为
ASE trajectory 即可原地读取。首个训练目标是尽可能复现论文中的能量、原子力、
virial 和磁力精度。

## 选定方案

在现有 DeePMD 读取器中增加一层简洁的“HotPP 属性名到 DeePMD 文件名”映射。
普通 DeePMD 数据与带自旋标签的数据继续共用一个数据集实现，并保持现有的
`Data.type: dpmd` 配置接口。

未选方案：

- 把所有帧转换为 ASE trajectory：会复制数据，并给复现实验增加额外的转换误差来源。
- 新建 `DeepSpinData` 类：会复制 `DeePMDData` 的大部分逻辑，并形成两个行为可能
  逐渐分叉的 DeePMD 读取路径。

## 数据契约

读取器接收 HotPP 属性名，并加载对应的 DeePMD 文件：

| HotPP 字段 | DeePMD 文件 | 单帧形状 |
| --- | --- | --- |
| `energy` | `energy.npy` | `(1,)` |
| `forces` | `force.npy` | `(natoms, 3)` |
| `virial` | `virial.npy` | `(3, 3)` |
| `polarizability` | `polarizability.npy` | `(3, 3)` |
| `magnetic_forces` | `force_mag.npy` | `(natoms, 3)` |
| 自旋输入 | `spin.npy` | `(natoms, 3)` |

只要 `spin=True`，就读取 `spin.npy`，它不依赖监督目标属性。
`force_mag.npy` 暴露为 `atoms.info["magnetic_forces"]`。读取器不自动构造
`spin_torques`：HotPP 的 `spin_torques` 是对自旋方向的导数，而 DeePMD 的
`force_mag` 是对完整自旋向量的导数。

所有 `set.*` 目录和通配符展开后的输入路径都按字典序排序，以保证帧顺序和基于
索引的数据划分可复现。

## 校验与错误

对每个 `set.*` 目录，读取器校验：

- 所有必需文件存在；
- 所有已加载数组的帧数与 `box.npy` 一致；
- 坐标、向量标签和自旋标签的数值个数与该帧原子数一致；
- 张量标签每帧包含九个数值。

错误信息需要指出违反契约的属性、文件和数据集目录。请求不支持的属性时抛出
`ValueError`，不能静默生成零权重标签。

## Parser 与扩展路径修复

同一改动修复三个会阻断常规 DeePMD 使用方式的既有缺陷：

1. 存在 `Data.name` 时，`DeePMDParser.get_datapath()` 引用了未定义的局部变量
   `name`。
2. 只使用 `trainSet` 和 `testSet` 的配置无法创建初始空数据集，因为当前
   `get_datapath()` 会直接报错。
3. `DeePMDData.extend(datapath=...)` 把帧读入局部列表后，没有追加到
   `self.frames`。

`DeePMDData.datapath` 和 `Data.name` 均接受字符串或列表。没有 `Data.name` 时，
`get_datapath()` 返回空列表，由 `split_by_set()` 填充数据集。训练和测试索引使用
每次追加前后的长度计算，不再访问 `train_idx[-1]`。显式传入空训练列表或空测试
列表时返回零长度子集，而不是触发索引异常。

## 兼容性

现有普通 DeePMD 数据集继续使用原来的 HotPP 属性名。不会修改任何原始数据文件。
保留当前对 `real_atom_types.npy` 的支持，但本次不扩展其功能。

## 测试

单元测试创建临时的微型 DeePMD 系统，覆盖：

1. 普通 energy/force/virial 读取；
2. `spin.npy` 输入以及 `force_mag.npy -> magnetic_forces` 映射；
3. `DeePMDData.__getitem__` 返回张量的预期形状；
4. `set.*` 的确定性顺序；
5. 缺少文件、不支持属性和帧数不匹配时的明确错误；
6. `extend(datapath=...)` 确实追加帧；
7. parser 对字符串/列表 `Data.name` 以及仅 train/test 配置的支持；
8. 本地论文 Fe DeePSPIN 数据存在时，读取其中一帧进行冒烟测试。

## 不在本次范围内

- 把 `force_mag` 转换为仅包含方向变化的自旋 torque。
- 选择最终的论文复现训练/验证/测试划分或模型超参数。
- 改写源数据集。
- 为填充式、混合组分自旋体系扩展 `real_atom_types.npy` 的处理逻辑。
