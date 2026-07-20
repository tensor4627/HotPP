# DeePMD 自旋读取器实施计划

> **供执行代理使用：** 必须使用 `superpowers:subagent-driven-development`（推荐）或
> `superpowers:executing-plans`，按任务逐项实施本计划。所有步骤使用复选框跟踪。

**目标：** 让 HotPP 直接、确定性地读取标准 DeePMD 与 PyTorch DeePMD-spin 数据，
并修复会阻断 `Data.type: dpmd` 训练/测试划分的既有 reader/parser 缺陷。

**架构：** 在 `hotpp/data/dpmd.py` 内集中维护 HotPP 属性名到 DeePMD 文件名及单帧
形状的映射，统一完成路径归一化、数组加载、帧数校验和单帧 reshape。parser 继续只负责
把配置解析成路径，并通过 `DeePMDData.extend()` 构造 train/test 子集，不引入第二套
DeepSpin 专用数据类。

**技术栈：** Python 3.8+、NumPy、ASE、PyTorch、pytest。

## 全局约束

- 不修改或复制 `/home/gegejun/work/hotpp/test/spin/Fe-DeepSpin` 下的原始数据。
- `force_mag.npy` 只映射为 `magnetic_forces`，不得自动转换或重命名为
  `spin_torques`。
- `spin.npy` 是否读取仅由 `spin=True` 控制，与监督目标列表相互独立。
- 保持现有 `real_atom_types.npy` 行为，本次不扩展填充式混合组分支持。
- 所有通配路径和 `set.*` 目录按字典序读取，保证基于索引的划分可复现。
- 新行为必须先写失败测试，再写最小实现；每个任务独立运行相关测试并提交。

## 文件结构

- 新建 `unittests/test_dpmd.py`：微型 DeePMD 数据构造器、普通/自旋读取、错误处理、
  parser 与真实 Fe 数据冒烟测试。
- 修改 `hotpp/data/dpmd.py`：属性映射、路径归一化、确定性读取、形状校验、spin 输入
  和 `extend()` 修复。
- 修改 `hotpp/data/parser.py`：`Data.name` 字符串/列表解析、无 `name` 的空数据集以及
  稳健的 train/test 索引构造。

---

### 任务 1：标准 DeePMD 属性映射与确定性读取

**文件：**

- 新建：`unittests/test_dpmd.py`
- 修改：`hotpp/data/dpmd.py:1-58`

**接口：**

- 输入：`expand_path(path_list)`，其中 `path_list` 可为 `None`、字符串、`PathLike`
  或路径序列。
- 输入：`read_dpdata(path, properties=None, spin=False)`；本任务先实现
  `energy/forces/virial/polarizability`，`spin` 参数在任务 2 生效。
- 输出：按路径及 `set.*` 字典序排列的 `List[ase.Atoms]`。

- [ ] **步骤 1：建立微型 DeePMD 测试数据构造器并写失败测试**

在 `unittests/test_dpmd.py` 写入：

```python
from pathlib import Path

import numpy as np
import pytest

from hotpp.data.dpmd import DeePMDData, expand_path, read_dpdata
from hotpp.data.parser import DeePMDParser


def _write_dpmd_system(
    root,
    set_markers=(("set.000", 0.0),),
    nframes=2,
    natoms=2,
    include_spin=False,
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "type_map.raw").write_text("Fe\n")
    (root / "type.raw").write_text("0\n" * natoms)

    box = np.tile(np.eye(3) * 10.0, (nframes, 1, 1)).reshape(nframes, 9)
    base_coord = np.zeros((natoms, 3))
    base_coord[:, 0] = np.arange(natoms) * 2.0
    coord = np.tile(base_coord.reshape(1, -1), (nframes, 1))

    for set_name, marker in set_markers:
        set_dir = root / set_name
        set_dir.mkdir()
        np.save(set_dir / "box.npy", box)
        np.save(set_dir / "coord.npy", coord)
        np.save(set_dir / "energy.npy", np.full((nframes, 1), marker))
        np.save(set_dir / "force.npy", np.full((nframes, natoms * 3), marker + 1.0))
        np.save(set_dir / "virial.npy", np.full((nframes, 9), marker + 2.0))
        np.save(
            set_dir / "polarizability.npy",
            np.full((nframes, 9), marker + 3.0),
        )
        if include_spin:
            spin = np.zeros((nframes, natoms, 3))
            spin[..., 2] = 2.0
            np.save(set_dir / "spin.npy", spin.reshape(nframes, -1))
            np.save(
                set_dir / "force_mag.npy",
                np.full((nframes, natoms * 3), marker + 4.0),
            )
    return root


def test_expand_path_accepts_string_and_sorts_matches(tmp_path):
    second = _write_dpmd_system(tmp_path / "system.010")
    first = _write_dpmd_system(tmp_path / "system.002")
    assert expand_path(str(tmp_path / "system.*")) == [str(first), str(second)]


def test_read_dpdata_maps_standard_file_names_and_sorts_sets(tmp_path):
    system = _write_dpmd_system(
        tmp_path / "system",
        set_markers=(("set.010", 10.0), ("set.002", 2.0)),
    )
    frames = read_dpdata(
        str(system),
        properties=["energy", "forces", "virial", "polarizability"],
    )

    assert [float(frame.info["energy"][0]) for frame in frames] == [2.0, 2.0, 10.0, 10.0]
    assert frames[0].info["forces"].shape == (2, 3)
    assert frames[0].info["virial"].shape == (3, 3)
    assert frames[0].info["polarizability"].shape == (3, 3)


def test_deepmd_data_accepts_a_string_datapath(tmp_path):
    system = _write_dpmd_system(tmp_path / "system")
    dataset = DeePMDData(
        datapath=str(system),
        properties=["energy", "forces", "virial"],
        cutoff=3.0,
    )
    assert len(dataset) == 2
```

- [ ] **步骤 2：运行测试并确认当前实现失败**

执行：

```bash
pytest -q unittests/test_dpmd.py \
  -k 'expand_path or maps_standard or string_datapath'
```

预期：至少出现以下失败之一：字符串路径被逐字符遍历、找不到 `forces.npy`、
`set.010` 先于 `set.002`。

- [ ] **步骤 3：实现路径归一化、属性映射和单帧形状校验**

将 `hotpp/data/dpmd.py` 顶部至 `read_dpdata()` 替换为以下职责等价的实现：

```python
import glob
import os
from typing import List, Optional

import numpy as np
from ase import Atoms

from .utils import AtomsDataset, register_dataset


_PROPERTY_SPECS = {
    "energy": ("energy.npy", lambda natoms: (1,)),
    "forces": ("force.npy", lambda natoms: (natoms, 3)),
    "virial": ("virial.npy", lambda natoms: (3, 3)),
    "polarizability": ("polarizability.npy", lambda natoms: (3, 3)),
}


def _path_list(paths):
    if paths is None:
        return []
    if isinstance(paths, (str, os.PathLike)):
        return [os.fspath(paths)]
    return [os.fspath(path) for path in paths]


def expand_path(path_list):
    matches = set()
    for pattern in _path_list(path_list):
        matches.update(glob.glob(pattern))
    return sorted(matches)


def _load_array(set_dir, filename, nframes=None):
    array_path = os.path.join(set_dir, filename)
    if not os.path.isfile(array_path):
        raise FileNotFoundError(f"Required DeePMD file not found: {array_path}")
    array = np.load(array_path)
    if nframes is not None and len(array) != nframes:
        raise ValueError(
            f"Frame count mismatch for {array_path}: "
            f"expected {nframes}, got {len(array)}"
        )
    return array


def _reshape_frame(array, frame_index, shape, property_name, set_dir):
    value = np.asarray(array[frame_index])
    expected_size = int(np.prod(shape))
    if value.size != expected_size:
        raise ValueError(
            f"Invalid shape for {property_name} in {set_dir}, frame {frame_index}: "
            f"expected {shape} ({expected_size} values), got {value.shape}"
        )
    return value.reshape(shape)


def read_dpdata(path: str, properties: Optional[List[str]] = None, spin: bool = False):
    if properties is None:
        properties = ["energy", "forces"]
    unsupported = sorted(set(properties) - set(_PROPERTY_SPECS))
    if unsupported:
        raise ValueError(f"Unsupported DeePMD properties: {unsupported}")

    with open(os.path.join(path, "type_map.raw")) as type_map_file:
        type_map_list = type_map_file.read().split()
    with open(os.path.join(path, "type.raw")) as type_file:
        type_list = type_file.read().split()
    symbols = [type_map_list[int(type_index)] for type_index in type_list]

    frames = []
    for set_dir in sorted(glob.glob(os.path.join(path, "set.*"))):
        box = _load_array(set_dir, "box.npy")
        coord = _load_array(set_dir, "coord.npy", len(box))
        property_arrays = {
            prop: _load_array(set_dir, _PROPERTY_SPECS[prop][0], len(box))
            for prop in properties
        }
        real_type_path = os.path.join(set_dir, "real_atom_types.npy")
        real_type_list = (
            _load_array(set_dir, "real_atom_types.npy", len(box))
            if os.path.exists(real_type_path)
            else None
        )

        for frame_index in range(len(box)):
            if real_type_list is None:
                real_symbols = symbols
            else:
                real_symbols = [type_map_list[int(t)] for t in real_type_list[frame_index]]
            natoms = len(real_symbols)
            atoms = Atoms(
                pbc=True,
                symbols=real_symbols,
                positions=_reshape_frame(
                    coord, frame_index, (natoms, 3), "coordinates", set_dir
                ),
                cell=_reshape_frame(box, frame_index, (3, 3), "box", set_dir),
            )
            atoms.info = {
                prop: _reshape_frame(
                    array,
                    frame_index,
                    _PROPERTY_SPECS[prop][1](natoms),
                    prop,
                    set_dir,
                )
                for prop, array in property_arrays.items()
            }
            frames.append(atoms)
    return frames
```

同时在 `DeePMDData.__init__()` 中消除可变默认值，并确保显式传入 `None` 时
`self.properties` 与真正读取的属性一致：

```python
properties: Optional[List[str]] = None,
```

方法体使用：

```python
self.properties = (
    ["energy", "forces"] if properties is None else list(properties)
)
for path in expand_path(datapath):
    frames.extend(
        read_dpdata(path, properties=self.properties, spin=spin)
    )
```

- [ ] **步骤 4：运行任务 1 测试并确认通过**

执行：

```bash
pytest -q unittests/test_dpmd.py \
  -k 'expand_path or maps_standard or string_datapath'
```

预期：`3 passed`。

- [ ] **步骤 5：提交任务 1**

```bash
git add hotpp/data/dpmd.py unittests/test_dpmd.py
git commit -m "fix: normalize DeePMD property loading"
```

---

### 任务 2：读取自旋输入、磁力标签并给出明确错误

**文件：**

- 修改：`unittests/test_dpmd.py`
- 修改：`hotpp/data/dpmd.py`

**接口：**

- 消费任务 1 的 `_PROPERTY_SPECS`、`_load_array()`、`_reshape_frame()` 和
  `read_dpdata(path, properties=None, spin=False)`。
- 产出：`magnetic_forces -> force_mag.npy` 映射；`spin=True` 时每帧包含
  `atoms.info["spin"]`；`DeePMDData.__getitem__()` 返回 `spin` 与
  `magnetic_forces_t`。

- [ ] **步骤 1：写 spin/磁力映射与错误路径的失败测试**

向 `unittests/test_dpmd.py` 追加：

```python
def test_spin_and_magnetic_force_are_exposed_to_hotpp(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    dataset = DeePMDData(
        datapath=system,
        properties=["energy", "forces", "virial", "magnetic_forces"],
        spin=True,
        cutoff=3.0,
    )

    data = dataset[0]
    assert data["spin"].shape == (2, 3)
    assert data["magnetic_forces_t"].shape == (2, 3)
    np.testing.assert_allclose(data["spin"].numpy()[:, 2], 2.0)
    np.testing.assert_allclose(data["magnetic_forces_t"].numpy(), 4.0)


def test_spin_input_is_loaded_without_being_a_target_property(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    frames = read_dpdata(system, properties=["energy"], spin=True)
    assert frames[0].info["spin"].shape == (2, 3)
    assert "magnetic_forces" not in frames[0].info


def test_missing_spin_file_names_the_required_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=False)
    with pytest.raises(FileNotFoundError, match=r"spin\.npy"):
        read_dpdata(system, properties=["energy"], spin=True)


def test_missing_magnetic_force_file_names_the_required_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=False)
    with pytest.raises(FileNotFoundError, match=r"force_mag\.npy"):
        read_dpdata(system, properties=["magnetic_forces"])


def test_unsupported_property_is_rejected_before_loading_sets(tmp_path):
    system = _write_dpmd_system(tmp_path / "system")
    with pytest.raises(ValueError, match=r"Unsupported DeePMD properties.*stress"):
        read_dpdata(system, properties=["stress"])


def test_frame_count_mismatch_identifies_the_bad_file(tmp_path):
    system = _write_dpmd_system(tmp_path / "system", include_spin=True)
    np.save(system / "set.000" / "force_mag.npy", np.zeros((1, 6)))
    with pytest.raises(ValueError, match=r"force_mag\.npy.*expected 2, got 1"):
        read_dpdata(system, properties=["magnetic_forces"])
```

- [ ] **步骤 2：运行新增测试并确认失败**

执行：

```bash
pytest -q unittests/test_dpmd.py \
  -k 'spin or magnetic_force or unsupported_property or frame_count'
```

预期：spin 和 `magnetic_forces` 相关测试失败，证明当前实现尚未读取两个新文件。

- [ ] **步骤 3：实现 `force_mag.npy` 映射和独立 spin 加载**

在 `_PROPERTY_SPECS` 中加入：

```python
"magnetic_forces": ("force_mag.npy", lambda natoms: (natoms, 3)),
```

在 `read_dpdata()` 的 set 循环中、加载 `property_arrays` 后加入：

```python
spin_array = _load_array(set_dir, "spin.npy", len(box)) if spin else None
```

将构造 `atoms.info` 的逻辑改为：

```python
info = {
    prop: _reshape_frame(
        array,
        frame_index,
        _PROPERTY_SPECS[prop][1](natoms),
        prop,
        set_dir,
    )
    for prop, array in property_arrays.items()
}
if spin_array is not None:
    info["spin"] = _reshape_frame(
        spin_array, frame_index, (natoms, 3), "spin", set_dir
    )
atoms.info = info
```

确认 `DeePMDData.__init__()` 和任务 3 即将修改的 `extend()` 都把
`spin=self.spin` 传入 `read_dpdata()`。

- [ ] **步骤 4：运行整个 reader 单元测试文件**

执行：

```bash
pytest -q unittests/test_dpmd.py
```

预期：截至本任务定义的测试全部通过。

- [ ] **步骤 5：提交任务 2**

```bash
git add hotpp/data/dpmd.py unittests/test_dpmd.py
git commit -m "feat: load DeePMD spin and magnetic force labels"
```

---

### 任务 3：修复 `extend()` 与 DeePMD parser 数据划分

**文件：**

- 修改：`unittests/test_dpmd.py`
- 修改：`hotpp/data/dpmd.py:99-107`
- 修改：`hotpp/data/parser.py:214-250`

**接口：**

- 消费：任务 2 的 `read_dpdata(..., spin=bool)`。
- 产出：`DeePMDData.extend(frames=None, datapath=None)` 会追加路径中的帧；
  `DeePMDParser.get_datapath()` 返回 `List[str]`；`split_by_set()` 返回两个具有稳定
  索引范围的 `DeePMDData` 子集。

- [ ] **步骤 1：写 `extend()` 和 parser 的失败测试**

向 `unittests/test_dpmd.py` 追加：

```python
def _parser_config(root, **data_overrides):
    data = {"type": "dpmd", "path": str(root)}
    data.update(data_overrides)
    return {
        "cutoff": 3.0,
        "Data": data,
        "Model": {"Spin": True},
        "Train": {"targetProp": ["energy", "magnetic_forces"]},
    }


def test_extend_appends_frames_loaded_from_datapath(tmp_path):
    first = _write_dpmd_system(tmp_path / "first", include_spin=True)
    second = _write_dpmd_system(tmp_path / "second", include_spin=True)
    dataset = DeePMDData(
        datapath=first,
        properties=["energy", "magnetic_forces"],
        spin=True,
        cutoff=3.0,
    )

    dataset.extend(datapath=str(second))
    assert len(dataset) == 4
    assert dataset[2]["spin"].shape == (2, 3)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("one", ["one"]), (["one", "two"], ["one", "two"])],
)
def test_deepmd_parser_accepts_string_or_list_name(tmp_path, name, expected):
    parser = DeePMDParser(_parser_config(tmp_path, name=name))
    assert parser.get_datapath() == [str(tmp_path / item) for item in expected]


def test_deepmd_parser_can_start_empty_for_train_test_sets(tmp_path):
    train = _write_dpmd_system(tmp_path / "train", include_spin=True)
    test = _write_dpmd_system(tmp_path / "test", include_spin=True)
    parser = DeePMDParser(
        _parser_config(tmp_path, trainSet=[train.name], testSet=[test.name])
    )

    dataset = parser.get_dataset()
    train_dataset, test_dataset = parser.split_by_set(dataset)

    assert len(train_dataset) == 2
    assert len(test_dataset) == 2
    assert train_dataset.indices == [0, 1]
    assert test_dataset.indices == [2, 3]


def test_deepmd_parser_allows_an_explicitly_empty_train_set(tmp_path):
    test = _write_dpmd_system(tmp_path / "test", include_spin=True)
    parser = DeePMDParser(
        _parser_config(tmp_path, trainSet=[], testSet=[test.name])
    )
    train_dataset, test_dataset = parser.split_by_set(parser.get_dataset())
    assert len(train_dataset) == 0
    assert len(test_dataset) == 2
```

- [ ] **步骤 2：运行 parser/extend 测试并确认失败原因准确**

执行：

```bash
pytest -q unittests/test_dpmd.py -k 'extend or parser'
```

预期：分别暴露 `extend()` 未追加、未定义 `name`、无 `Data.name` 时直接抛错以及
空训练索引访问 `train_idx[-1]`。

- [ ] **步骤 3：修复 `DeePMDData.extend()`**

将方法改为：

```python
def extend(self, frames=None, datapath=None):
    if frames is not None:
        self.frames.extend(frames)
    if datapath is not None:
        loaded_frames = []
        for path in expand_path(datapath):
            loaded_frames.extend(
                read_dpdata(
                    path,
                    properties=self.properties,
                    spin=self.spin,
                )
            )
        self.frames.extend(loaded_frames)
```

- [ ] **步骤 4：修复 parser 的名称解析和范围索引**

把 `DeePMDParser` 的两个方法改为：

```python
def get_datapath(self) -> List[str]:
    name = self.data_dict.get("name")
    if name is None:
        return []
    names = [name] if isinstance(name, (str, os.PathLike)) else list(name)
    return [os.path.join(self.data_dict["path"], os.fspath(item)) for item in names]


def split_by_set(self, dataset):
    train_start = len(dataset)
    train_list = [
        os.path.join(self.data_dict["path"], name)
        for name in self.data_dict["trainSet"]
    ]
    dataset.extend(datapath=train_list)
    train_stop = len(dataset)

    test_start = train_stop
    test_list = [
        os.path.join(self.data_dict["path"], name)
        for name in self.data_dict["testSet"]
    ]
    dataset.extend(datapath=test_list)
    test_stop = len(dataset)

    return (
        dataset.subset(list(range(train_start, train_stop))),
        dataset.subset(list(range(test_start, test_stop))),
    )
```

- [ ] **步骤 5：运行 parser/extend 和整个新测试文件**

执行：

```bash
pytest -q unittests/test_dpmd.py -k 'extend or parser'
pytest -q unittests/test_dpmd.py
```

预期：两条命令均全部通过。

- [ ] **步骤 6：提交任务 3**

```bash
git add hotpp/data/dpmd.py hotpp/data/parser.py unittests/test_dpmd.py
git commit -m "fix: make DeePMD dataset splitting append frames"
```

---

### 任务 4：真实 Fe DeePSPIN 冒烟测试与全量回归

**文件：**

- 修改：`unittests/test_dpmd.py`

**接口：**

- 消费：前三个任务完成的 `DeePMDData` 公共接口。
- 产出：本地论文数据存在时验证一帧真实 PW/LCAO 格式；CI 未安装大数据时明确跳过。

- [ ] **步骤 1：写真实 Fe32 数据冒烟测试**

向 `unittests/test_dpmd.py` 追加：

```python
FE_DEEPSPIN_LCAO_FE32 = (
    Path(__file__).resolve().parents[1]
    / "test"
    / "spin"
    / "Fe-DeepSpin"
    / "lcao-datasets"
    / "Fe32"
)


@pytest.mark.skipif(
    not FE_DEEPSPIN_LCAO_FE32.exists(),
    reason="local Fe DeePSPIN dataset is not installed",
)
def test_real_fe_deepspin_frame_can_be_loaded():
    dataset = DeePMDData(
        datapath=FE_DEEPSPIN_LCAO_FE32,
        properties=["energy", "forces", "virial", "magnetic_forces"],
        spin=True,
        cutoff=5.0,
    )

    assert len(dataset) == 99
    data = dataset[0]
    assert data["atomic_number"].shape == (32,)
    assert data["spin"].shape == (32, 3)
    assert data["forces_t"].shape == (32, 3)
    assert data["magnetic_forces_t"].shape == (32, 3)
    assert data["virial_t"].shape == (1, 3, 3)
    assert np.isfinite(data["spin"].numpy()).all()
    assert np.isfinite(data["magnetic_forces_t"].numpy()).all()
```

- [ ] **步骤 2：运行真实数据冒烟测试**

执行：

```bash
pytest -q unittests/test_dpmd.py::test_real_fe_deepspin_frame_can_be_loaded
```

本地预期：`1 passed`；没有论文数据的环境预期：`1 skipped`，跳过原因明确。

- [ ] **步骤 3：运行 reader 测试和完整单元测试套件**

执行：

```bash
pytest -q unittests/test_dpmd.py
pytest -q unittests
```

预期：新 reader 测试全部通过；完整套件无新增失败。若完整套件存在与本改动无关的
既有失败，记录失败测试名和原始错误，不修改无关代码。

- [ ] **步骤 4：做静态差异检查**

执行：

```bash
git diff --check
git status --short
```

预期：`git diff --check` 无输出；状态中只有本任务预期文件。

- [ ] **步骤 5：提交任务 4**

```bash
git add unittests/test_dpmd.py
git commit -m "test: cover published Fe DeePSPIN data loading"
```

- [ ] **步骤 6：记录下一阶段输入约定**

在任务交付说明中明确训练配置使用：

```yaml
Data:
  type: dpmd
Model:
  Spin: true
Train:
  targetProp: [energy, forces, virial, magnetic_forces]
```

并明确下一阶段才讨论 PW/LCAO 划分、loss 权重、`maxSpin`、cutoff 和论文精度验收线，
本次不提前写入未经实验确认的超参数。
