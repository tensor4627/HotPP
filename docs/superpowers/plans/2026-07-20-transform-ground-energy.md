# transform ground energy 与 Fe16 PT 数据集实施计划

> **执行要求：** 必须使用 `superpowers:executing-plans` 逐任务执行，并在每个检查点核对测试结果。所有步骤使用复选框跟踪。

**目标：** 为 `hotpp transform` 增加适用于全部输入格式的 `--ground-energy` 能量平移和 `--output` 输出路径，并生成、验证完整的 Fe16 LCAO cutoff 5 PT 数据集与独立训练配置。

**架构：** CLI 只负责收集参数，`get_dataset` 将 `ground_energy` 统一传入各 dataset。ASE、ASE-DB、rMD17 和 DeePMD 在 `AtomsDataset.atoms_to_data` 中、转成 HotPP tensor 之前平移能量；PT 输入则在 `PtData.__getitem__` 中创建新的平移 tensor。transform 将平移常数写入 PT metadata，但 PT 训练 reader 不读取该字段再次平移。

**技术栈：** Python、PyTorch、NumPy、ASE、pytest、YAML、DeePMD `.npy` 数据格式。

## 全局约束

- 平移参数统一命名为 `ground_energy` / `--ground-energy`，不使用 `energy-reference`。
- 公式固定为 `E_out = E_source - N_atoms * ground_energy`，其中 `ground_energy` 单位为 eV/atom。
- `--ground-energy` 适用于 ASE、ASE-DB、rMD17、DeePMD、PT，不与 `--datatype dpmd` 绑定。
- 原始格式必须在转换为 `EnvPara.FLOAT_PRECISION` 之前平移，且不得修改原始 ASE 对象或 `.npy` 文件。
- PT→PT 沿用输入 tensor dtype，且不得原地修改输入 PT 的 tensor。
- 不提供 `--ground-energy` 时保持原能量不变；metadata 中记录 `ground_energy: None`。
- 不提供 `--output` 时保持旧输出命名；提供时精确使用指定路径，不自动创建父目录。
- 不覆盖 `/home/gegejun/work/hotpp/test/spin/Fe/input.yaml`，只新建 `input-pt.yaml`。
- 不恢复、不运行、不提交 `unittests/test_complete.py` 和 `unittests/test_qm7.py`。
- 不启动正式长时间训练，只完成完整转换、数据边界与首 batch 验证。

---

## 文件结构

- 新建 `unittests/test_transform.py`：覆盖 CLI、各 reader、metadata、默认兼容性和 PT→PT 行为。
- 修改 `hotpp/entrypoints/main.py`：声明 `--ground-energy` 与 `-o/--output`。
- 修改 `hotpp/entrypoints/transform.py`：传参、指定输出文件、记录 metadata。
- 修改 `hotpp/data/__init__.py`：在 dataset 工厂统一转发 `ground_energy`。
- 修改 `hotpp/data/utils.py`：原始 ASE `Atoms` 到 tensor 的唯一能量平移实现。
- 修改 `hotpp/data/asedata.py`：ASE 与 ASE-DB 保存并转发平移参数。
- 修改 `hotpp/data/md17.py`：rMD17 保存并转发平移参数，同时保持 properties 语义。
- 修改 `hotpp/data/dpmd.py`：transform 使用通用平移；训练配置原有 `energyReference` 保持兼容且不重复平移。
- 修改 `hotpp/data/ptdata.py`：PT→PT 返回非原地平移的 frame tensor。
- 新建 `test/spin/Fe/input-pt.yaml`：指向完整 PT 的三目标训练配置。
- 生成 `test/spin/Fe/Fe16-lcao-cutoff5.pt`：34,228 帧的忽略文件，不纳入 Git。

---

### 任务 1：CLI 与显式输出路径

**文件：**

- 新建：`unittests/test_transform.py`
- 修改：`hotpp/entrypoints/main.py`
- 修改：`hotpp/entrypoints/transform.py`

**接口：**

- 输入：CLI `hotpp transform --ground-energy FLOAT -o PATH ...`
- 输出：`transform.main(..., ground_energy: Optional[float], output: Optional[str])`
- metadata：`{"cutoff": float, "n_data": int, "ground_energy": Optional[float]}`

- [ ] **步骤 1：编写失败测试**

  在 `unittests/test_transform.py` 中用 `monkeypatch.setattr(sys, "argv", ...)` 验证 `parse_args()` 能解析 `--ground-energy -4.25` 和 `-o converted.pt`，并验证未提供时两者均为 `None`。再构造一帧最小 ASE 数据，直接调用 `transform.main`，断言指定文件存在且 metadata 包含 ground energy。

- [ ] **步骤 2：确认测试按预期失败**

  运行：

  ```bash
  pytest -q unittests/test_transform.py -k 'cli or explicit_output'
  ```

  预期：CLI 报告未知参数，或 `transform.main` 未接受 `ground_energy` / `output`。

- [ ] **步骤 3：实现最小 CLI 与输出逻辑**

  在 transform 子命令加入：

  ```python
  parser_transform.add_argument(
      "--ground-energy", type=float, default=None,
      help="per-atom ground energy subtracted before serialization",
  )
  parser_transform.add_argument(
      "-o", "--output", type=str, default=None, help="output PT file",
  )
  ```

  `transform.main` 增加两个具名参数，将 `ground_energy` 传给 `get_dataset`；保存时使用：

  ```python
  meta_data = {
      "cutoff": cutoff,
      "n_data": len(dataset),
      "ground_energy": ground_energy,
  }
  output_path = output or f"{datapath}-{'-'.join(properties)}-{cutoff}.pt"
  torch.save((collated_data, collated_number, meta_data), output_path)
  ```

- [ ] **步骤 4：验证任务 1**

  运行：

  ```bash
  pytest -q unittests/test_transform.py -k 'cli or explicit_output'
  ```

  预期：相关测试全部通过。

- [ ] **步骤 5：检查点提交**

  ```bash
  git add hotpp/entrypoints/main.py hotpp/entrypoints/transform.py unittests/test_transform.py
  git commit -m "feat: configure transform ground energy output"
  ```

---

### 任务 2：原始数据格式的统一高精度能量平移

**文件：**

- 修改：`unittests/test_transform.py`
- 修改：`hotpp/data/__init__.py`
- 修改：`hotpp/data/utils.py`
- 修改：`hotpp/data/asedata.py`
- 修改：`hotpp/data/md17.py`
- 修改：`hotpp/data/dpmd.py`

**接口：**

- `get_dataset(..., ground_energy: Optional[float] = None)`
- `AtomsDataset.__init__(..., ground_energy: Optional[float] = None)`
- `AtomsDataset.atoms_to_data(..., ground_energy: Optional[float] = None)`
- reader 构造器均接受 `ground_energy` 并传给公共实现。

- [ ] **步骤 1：为公共平移语义编写失败测试**

  增加三组测试：

  1. ASE 两原子结构总能量 `-10.0`、ground energy `-4.0`，期望 `energy_t == -2.0`，并断言源 `atoms.info["energy"]` 仍为 `-10.0`。
  2. 最小 rMD17 `.npz` 使用相同数据，期望相同平移结果。
  3. 两帧 DeePMD 数据包含 energy、forces、virial、spin、force_mag，转换后能量满足公式，原始 `energy.npy` 字节对应的数组不变，其他目标与邻接 tensor 和未平移 dataset 完全一致。

- [ ] **步骤 2：确认测试按预期失败**

  运行：

  ```bash
  pytest -q unittests/test_transform.py -k 'ase_ground or rmd17_ground or dpmd_ground'
  ```

  预期：`get_dataset` 或 reader 不接受 `ground_energy`，或能量仍未平移。

- [ ] **步骤 3：实现公共的 tensor 前平移**

  `AtomsDataset` 保存 `self.ground_energy`。`atoms_to_data` 在 property 循环中为 energy 构造局部值：

  ```python
  value = atoms.info[key]
  if key == "energy" and ground_energy is not None:
      value = np.asarray(value, dtype=np.float64) - len(atoms) * ground_energy
  data[key + "_t"] = torch.tensor(
      value, dtype=EnvPara.FLOAT_PRECISION
  ).reshape(padding_shape[key])
  ```

  不回写 `atoms.info["energy"]`。`get_dataset`、ASE、ASE-DB、rMD17、DeePMD 均转发这一参数。DeePMD 的旧 `energy_reference` 继续在 `read_dpdata` 生效，通用 `ground_energy` 只在 `atoms_to_data` 生效，因此 transform 不会双重平移。

- [ ] **步骤 4：验证全部原始格式**

  运行：

  ```bash
  pytest -q unittests/test_transform.py -k 'ase_ground or rmd17_ground or dpmd_ground'
  pytest -q unittests/test_dpmd.py
  ```

  预期：新测试全部通过，既有 DeePMD reader 测试全部通过。

- [ ] **步骤 5：检查点提交**

  ```bash
  git add hotpp/data/__init__.py hotpp/data/utils.py hotpp/data/asedata.py hotpp/data/md17.py hotpp/data/dpmd.py unittests/test_transform.py
  git commit -m "feat: shift raw dataset energies during transform"
  ```

---

### 任务 3：PT→PT、metadata 与向后兼容

**文件：**

- 修改：`unittests/test_transform.py`
- 修改：`hotpp/data/ptdata.py`
- 必要时修正：`hotpp/entrypoints/transform.py`

**接口：**

- `PtData(..., ground_energy: Optional[float] = None)`
- `PtData.__getitem__` 返回的 `energy_t` 为新 tensor；底层 `collect_data["energy_t"]` 不变。

- [ ] **步骤 1：编写 PT 与兼容性失败测试**

  增加以下断言：

  - PT→PT 对两原子结构按公式平移，输出 dtype 与输入一致，加载过的源 dataset tensor 在转换前后数值不变。
  - 不提供 ground energy 时，输出 energy、forces、virial、spin、magnetic_forces、邻接 tensor 与源 dataset 一致。
  - 默认输出路径仍为 `<datapath>-<properties>-<cutoff>.pt`。
  - metadata 的 `ground_energy` 在提供参数时为该浮点值，不提供时为 `None`。

- [ ] **步骤 2：确认 PT→PT 测试失败**

  运行：

  ```bash
  pytest -q unittests/test_transform.py -k 'pt_to_pt or default_output or unchanged_without_ground or metadata'
  ```

  预期：PT 能量未平移或 metadata 缺字段。

- [ ] **步骤 3：实现 PT 非原地平移**

  `PtData` 调用父类构造器保存 `ground_energy`。首次重建 frame 时，在本地字典中替换 energy：

  ```python
  if self.ground_energy is not None and "energy_t" in data:
      n_atoms = data["n_atoms"].sum().to(data["energy_t"].dtype)
      data["energy_t"] = data["energy_t"] - n_atoms * self.ground_energy
  ```

  不修改 `self.collect_data`，也不依据源 PT metadata 自动平移。

- [ ] **步骤 4：运行 transform 专项与全量有效单测**

  运行：

  ```bash
  pytest -q unittests/test_transform.py
  pytest -q --ignore=unittests/test_complete.py --ignore=unittests/test_qm7.py unittests
  ```

  预期：所有收集到的有效测试通过。

- [ ] **步骤 5：检查点提交**

  ```bash
  git add hotpp/data/ptdata.py hotpp/entrypoints/transform.py unittests/test_transform.py
  git commit -m "feat: support ground energy in PT transforms"
  ```

---

### 任务 4：生成 Fe16 完整 PT 与独立训练配置

**文件：**

- 新建：`test/spin/Fe/input-pt.yaml`（被仓库忽略）
- 生成：`test/spin/Fe/Fe16-lcao-cutoff5.pt`（被仓库忽略）

**接口：**

- 输入：`test/spin/Fe-DeepSpin/lcao-datasets/Fe16` 的 `set.000` 至 `set.006`
- 输出：34,228 帧、cutoff 5 Å、ground energy `-3409.0780382327252 eV/atom` 的单个 PT 文件。

- [ ] **步骤 1：执行前资源与进程检查**

  运行 `ps` 检查是否存在用户启动的 `hotpp train`，并用 `df -h`、`free -h` 检查磁盘和内存。不得停止用户进程；若资源冲突则保留代码成果并报告，不强行转换。

- [ ] **步骤 2：执行完整转换**

  在 `test/spin/Fe` 运行：

  ```bash
  hotpp transform \
    -c 5.0 \
    -t dpmd \
    -p energy forces virial magnetic_forces \
    --spin \
    --ground-energy -3409.0780382327252 \
    --num_workers 8 \
    -o Fe16-lcao-cutoff5.pt \
    ../Fe-DeepSpin/lcao-datasets/Fe16
  ```

  预期：命令成功退出，并生成非空 PT 文件；原始 `.npy` 不变。

- [ ] **步骤 3：新建 `input-pt.yaml`**

  复制用户当前 `input.yaml` 的模型与训练设置，只将 Data 改为：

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

  文件中不得出现 `energyReference`，不得修改现有 `input.yaml`。

- [ ] **步骤 4：验证 PT 内容和切分边界**

  使用 Python 加载 PT 和 `input-pt.yaml`，断言：

  ```python
  assert metadata["n_data"] == 34228
  assert metadata["cutoff"] == 5.0
  assert metadata["ground_energy"] == -3409.0780382327252
  assert len(trainset) == 30000
  assert len(testset) == 4228
  assert abs(float(dataset[0]["energy_t"][0]) - 1.9373) < 1e-3
  ```

  还需读取训练和测试各一个 batch，确认 `energy_t`、`forces_t`、`magnetic_forces_t`、`spin` 全部存在且有限，`virial_t` 存在于序列化数据中。

- [ ] **步骤 5：检查用户文件和 Git 边界**

  对比执行前后的 `test/spin/Fe/input.yaml` 校验和，确认未覆盖；运行 `git status --short`，确认大型 PT、日志、metadata 以及两个旧单测删除项均未被纳入功能提交。

---

### 任务 5：最终回归与交付检查点

**文件：**

- 复核：上述全部源码、测试、设计和计划文件。

- [ ] **步骤 1：运行静态语法检查**

  ```bash
  python -m compileall -q hotpp unittests/test_transform.py
  ```

  预期：退出码为 0。

- [ ] **步骤 2：运行最终测试**

  ```bash
  pytest -q unittests/test_transform.py unittests/test_dpmd.py
  pytest -q --ignore=unittests/test_complete.py --ignore=unittests/test_qm7.py unittests
  ```

  预期：全部有效测试通过。

- [ ] **步骤 3：审计差异**

  运行 `git diff --check`、`git status --short`、`git log --oneline -5`，确认无空白错误、无用户训练文件进入提交、无旧单测被恢复或提交。

- [ ] **步骤 4：最终报告**

  报告各检查点 commit、测试通过数、PT 文件大小、metadata、首帧平移能量、训练/测试帧数，以及 `input-pt.yaml` 路径；明确没有启动正式训练。
