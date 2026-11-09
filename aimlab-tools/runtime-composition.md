# HotPP 联用接口与环境交付

本清单来自 HotPP `aimlab@e5d0cc52b0c68756713bee4ef4511996ab27ca99` 的实际接口；该提交是本轮接入材料更新前的源码基线，不是联合验证结论。PyDyn 消费端审查基线为合并后的 `main@1d11438ed07eda6035854edb271f7311f60cb317`。本轮未安装、编译或运行科学工具；下面各模式的真实联合测试均为 `not_run`。

## 1. 支持关系与运行边界

| 生产者 → 消费者 | 实际入口与模式 | 约束与联合用例 |
| --- | --- | --- |
| HotPP 导出 → ASE MD | `hotpp/entrypoints/freeze.py` 保存 `ase-infer.pt`；`interface/ase/hotase.py:MiaoCalculator` 使用 `torch.jit.load`，ASE `VelocityVerlet` 在同进程逐步调用计算器 | 原子序数输入；显式匹配 dtype/device；本仓库 `hotpp.export.ase-md` 提供两步真实消费入口 |
| HotPP 导出 → LAMMPS | `freeze.py` 保存 `lammps-infer.pt`；`interface/lammps/src/pair_miao.cpp:PairMIAO` 用 LibTorch 在每次受力调用中加载/调用 TorchScript | LAMMPS `type-1` 索引与导出 `symbols` 顺序一致；需实际编译了 `pair_style miao` 的独立 LAMMPS 环境；本仓库 `hotpp.export.lammps-md` 提供两步入口，未配置目标时 `blocked` |
| HotPP 导出 → 普通 PyDyn | 消费端 `pydyn/forces/hotpp_force.py:MiaoForceModel` → `TorchMLForceModel.load_torchscript_model` → `torch.jit.load(...).cuda()` | 使用 ASE 语义导出，不能使用 LAMMPS 重映射产物；普通 PyDyn 默认模型输入 FP32，而现有 Studio `hotpp.export` 固定 `--double`，该 FP64 产物不得被当作已兼容；由消费端对应最小用例验证，未验证即不放行 |
| HotPP eager → 优化 PyDyn | `OptimizedMiaoForceModel(model_file=...)` 使用 `torch.load(weights_only=False)` 并导入 `hotpp.inference.PreparedInference` | 可信完整 eager 模型，不能传入 TorchScript；PyDyn、HotPP、Torch、CuPy 与完整 Python 导入链在同一环境；消费端提供 `--forcefield hotpp-eager` 用例 |

HotPP 仓库还包含 `interface/lammps/src/SPIN/pair_spinmiao.cpp` 及磁性模型接口。其数据、模型、spin 单位与联合验证须按实际磁性任务另行交付；本次普通 E/F 用例不证明 spin 路线。HotPP 本身不提供增强采样 hook，不以“能输出力”推定任何增强采样组合已经兼容。GPUMD/GPU-Sampling 的默认构建也不能由 HotPP 导出成功推定具备 HotPP loader。

上述 MD 受力调用均为同一运行任务内部的 on-the-fly 接口，不是每个时间步提交一个 HotPP 作业。训练/导出可先完成并使用独立环境；进入 MD 后，全部运行依赖必须在该运行单元可同时满足。

## 2. 依赖与产物约束

| 阶段 | 交付要求与事实来源 |
| --- | --- |
| 训练/导出 | `setup.py` 声明 Python>=3.8、Torch/Lightning/ASE 等依赖；`requirements.txt`/`uv.toml` 的已锁定 Linux/NVIDIA 栈为 Python 3.12、`torch==2.11.0+cu128`、`pytorch-lightning==2.6.5` 及其配套依赖。它是该训练/编译栈的精确锁定，不是所有消费者版本都已验证的证明 |
| TorchScript Python 消费 | 需要实际可加载该归档的 Torch、ASE（ASE 路线），PyDyn 路线另需 CuPy 和其实际依赖；不能仅比较 Torch 主版本或 `.pt` 后缀。归档是否依赖定制算子须在目标加载环境检查 |
| LAMMPS 原生消费 | 独立版本化 LAMMPS、该仓库 `interface/lammps` 插件源码、LibTorch、编译器/C++ ABI、CUDA/驱动及模型 dtype；记录实际二进制和库身份。存在 C++ 源码不等于目标二进制已经包含插件 |
| eager/PreparedInference | 必须可导入保存模型的 HotPP Python 类。`hotpp.model.__init__` 还会导入 Lightning 模块；不能只装 Torch。`PreparedInference` 使用 Torch 编译器/CUDA Graph 和实际传递依赖，不能用训练环境与 MD 环境的两个 venv 满足同一解释器的冲突约束 |

`freeze.py` 先保存原子序数语义的 ASE 归档，再按照 `-s` 元素顺序修改 embedding 和 `atomic_number_to_type` 后保存 LAMMPS 归档；两个文件不能互换。能量、坐标和力单位须与训练集保持一致，当前测试数据采用 eV、Å、eV/Å；LAMMPS 用 `units metal`。接口不执行通用科学单位换算。

普通 PyDyn 输入包括真实 `atomic_number`、完整有向邻居 `idx_i/idx_j`、Å 坐标与 offset、`n_atoms/batch/cell/scaling/volume`；模型返回 `energy_p/forces_p/virial_p`。它经 CuPy/Torch DLPack 转换，默认输入 FP32、结果转为 CuPy FP64。只转换容器不证明跨 stream、存储寿命或 dtype 兼容。不得在哈希确认后静默修改模型精度；需要另一种精度时明确重新导出、记录新哈希并验证所选模式。

优化 PyDyn 要求同 CUDA 设备、FP64 几何、整数原子序数、完整有向邻居且物理 cutoff 与模型一致，运行属性固定为所选 E/F/virial 子集。HotPP `PreparedInference` 接受冻结 ordinary MiaoNet 或其支持的 composite 主模型，拒绝不支持的边更新/模型类型；其输出缓冲由 CUDA Graph 持有且会在下次调用覆盖。固定属性、静态输入、原子数、dtype/shape/device、cell/strain 和模型变更都须遵守实际重建/验证约定，不能在运行中替换。

本仓库当前没有 HotPP AOTI 导出接口，不能把 eager 或 TorchScript 改名为 `.pt2`。涉及另一工具的显式 AOTI 模式时，任一版本/ABI/device 不兼容必须失败，不得自动换为其他后端。相互冲突的精确 pin 由 Studio 报告，不能自行放宽。

## 3. 最小联合验收与调用

已有 `hotpp.export.basic` 从已跟踪的小数据和一 epoch 配置生成可信 eager 模型及两个 TorchScript 产物。它只证明导出与 CPU 重新加载，**不证明 MD 消费**。先在独立的新输出根执行该例，保留 `run-export/` 和日志，再计算目标产物哈希并运行以下对应消费者：

```text
python <hotpp-repo>/aimlab-tools/tests/joint-md/run-test.py --consumer ase --model <run-export/ase-infer.pt> --model-sha256 <sha256> --precision float64 --device cuda --steps 2 --timeout 90 --out <new-output-directory>
python <hotpp-repo>/aimlab-tools/tests/joint-md/run-test.py --consumer lammps --model <run-export/lammps-infer.pt> --model-sha256 <sha256> --precision float64 --device cuda --lammps <selected-lammps-executable> --lammps-sha256 <registered-binary-sha256> --steps 2 --timeout 90 --out <another-new-output-directory>
```

这些参数属于明确的小型接口测试选择，不是生产动力学参数。默认结构为本仓库 `example_lr/charged-dimer/data/test-id0.xyz` 首帧；模型由同一已跟踪训练资源生成。ASE 用例经过本仓库实际计算器执行两步；LAMMPS 用例生成匹配元素顺序的 data/in 文件并运行真实 `pair_style miao`，核对终态步数、有限热力学量和原子受力。`--device cuda` 的 LAMMPS 用例还要求真实输出显示 GPU 路线，不能自动 CPU 替代。所选 LAMMPS 二进制必须匹配配置绑定的 SHA256，并在运行前后复核；CPU/CUDA 请求与实际原生 loader 选择不符时失败，不修改设备可见性来制造通过。缺依赖/目标二进制/输入为 `blocked`，执行、加载或输出检查失败为 `failed`。

PyDyn 消费侧最小入口由其 `aimlab-tools/tests/runtime/run-test.py` 提供，使用该工具版本随附说明绑定实际模型、哈希和结构，例如：

```text
python <pydyn-repo>/aimlab-tools/tests/runtime/run-test.py --forcefield hotpp-torchscript --sampling none --model <ase-compatible-FP32-artifact> --model-sha256 <sha256> --structure <matching-extxyz> --steps 2 --timeout 90
python <pydyn-repo>/aimlab-tools/tests/runtime/run-test.py --forcefield hotpp-eager --sampling none --model <trusted-eager-model> --model-sha256 <sha256> --structure <matching-extxyz> --steps 2 --timeout 90
```

PyDyn eager 模式不能使用 `ase-infer.pt` 代替 eager 模型；普通模式不能把现有固定 FP64 导出默认当作 FP32 接口通过。消费端版本、模型类型/精度、源码与产物哈希都须绑定到证据。两个仓库更新后的声明提交由 Studio 选择，示例中的 API 位置不是任意旧版都支持的保证。

## 4. Studio 的完整组配置责任

Studio 应核对实际所选 forcefield/MD/采样接口，解析完整依赖闭包，按必须共同运行的成员建立版本化环境，再执行实际目标测试。三方选择（例如 HotPP + PyDyn + 采样 hook）须经过同时启用全部成员的有界 MD 用例；两个配对的通过不能推出三方通过。偏置状态、历史提交时机、力/能量合成及重启必须由实际消费端的对应 hook 验证，HotPP 导出例不代替它们。

当前 manifest 保持严格 v1：本说明通过 `guidance.configuration` 纳入，联合用例沿用 `tests.cases` 和功能双向映射。声明检查不会自动解析本表、求解环境或激活工具组；通用科学组自动配置尚待实现。真实安装、单工具测试、连接兼容和联合运行分别记录 `passed / failed / blocked / not_run`；本次材料更新的科学执行仍为 `not_run`。
