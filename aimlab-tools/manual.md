# HotPP 操作手册（AimLab 内部工具声明）

MD 联用的实际接口、加载模式、构建/导出/运行依赖、元素与精度约定及完整组验收责任见 [联用指导](runtime-composition.md)。导出后通过 [联合用例](tests/joint-md/README.md) 在实际 ASE/LAMMPS 目标加载同一哈希产物并执行有界 MD；普通 PyDyn 与优化 eager 模式使用各自声明的消费端接口，不能仅凭 `.pt` 后缀互换。当前材料更新没有运行科学测试，也没有配置或激活任何用户环境。

HotPP（High order tensor Passing Potential）用于训练、评估与导出等变张量势模型。本手册只覆盖本仓库声明的三个 Studio engine 路由，操作细节以仓库源码和 `README.md` 为准；机器声明见 [manifest.json](manifest.json)，交付/操作 skill 见 [SKILL.md](SKILL.md)，测试入口见 [tests/README.md](tests/README.md)。

## 用途

| 功能 | 命令 | 产物 |
| --- | --- | --- |
| 训练 | `hotpp train -i input.yaml -o model` | `model/best.pt`、`model/best.ckpt`、`metadata.yaml` |
| 评估 | `hotpp eval -m <model_file> -d <dataset_file> --device cuda --datatype ase` | `output_*.npy`、`target_*.npy`、`n_atoms.npy` |
| 导出 | `hotpp freeze <model_file> -s <symbols...> -o infer.pt --double -d cuda` | `ase-infer.pt`、`lammps-infer.pt` |

## 生产调用声明

生产调用以 `manifest.json` 的 `functions[].operation.command` 为准：`{executable:hotpp}` 是所选用户环境注册的 `hotpp` 可执行文件（`setup.py` 的 console_scripts 生成，由契约 `{executable:hotpp}` token 绑定）；`{input-yaml}`、`{model-file}`、`{dataset-file}`、`{checkpoint}`、`{symbols}` 是已声明的输入/参数 token。`symbols` 数组按元素展开为多个 argv；可选参数 `checkpoint` 省略时 `--load_checkpoint` 与 `{checkpoint}` 都不出现。安装后直接运行下文的 `hotpp ...` 命令与生产声明等价。

## 安装

在仓库根目录：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
source .venv/bin/activate
uv pip check
hotpp -v
```

或用 `pip install -e .`。发行包名是 `miaonet`，import 名与命令名是 `hotpp`。需要 NVIDIA GPU 与匹配的 CUDA 驱动（hotpp-fast 验证栈为 CUDA 12.8）。检查：`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`。

## 输入准备

- **训练**：写一份 YAML 配置，至少给出 `cutoff`、`device`、`Data`（`type: ase`、`path`、`trainSet`、`testSet`、`trainBatch`、`testBatch`、`numWorkers`）以及 `Model`、`Train` 字段；常用字段见 `examples/carbon/input.yaml`、`examples/water/dipole.yaml`。配置里的数据路径相对工作目录解析。续训时再准备一个 Lightning `.ckpt`。
- **评估**：准备一个完整 eager 模型（通常为训练产物 `model/best.pt`）与 ASE 可读数据集（`.xyz`/`.traj`，含能量/力标签）。
- **导出**：准备完整 eager 模型与化学元素符号数组（覆盖训练元素，按 LAMMPS 类型顺序）。

声明中的 `model-file`、`dataset-file`、`checkpoint` 对应 engine-contracts 的 `input_file_parameters`：其值是任务 files entries 中真实文件的保留基名（不重命名、不改写文件内容）。

## 参数

- 训练：`-i/--input_file`（默认 `input.yaml`）、`-o/--output_folder`（默认 `outDir`）、`--load_checkpoint`（续训）、`--load_model`（直接加载模型）。批量与训练预算在 YAML 的 `Data`/`Train` 字段中设置。
- 评估：`-m/--modelfile`、`-d/--datapath`、`--device`（Studio 适配器固定 `cuda`）、`--datatype`（固定 `ase`）、`-p/--properties`（默认 `energy forces`；Studio 当前不传覆盖）、`-b/--batchsize`、`--num_workers`。
- 导出：位置参数 `model`、`-s/--symbols`、`-o/--output`（默认 `infer.pt`）、`--double`、`-d/--device`（Studio 适配器固定 `cuda`）。
- 声明侧参数映射：训练 `checkpoint`（可选，追加 `--load_checkpoint`）；评估 `model-file`/`dataset-file`（必填，对应 engine 参数 `model_file`/`dataset_file`，由 `-m`/`-d` 传入）；导出 `model-file`（必填，作为 freeze 位置参数）与 `symbols`（必填数组，按元素展开为 `-s` 后的多个 token）。必填参数没有默认值；`checkpoint` 默认 `null` 表示不加载检查点。

## 运行

在独立工作目录中执行（生产声明即以下命令的 token 形式，`{executable:hotpp}` 解析为安装后的 `hotpp` 可执行文件；也可用 `python -m hotpp.entrypoints.main` 等价替代 `hotpp`）：

```text
hotpp train -i input.yaml -o model
hotpp eval -m model/best.pt -d data/test.xyz --device cuda --datatype ase
hotpp freeze model/best.pt -s C N O H -o infer.pt --double -d cuda
```

训练时 `--output_folder` 目录已存在会先重命名旧目录（`model` → `model1` 等）；先确认目录状态再重跑。

## 输出读取

- `model/best.pt`：`torch.load("model/best.pt", map_location="cpu", weights_only=False)` 得到完整模型；`model/best.ckpt` 用于续训。
- `metadata.yaml`：记录 `cutoff`、`elements`（原子序数）、`ground_energy`、`std`、`mean`、`nNeighbor`。
- 评估产物：`numpy.load(f, allow_pickle=True)` 读取 `output_energy.npy`（每结构一条）、`output_forces.npy`（每原子一行）、`target_*.npy`、`n_atoms.npy`。
- 导出产物：`torch.jit.load(path, map_location="cpu")` 读取 `ase-infer.pt`（ASE 原子序数语义）与 `lammps-infer.pt`（LAMMPS 类型映射语义）；两者不能互换。

## 错误处理

- 退出码非 0：保留日志、配置与已有产物，先核对数据/模型路径、`device`/CUDA、依赖版本，再重试；不要用失败运行的部分产物继续评估或导出。
- 环境缺少依赖、torch 无 CUDA 或找不到入口时，按 `blocked` 记录，补齐环境后重跑；不要手工伪造产物。
- 训练出现无 checkpoint：检查验证集标签与 `allowMissing`、`evalStepInterval`/`evalEpochInterval` 是否让验证和保存实际发生。
- 导出前确认 `-s` 符号覆盖模型训练元素，且消费端（ASE 或 LAMMPS）与产物语义匹配。

## 测试

三个最小接入用例位于 `tests/train`、`tests/eval`、`tests/export`；总入口与通过标准见 [tests/README.md](tests/README.md)。这些用例只验证安装/依赖/设备/入口/产物，不承担代码正确性、精度或收敛验证。
