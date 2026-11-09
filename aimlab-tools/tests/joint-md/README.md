# HotPP 导出产物的真实 MD 消费

本目录提供 `hotpp.export.ase-md` 与 `hotpp.export.lammps-md` 两个有界联合用例，归属 `hotpp.export`。它们证明指定归档在目标消费者中可以实际调用，不验证科学精度或长轨迹稳定性。本轮仅交付入口，未运行科学计算。

前置：先在独立输出根执行现有 `../export/run-test.py`，取得从已跟踪小训练集生成的 `run-export/model/best.pt`、`ase-infer.pt` 与 `lammps-infer.pt`；为所选归档计算 SHA256。测试资源为本目录 wrapper、`../../runtime-composition.md` 所述接口、`../export/input.yaml`、`../hotpp_test_common.py` 与仓库 `example_lr/charged-dimer/data/{train,test}-id0.xyz`。没有模型、哈希、依赖或所选目标时报告 `blocked`；下载地址不能替代已取得资源。

| 模式 | 必需真实环境 | 输出与通过标准 |
| --- | --- | --- |
| `--consumer ase` | 安装所选 Torch/ASE，CUDA 模式有真实 CUDA；本仓库 `interface/ase/hotase.py:MiaoCalculator` | `receipt.json`、`trajectory.extxyz`、`observations.json`；加载指定哈希与 dtype 的 ASE 语义归档，经真实 ASE VelocityVerlet 完成明确两步，能量/力/坐标形状正确且有限 |
| `--consumer lammps` | 上述 Python 输入准备依赖，另有包含 `pair_style miao` 的单进程 LAMMPS/LibTorch 二进制；匹配 ABI/CUDA/dtype | `receipt.json`、`input.data`、`in.lammps`、`lammps.log`、`final.dump`；真实 LAMMPS 完成两步，最终 Step 精确一致，thermo 与受力有限，指定 CUDA 时实际走 GPU |

从任意目录调用（`--out` 必须是仓库外尚不存在的新目录，禁止覆盖）：

```text
python <hotpp-repo>/aimlab-tools/tests/joint-md/run-test.py --consumer ase --model <ase-infer.pt> --model-sha256 <sha256> --precision float64 --device cuda --steps 2 --timeout 90 --out <new-output>
python <hotpp-repo>/aimlab-tools/tests/joint-md/run-test.py --consumer lammps --model <lammps-infer.pt> --model-sha256 <sha256> --precision float64 --device cuda --lammps <selected-binary> --lammps-sha256 <registered-binary-sha256> --steps 2 --timeout 90 --out <other-new-output>
```

默认首帧为固定 23 原子、C/N/O/H 数据，LAMMPS 类型顺序固定为导出例的 `C N O H`，因此只用于同一前置资源产生的归档。自行选模型时必须提供匹配结构并核对元素顺序；不能将两个导出文件互换。`--precision` 必须符合归档参数；wrapper 不转换归档 dtype，不使用静默后端 fallback。ASE `--device cpu` 是单独明确的 CPU 模式，不证明 CUDA；声明用例选择 CUDA。

退出码 0 为实际通过；1 为执行、超时或产物检查失败；2 为必要环境/资源缺失。保留 stdout/stderr、`receipt.json`、模型哈希、原环境及源码身份和真实检查结果；不自动清理既有目录或重试未知作业。90 秒只界定本联合用例，不覆盖前置训练/导出。单进程 LAMMPS 不证明 MPI。spin、优化 PyDyn eager 和三方采样均不由这两个配对例证明；见 [联用指导](../../runtime-composition.md)。

LAMMPS 必须显式给出配置绑定的 --lammps-sha256，运行前后复核二进制；其 loader 会自动检测 CUDA，因此 CPU 请求若实际选择 GPU 也必须失败。源码需为可识别且 tracked-clean 的所选提交，不能只记录提交号而忽略未提交改动。
