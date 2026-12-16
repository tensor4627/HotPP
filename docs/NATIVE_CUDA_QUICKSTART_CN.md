# HotPP Native CUDA 快速上手

**在 `PreparedInference` 中设置 `backend="native_cuda"`，HotPP 会在首次创建实例时自动编译。** 短程 MiaoNet 支持 16、32、64、128 通道。标准七阶 PME 和按中心元素选择参数的模型支持 32、64 通道。已有兼容模型无需重训。

## 1. 准备环境

使用本仓库的 `native_cuda` 分支。已验证环境为 Linux 或 WSL2、NVIDIA GPU、支持 CUDA 12.8 的驱动、Python 3.12 和 PyTorch 2.11.0+cu128。自动编译还需要 **CUDA Toolkit 12.8**（含 `nvcc`、头文件和 cuBLAS）、兼容的 C++17 编译器及可写的缓存目录。PyTorch 的 CUDA 运行库不包含这套编译工具。 PME 或按元素读出还需同一 Toolkit 中的 cuFFT。

在源码根目录使用 [uv 安装说明](CLUSTER_INSTALL_UV_CN.md) 中的环境。已有可用环境可跳过安装。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -e .
uv pip check
```

在运行推理的终端里检查工具链。如果 `nvcc` 不在搜索路径中，先设置 `CUDA_HOME` 为实际的 Toolkit 安装目录。

```bash
# 按需取消下一行注释并替换为实际路径
# export CUDA_HOME=/usr/local/cuda-12.8
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
unset HOTPP_NATIVE_LIBRARY
nvcc --version
g++ --version
```

没有 GPU 时，可在已安装项目依赖和 pytest 的环境中先运行 CPU 自检。它检查原始模型的力与位力符号，以及模型导出。CUDA 编译、图捕获和推理仍需在 GPU 上验证。

```bash
python -m pytest -q unittests/test_native_cuda.py::test_native_oracle_finite_differences \
  unittests/test_native_archive.py::test_native_archive_export
```

## 2. 开启并验证

将可信的完整 MiaoNet 模型 `model.pt` 和结构 `POSCAR` 放在当前目录。把以下代码保存为 `native_demo.py`，执行 `python native_demo.py`。仅对可信文件使用 `weights_only=False`，Lightning 检查点需先恢复为模型对象，TorchScript 文件不能直接传入。

```python
import torch
from ase.io import read
from hotpp.inference import PreparedInference

assert torch.cuda.is_available(), "PyTorch 未检测到 CUDA"
torch.set_float32_matmul_precision("highest")
model = torch.load("model.pt", map_location="cpu", weights_only=False)
model = model.cuda().float().eval().requires_grad_(False)
engine = PreparedInference(
    model,
    backend="native_cuda",
    radial_table="inline",
    compensated=True,
    properties=("energy", "forces", "virial"),
)
result = engine.predict_atoms(read("POSCAR", format="vasp"))
print("总能量 (eV)", result["energy_p"].item())
print("力和位力的形状", result["forces_p"].shape, result["virial_p"].shape)
print("后端、捕获次数", engine.backend, engine.captures)
assert engine.native.raw_cuda_graph_exec()
```

首次输出 `native_cuda 1` 且断言通过，说明原生 CUDA 图已建立。编译产物默认保存在 `~/.cache/hotpp/native_cuda/`，设置了 `XDG_CACHE_HOME` 时改用该目录下的 `hotpp/native_cuda/`。相同环境后续启动可复用缓存，仍需保留 `nvcc`。连续推理请在循环外创建一次 `engine`。

## 3. 选择计算精度

示例中的三个选项同时适用于短程和兼容的 PME 模型。已有电荷、偶极、四极读出的模型会按自身参数计算长程项。要使用 PME，请显式指定 `native_cuda`。按中心元素选择参数的模型还需要 `radial_table="inline"`。

- **严格 FP32 对照**  将 `compensated` 改成默认值 `False`，重新创建实例。矩阵乘法不使用低精度补偿，能量和位力仍可用 FP64 归约。两种设置共用内联径向插值。对于元素无关的径向网络，若还要核对插值误差，可另用 `radial_table=False, compensated=False`。
- **补偿加速**  SM80 及以上 GPU 可对 32、64 通道的合适矩阵启用三项补偿投影。64 通道的分组反向也可使用 Tensor Core。内联径向表另做逐段 FP64 校验，通过才使用占用少 25% 的紧凑表。可检查 `engine.native.centered_tables`。换势后请用多帧核验完整能量、力和位力。

只需要能量和力时，用 `properties=("energy", "forces")` 并去掉打印位力的代码。GPU 批数据的 PME 推理需要 `cell`，请求应力时还需当前 `volume`。变胞时逐步提供新的晶胞、周期偏移和邻居，保留动态输入的默认设置。首次推理后可查看 `engine.native.pme_info`，其中 `shape` 是当前网格，`sparse_columns` 为正表示正在使用稀疏列变换。

PME 自动沿用模型的网格和多极矩参数。开启内联表和补偿计算后，引擎还可按高斯包络筛除很小的高频项。需要核对这项近似时，将 `compensated` 设为 `False`，并用代表性变胞轨迹对照原模型。详见 [PME 推理](NATIVE_CUDA_CN.md#pme-推理)。

显存紧张时，引擎优先从本步保存的激活前张量恢复部分输入，空间仍不足时才重算消息。可选的 `workspace_limit_bytes` 限制原生工作区，包括 PME 网格和 cuFFT 工作区。首次调用后查看 `engine.native.workspace_bytes` 和 `engine.native.recomputed_inputs`。模型、输入输出和外部邻居表另计。

已有 GPU 邻居表可直接调用 `engine(batch)`。详见 [原生引擎的模型限制、显存预算和输入说明](NATIVE_CUDA_CN.md)。
