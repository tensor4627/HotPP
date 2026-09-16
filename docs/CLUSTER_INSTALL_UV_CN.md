# hotpp-fast 集群安装（uv）

本文件针对 Linux NVIDIA GPU 上的训练和编译推理。推荐 Python 3.12，
固定 PyTorch 2.11.0+cu128 和 pytorch-lightning 2.6.5，与本地验证版本一致。
这是直接依赖清单，不是所有间接依赖的完整锁文件；Triton、CUDA 运行库及
其他间接依赖由 uv 解析。没有在目标集群上验证前，不代表该集群已通过数值验收。

## 系统环境

- Linux x86_64，glibc >= 2.28；在计算节点运行 `getconf GNU_LIBC_VERSION`。
- NVIDIA GPU 及支持 CUDA 12.8 的驱动，建议较新的 570 系列或更高版本。
- 可用的 `gcc`、`g++`（建议 GCC 12/13）以及 Python 开发头文件。
- 足够的磁盘空间、可写且允许加载编译产物的缓存目录。
- uv；如果不识别 `torch-backend` 配置，更新 uv 后再安装。

PyTorch wheel 提供所需 CUDA 运行库。当前纯 PyTorch/Inductor/Triton 路径
通常不需要另外安装完整 CUDA Toolkit/nvcc；自行添加 CUDA 扩展时另行配置。
不需要 DPA4C、DeepMD、pynep、GPUMD 或外部 FFTW。
requirements 无法安装系统驱动、glibc 和宿主编译工具。

## 在线安装

在包含最新修复的 hotpp-fast 源码根目录运行：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
source .venv/bin/activate
uv pip check
hotpp -v
```

若已有 Python 3.12，可使用 `uv venv --python /path/to/python3.12 .venv`。
若没有，uv 可以下载 Python，需要安装节点能够联网。
根目录的 `uv.toml` 仅为 PyTorch 生态选择 cu128 索引，其他包仍使用常规
Python 包索引。在其他目录调用时可显式加 `--torch-backend=cu128`。
使用固定后端可以在没有 GPU 的登录节点安装，避免自动检测选成 CPU 包。

这里使用 `uv pip` 管理 requirements 和现有 setuptools 项目，不使用 `uv sync`。
从源码安装的包名仍是 `miaonet`，Python 导入名和命令名是 `hotpp`。

## 编译与检查

运行时会针对集群 GPU 编译，不能把本机 RTX 4090 的缓存当作通用二进制。
不要照搬本机 `TORCH_CUDA_ARCH_LIST=8.9`。在作业脚本中激活环境后，可以设置：

```bash
# 换成管理员提供的节点本地 scratch 路径；按 GPU 类型/软件版本区分缓存。
export HOTPP_CACHE_ROOT=/path/to/scratch/hotpp-cu128
export TORCHINDUCTOR_CACHE_DIR="$HOTPP_CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$HOTPP_CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$HOTPP_CACHE_ROOT/cuda"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH"
export TORCHINDUCTOR_COMPILE_THREADS=2
```

在分配到 GPU 的计算节点上检查（首次运行包含编译时间）：

```bash
python -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
HOTPP_TEST_CUDA=1 python -m pytest -q \
  unittests/test_training_acceleration.py unittests/test_long_range_inference.py
```

这些测试覆盖短程和 PME/Ewald 的训练参数梯度、推理能量/力/virial、
动态网格及缓存失效。更换 PyTorch/Triton 版本需要重新验证。
当前筛选集专用训练脚本按单 GPU 验证；安装完成不意味着已支持其多卡训练。

## 集群计算节点不能联网时

如果登录节点联网且与计算节点共享兼容的软件环境和文件系统，先在登录节点
完成上述安装，再在计算节点激活同一虚拟环境。运行时编译不需要联网下载模型。
如果整个集群都离线，需在匹配 Linux 架构和 Python 版本的联网机器准备
全部 wheel、Python 和源码；Windows wheel 不能用于 Linux。传入 wheelhouse 后：

```bash
uv pip install --python .venv/bin/python --no-index \
  --find-links /path/to/wheelhouse -r requirements.txt -e .
```

wheelhouse 还应包含 setuptools/wheel 构建依赖及全部间接依赖。

## 参考

- [uv 的 PyTorch 安装与后端选择](https://docs.astral.sh/uv/guides/integration/pytorch/)
- [PyTorch 官方版本安装命令](https://pytorch.org/get-started/previous-versions/)
- [CUDA 12.8 驱动版本说明](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/)
