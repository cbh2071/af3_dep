# 安装环境与复现

下表记录 GLP‑1 / GLP‑1R 示例实际使用的环境，方便在另一台机器上逐项对照。首次部署可先按 [README](../README.md) 选择 Docker 或原生安装，再用对应 GPU 的命令运行官方 `run_alphafold.py`。

| 项目 | V100 实测环境 |
| --- | --- |
| 系统及 GPU | Ubuntu 20.04.6、x86_64、Tesla V100-SXM2 32 GB，计算能力 7.0 |
| 驱动 | 570.195.03（参考机实测版本） |
| Python / AF3 | 3.12.13 / 3.0.3，源码提交 `7b197fe859790fc3e04d03ea70dd0b9ba48881c9` |
| GPU 软件包 | JAX、jaxlib、jax-cuda12-plugin 均为 0.9.1；nvidia-cudnn-cu12 为 9.17.1.4 |
| 编译与安装 | GCC/G++ ≥10、Conda、uv 0.9.24；AF3 依赖由其发行源码中的 `uv.lock` 冻结 |

**2026-12-07 实测记录。** 在上述已有原生环境中，示例使用真实受体 MSA、seed 1 和一个扩散样本。471 个 tokens 填充到 512 档，特征化 15.21 秒，模型推理 76.34 秒，排名分数为 `0.9542274149613011`。该机已有编译缓存，计时不含进程启动。干净系统安装、Docker、A100/H100 和全量本地数据库搜索仍待本仓库实机验证。

## 安装路径与 CCD

原生安装默认位于 `~/.local/share/af3_dep/`。安装前可以设置 `AF3_HOME` 更换根目录，或用 `AF3_SOURCE_DIR`、`AF3_NATIVE_ENV` 分别指定源码和 Python 环境的位置。安装结束时会打印 Python、AF3 入口和 JAX 可见 GPU。复用已有环境时，将 README 中的 `PYTHON` 和 `AF3` 设置成相应文件的完整路径；权重目录 `MODEL_DIR`、缓存目录 `CACHE` 分别传给 `--model_dir` 和 `--jax_compilation_cache_dir`。

**普通联网安装**会取得标准 CCD 并记录解压文件的 SHA-256 于 `$AF3_HOME/ccd.sha256`，复装时校验。标准 CCD 用于生成 AF3 内部数据；用户自己的化学组分才需要在任务 JSON 中提供 userCCD。wwPDB 持续更新，首次下载日期可能改变 CCD 内容。需要与参考机严格一致时，安装前准备以下两个变量。

```bash
export AF3_CCD_GZ=/path/to/verified/components.cif.gz
export AF3_CCD_SHA256=7d27a429c6f2c1d45c34f72f087bfbdcb0e3233dc37bb39cb9b94a44e1004d31
bash scripts/install.sh
```

这里的散列对应**解压后的 CIF**。受管理的安装可将验证过的构建依赖缓存配置为 `AF3_BUILD_DEPS_DIR`。只迁移这个缓存仍需 Conda 和 Python 包源。预留空间时须计入 C++ 编译临时文件、Python GPU 库、权重与各作业输出；本地完整序列数据库另需约 630 GB。

## 推理设置

| 环境变量 | 默认行为与用途 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | 由作业调度器或用户指定可见 GPU。AF3 命令行参数 `--gpu_device=0` 选择其中第一张。 |
| `XLA_FLAGS` | V100 的计算能力是 7.0。启动 Python 前设置 `XLA_FLAGS=--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`，规避 7.x GPU 的已知数值问题。同时在 `run_alphafold.py` **后面**加 `--flash_attention_implementation=xla` 选择 attention 后端。 |
| `TF_FORCE_UNIFIED_MEMORY` | 设为 `true` 允许在显存紧张时借用主存；发生换页时推理会变慢。这是容量选择，可与上面的两项兼容设置分别调整。 |
| `XLA_PYTHON_CLIENT_PREALLOCATE`、`XLA_CLIENT_MEM_FRACTION` | 官方 A100/H100 80 GB 容器使用 `true`、`0.95`；上游统一内存示例使用 `false`、`3.2`。本仓库 V100 32 GB 的实测值是 `false`、`2.0`。 |

首次运行可能需要编译。把 `--jax_compilation_cache_dir` 指向可持久写入的目录，可供后续兼容作业复用。示例沿用 AF3 默认的 token 分桶。V100 16 GB 的容量和长输入耗时需要单独验证。[官方 V100 记录](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#nvidia-v100) · [官方编译缓存说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#jax-persistent-compilation-cache)

**定位问题**

- `nvidia-smi` 能看到卡而安装末尾的 JAX GPU 检查失败：在同一计算节点用 `"$AF3_NATIVE_ENV/bin/python" -c "import jax; print(jax.devices('gpu'))"` 定位驱动或 CUDA 插件问题；使用默认路径时将变量换为 `~/.local/share/af3_dep/venv`。
- 编译器版本过低：加载集群的 GCC 模块或安装成对的新版 GCC/G++，再设置 `AF3_CC`、`AF3_CXX`。编译时内存不足可设置 `CMAKE_BUILD_PARALLEL_LEVEL=2`。
- A3M 找不到：以 JSON 所在目录检查其中的相对路径，确保没有复制指向其他机器的符号链接。
- 模型文件找不到：检查传给 `--model_dir` 的目录直接包含权重文件，并确认当前账号可以读取。Docker 用户还要核对该目录在容器内的挂载路径。
- 如需通过 Docker 运行或自己搭建完整 HMMER 环境，请参考锁定版本的[官方安装步骤](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)和[官方 Dockerfile](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docker/Dockerfile)。
