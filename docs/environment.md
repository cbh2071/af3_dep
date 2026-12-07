# 安装环境与复现

下表记录 V100 示例的复现环境。其他 NVIDIA 节点可使用同一套安装入口并按所选 GPU 自动配置后端。

| 项目 | V100 实测环境 |
| --- | --- |
| 系统及 GPU | Ubuntu 20.04.6、x86_64、Tesla V100-SXM2 32 GB，计算能力 7.0 |
| 驱动 | 570.195.03（参考机实测版本） |
| Python / AF3 | 3.12.13 / 3.0.3，源码提交 `7b197fe859790fc3e04d03ea70dd0b9ba48881c9` |
| GPU 软件包 | JAX、jaxlib、jax-cuda12-plugin 均为 0.9.1；nvidia-cudnn-cu12 为 9.17.1.4 |
| 编译与安装 | GCC/G++ ≥10、Conda、uv 0.9.24；AF3 依赖由其发行源码中的 `uv.lock` 冻结 |

**2026-12-07 验收记录。** 使用 README 的 V100 统一内存命令，在上述已有 AF3 环境中运行 GLP‑1 / GLP‑1R 示例。启动器自动识别 CC 7.0。AF3 记录了 471 tokens、512 档、特征化 15.21 秒、模型推理 76.34 秒。该机已有编译缓存，两项耗时均不含进程启动。`verify.py` 核验了运行时受体 MSA、两条链、单样本排名和坐标文件。与此前手工指定兼容参数的运行相比，CIF 只有生成时间发生变化，排名分数均为 `0.9542274149613011`。

`python3 -m unittest discover -s tests -v` 可在无 GPU 的主机上检查选卡逻辑、CC 6.x/7.x/8.x/9.x 的参数、显式覆盖和错误输入。A100/H100 分支已完成这些参数测试，尚待本仓库实机验收。安装脚本已通过 Bash 语法检查，全新系统编译和本地全量数据库搜索尚待实测。

原生安装默认使用登录用户的目录。`AF3_HOME` 选择安装根路径。`AF3_SOURCE_DIR`、`AF3_NATIVE_ENV`、`AF3_MODEL_DIR` 和 `AF3_CACHE_DIR` 分别覆盖源码、Python 环境、权重和编译缓存。已有 AF3 3.0.3 环境的管理员可以设置这些路径，然后运行 README 的示例。安装末尾会通过 JAX 列出可见 GPU 的型号和计算能力。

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
| `AF3_GPU_DEVICE` | 选取 JAX 本地 GPU 列表中的索引，默认 `0`。例如 `CUDA_VISIBLE_DEVICES=3` 时，使用默认索引即可运行在被暴露的那张卡上。 |
| `AF3_ATTENTION` | CC ≥ 8.0 默认 `triton`，可显式选择 `cudnn` 或 `xla`。CC 6.x 和 7.x 使用 `xla`。 |
| `XLA_FLAGS` | 可保留额外参数。7.x 如已自行指定禁用 pass 列表，请将 `custom-kernel-fusion-rewriter` 放在首位，用逗号连接其余 pass，以通过上游的字面量检查。CC ≥ 8.0 如已指定 `--xla_gpu_enable_triton_gemm`，沿用显式值。 |
| `TF_FORCE_UNIFIED_MEMORY` | 默认 `false`。设为 `true` 允许溢出到主存，同时将另外两个显存选项的缺省值切换为下行的统一内存设置。 |
| `XLA_PYTHON_CLIENT_PREALLOCATE`、`XLA_CLIENT_MEM_FRACTION` | 常规模式默认 `true`、`0.95`。统一内存模式默认 `false`、`3.2`。可分别覆盖。复现 V100 参考机时使用 `false`、`2.0`。 |

首次运行可能需要编译。把 `AF3_CACHE_DIR` 放在可持久写入的磁盘，可以在后续兼容作业中复用编译结果。脚本沿用 AF3 默认的 token 分桶。V100 16 GB 的容量和长输入吞吐量需要单独验证。[官方 V100 记录](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#nvidia-v100) · [官方编译缓存说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#jax-persistent-compilation-cache)

**定位问题**

- `nvidia-smi` 能看到卡而安装末尾的 JAX GPU 检查失败：在同一计算节点用 `"$AF3_NATIVE_ENV/bin/python" -c "import jax; print(jax.devices('gpu'))"` 定位驱动或 CUDA 插件问题；使用默认路径时将变量换为 `~/.local/share/af3_dep/venv`。
- 编译器版本过低：加载集群的 GCC 模块或安装成对的新版 GCC/G++，再设置 `AF3_CC`、`AF3_CXX`。编译时内存不足可设置 `CMAKE_BUILD_PARALLEL_LEVEL=2`。
- A3M 找不到：以 JSON 所在目录检查其中的相对路径，确保没有复制指向其他机器的符号链接。
- 模型文件找不到：检查 `AF3_MODEL_DIR` 直接包含 AF3 可识别的权重文件，当前账号可以读取。
- 如需通过 Docker 运行或自己搭建完整 HMMER 环境，请参考锁定版本的[官方安装步骤](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)和[官方 Dockerfile](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docker/Dockerfile)。
