# 安装环境与复现

| 项目 | 参考运行环境 |
| --- | --- |
| 系统及 GPU | Ubuntu 20.04.6、x86_64、Tesla V100-SXM2 32 GB，计算能力 7.0 |
| 驱动 | 570.195.03（参考机实测版本） |
| Python / AF3 | 3.12.13 / 3.0.3，源码提交 `7b197fe859790fc3e04d03ea70dd0b9ba48881c9` |
| GPU 软件包 | JAX、jaxlib、jax-cuda12-plugin 均为 0.9.1；nvidia-cudnn-cu12 为 9.17.1.4 |
| 编译与安装 | GCC/G++ ≥10、Conda、uv 0.9.24；AF3 依赖由其发行源码中的 `uv.lock` 冻结 |

**2026-12-07 验收记录。** 在上述 V100 的现有 AF3 原生环境中，使用本仓库 `scripts/run.sh` 和随附输入重新完成一次推理；官方输出记录 471 tokens、512 档、特征化 16.56 秒、模型推理 78.00 秒。`verify.py` 核验了实际 MSA、单样本排名和坐标文件，返回码为 0。两项耗时不含进程启动时间，且该机已有编译缓存。安装脚本通过 Bash 语法检查；本次未在全新系统从零编译，也未运行全量本地数据库搜索。

原生安装默认使用登录用户的目录。`AF3_HOME` 选择安装根路径；`AF3_SOURCE_DIR`、`AF3_NATIVE_ENV`、`AF3_MODEL_DIR` 和 `AF3_CACHE_DIR` 分别覆盖源码、Python 环境、权重和编译缓存。已有 AF3 3.0.3 环境的管理员可直接设置后三类路径及源码位置，跳到 README 的示例。`CUDA_VISIBLE_DEVICES` 由调度器或用户选择；运行脚本使用第一个可见 GPU。

**普通联网安装**会取得标准 CCD 并记录解压文件的 SHA-256 于 `$AF3_HOME/ccd.sha256`，复装时校验。标准 CCD 用于生成 AF3 内部数据；用户自己的化学组分才需要在任务 JSON 中提供 userCCD。wwPDB 持续更新，首次下载日期可能改变 CCD 内容。需要与参考机严格一致时，安装前准备以下两个变量。

```bash
export AF3_CCD_GZ=/path/to/verified/components.cif.gz
export AF3_CCD_SHA256=7d27a429c6f2c1d45c34f72f087bfbdcb0e3233dc37bb39cb9b94a44e1004d31
bash scripts/install.sh
```

这里的散列对应**解压后的 CIF**。受管理的安装可将验证过的构建依赖缓存配置为 `AF3_BUILD_DEPS_DIR`。只迁移这个缓存仍需 Conda 和 Python 包源。预留空间时须计入 C++ 编译临时文件、Python GPU 库、权重与各作业输出；本地完整序列数据库另需约 630 GB。

**V100 配置。** 启动脚本使用 `--flash_attention_implementation=xla` 和 `XLA_FLAGS=--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`，保留官方默认编译分桶。默认启用统一内存，设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`、`TF_FORCE_UNIFIED_MEMORY=true` 和 `XLA_CLIENT_MEM_FRACTION=2.0`。最后一项是统一内存预算配置，并不会将物理显存翻倍。16 GB V100 的容量和长输入吞吐量需要单独验证。首次运行可能产生编译开销，建议把 `AF3_CACHE_DIR` 置于可持久写入的磁盘。[官方 V100 说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md)

**定位问题**

- `nvidia-smi` 能看到卡而安装末尾的 JAX GPU 检查失败：在同一计算节点用 `"$AF3_NATIVE_ENV/bin/python" -c "import jax; print(jax.devices('gpu'))"` 定位驱动或 CUDA 插件问题；使用默认路径时将变量换为 `~/.local/share/af3_dep/venv`。
- 编译器版本过低：加载集群的 GCC 模块或安装成对的新版 GCC/G++，再设置 `AF3_CC`、`AF3_CXX`。编译时内存不足可设置 `CMAKE_BUILD_PARALLEL_LEVEL=2`。
- A3M 找不到：以 JSON 所在目录检查其中的相对路径，确保没有复制指向其他机器的符号链接。
- 模型文件找不到：检查 `AF3_MODEL_DIR` 直接包含 AF3 可识别的权重文件，当前账号可以读取。
- 如需通过 Docker 运行或自己搭建完整 HMMER 环境，请参考锁定版本的[官方安装步骤](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)和[官方 Dockerfile](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docker/Dockerfile)。
