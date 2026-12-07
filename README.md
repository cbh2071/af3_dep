# AlphaFold 3 中文部署指南

在 Linux 上用 NVIDIA GPU 跑通官方 **AlphaFold 3 v3.0.3**。服务器能运行 GPU Docker，可以直接用官方镜像构建配方；集群限制容器，可以用本仓库的 `scripts/install.sh` 安装到个人目录。两种方式都直接运行官方 `run_alphafold.py`。

下文用人 **GLP-1 与 GLP-1R** 演示如何准备输入、运行一次预测并查看结构。示例已附受体 MSA，在一张 V100 32 GB 上跑通过，不需要下载序列数据库。

| 你想做什么 | 中文指南 |
| --- | --- |
| 在另一台服务器复现，设置 V100 参数，排查 JAX 或显存问题 | [安装环境、V100 复现与排错](docs/environment.md) |
| 给自己的蛋白找 MSA，把 A3M 接入 AF3，或在本地搜库 | [从蛋白序列到 MSA 和任务 JSON](docs/msa.md) |

## 开始前

在分配到 GPU 的 Linux 节点运行以下命令。后文命令使用 Bash，工作目录均为本仓库根目录。

```bash
git clone https://github.com/cbh2071/af3_dep.git
cd af3_dep
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
```

**准备权重。** 通过 DeepMind 的申请表获取授权，按获批邮件下载权重，将 `af3.bin.zst` 放进 `~/alphafold3_models/`。已有权重可将下面的 `MODEL_DIR` 指向实际目录。建议机器至少有 64 GB 主存。[权重申请表](https://forms.gle/svvpY4u2jsHEwWYS6) · [官方安装说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)

```bash
MODEL_DIR="$HOME/alphafold3_models"
OUT="$PWD/results/example-01"
mkdir -p "$OUT"
```

**看懂示例输入。** [job.json](examples/glp1_glp1r/job.json) 的 A 链是人 GLP-1R 24–463（440 个残基）。其中 `"unpairedMsaPath": "receptor.a3m"` 让 AF3 从 **JSON 所在目录**读取 [receptor.a3m](examples/glp1_glp1r/receptor.a3m) 的 7,479 条比对序列。B 链是 GLP-1(7–37) 游离酸（31 个残基），本例给它空 MSA，两条链都不使用模板。`modelSeeds: [1]` 和下文的 `--num_diffusion_samples=1` 合起来产生一个结构。选择下面一种安装方式即可。

## 路线一：官方 Docker

适用于已安装 Docker、NVIDIA 驱动和 NVIDIA Container Toolkit 的服务器。先验证容器能看到 GPU，再用官方源码构建镜像。构建只需做一次。

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
git clone --branch v3.0.3 --depth 1 https://github.com/google-deepmind/alphafold3.git "$HOME/alphafold3-v3.0.3"
docker build -t alphafold3:v3.0.3 -f "$HOME/alphafold3-v3.0.3/docker/Dockerfile" "$HOME/alphafold3-v3.0.3"
```

在 A100/H100 上可直接运行下面的命令。将**整个示例目录**挂载为 `/input`，容器内的 `job.json` 和 A3M 就在一起。镜像内安装好的 Python 环境直接运行 AF3。

```bash
docker run --rm --gpus all \
  -v "$PWD/examples/glp1_glp1r:/input:ro" -v "$MODEL_DIR:/models:ro" -v "$OUT:/output" \
  alphafold3:v3.0.3 python run_alphafold.py \
  --json_path=/input/job.json --model_dir=/models --output_dir=/output \
  --run_data_pipeline=false --num_diffusion_samples=1
```

**V100 用 Docker** 时，在上面命令的镜像名前加 `-e XLA_FLAGS=--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`，在 `--num_diffusion_samples=1` 后面加 `--flash_attention_implementation=xla`。如需复现实测的统一内存设置，也在镜像名前加 `-e XLA_PYTHON_CLIENT_PREALLOCATE=false -e TF_FORCE_UNIFIED_MEMORY=true -e XLA_CLIENT_MEM_FRACTION=2.0`。已有 Singularity 的集群可用 `--nv` 暴露 GPU，并绑定相同的输入、权重和输出目录。[官方 Dockerfile](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docker/Dockerfile) · [Singularity 步骤](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md#running-using-singularity-instead-of-docker)

## 路线二：原生安装

准备 Linux x86_64、兼容 CUDA 12 的 NVIDIA 驱动、Conda、GCC/G++ 10 或更新版本、Make、zlib 开发文件、Git、curl、tar 和 gzip。安装时需要联网。集群有多套编译器时，可先用 `AF3_CC`、`AF3_CXX` 指定配套的 GCC 和 G++ 路径。

```bash
bash scripts/install.sh
```

脚本获取固定版本的官方源码，用上游 `uv.lock` 安装 Python 依赖，生成标准化学组分数据（CCD），最后列出 JAX 可见的 GPU，并打印 Python 和 AF3 入口的完整路径。默认安装在 `~/.local/share/af3_dep/`。已有 v3.0.3 环境可跳过安装，直接把下列 `PYTHON` 和 `AF3` 指向现有路径。后续在同一个 Bash 会话运行。

```bash
AF3_HOME="${AF3_HOME:-$HOME/.local/share/af3_dep}"
PYTHON="${AF3_NATIVE_ENV:-$AF3_HOME/venv}/bin/python"
AF3="${AF3_SOURCE_DIR:-$AF3_HOME/src/alphafold3-v3.0.3}/run_alphafold.py"
JOB="$PWD/examples/glp1_glp1r/job.json"
CACHE="$HOME/.cache/af3_dep/jax-v3.0.3"
"$PYTHON" -c "import jax; print(jax.local_devices(backend='gpu'))"
```

**A100 / H100。** 沿用上游默认的 Triton attention，并按官方 Dockerfile 设置 XLA 编译选项。AF3 默认使用第一个可见 GPU；集群作业应保留调度器设置的 `CUDA_VISIBLE_DEVICES`。

```bash
XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" \
  "$PYTHON" "$AF3" --json_path="$JOB" --model_dir="$MODEL_DIR" --output_dir="$OUT" \
  --run_data_pipeline=false --num_diffusion_samples=1 --jax_compilation_cache_dir="$CACHE"
```

**V100 32 GB。** 在参考机上使用下面这组参数。注意两项兼容参数的位置：`XLA_FLAGS` 放在 Python **前面**，让 XLA 编译器跳过在 7.x GPU 上有已知数值问题的优化步骤。`--flash_attention_implementation=xla` 放在脚本名**后面**，让 AF3 选用 V100 支持的 attention 实现。两项都在启动时设置，任务 JSON 保持原样。[官方 V100 记录](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#nvidia-v100) · [7.x 编译参数](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#cuda-capability-7x-gpus) · [AF3 源码检查](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/run_alphafold.py#L901-L927)

```bash
XLA_FLAGS="--xla_disable_hlo_passes=custom-kernel-fusion-rewriter" \
  XLA_PYTHON_CLIENT_PREALLOCATE=false TF_FORCE_UNIFIED_MEMORY=true XLA_CLIENT_MEM_FRACTION=2.0 \
  "$PYTHON" "$AF3" --json_path="$JOB" --model_dir="$MODEL_DIR" --output_dir="$OUT" \
  --flash_attention_implementation=xla --run_data_pipeline=false \
  --num_diffusion_samples=1 --jax_compilation_cache_dir="$CACHE"
```

第二行是**可选的统一内存设置**。它允许显存紧张时使用主存，换页会降低速度。`2.0` 是这台 32 GB 卡使用的预算比例。首次预测还要编译，后续兼容作业可复用 `CACHE` 中的编译结果。[官方显存与统一内存说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#unified-memory)

## 查看预测结果

预测结束后，打开日志中打印的输出目录。本例的结构 CIF 位于 `glp1_glp1r/seed-1_sample-0/`。需要查看受体实际使用的 MSA 时，打开同一作业的 `glp1_glp1r_data.json`，查看 A 链的 `unpairedMsa` 字段。

| V100 原生实测 | 记录 |
| --- | --- |
| 环境 | Ubuntu 20.04.6、V100-SXM2 32 GB（计算能力 7.0）、驱动 570.195.03、Python 3.12.13、JAX/jaxlib 0.9.1、cuDNN 9.17.1.4 |
| 2026-12-07 的示例结果 | 471 tokens，编译档位 512。已有编译缓存时，特征化 15.21 秒，模型推理 76.34 秒，排名分数 `0.9542274149613011`。 |
| 验证范围 | 示例在已有原生环境完成推理和输出核验。干净节点从零安装、Docker 路线、A100/H100 和完整本地搜库均待本仓库实机验证。 |

**复现时常见的问题。** `nvidia-smi` 能看到卡，JAX 却报找不到 GPU 时，先确认使用了安装脚本打印的 Python，并在已分配 GPU 的计算节点运行。编译阶段主存不足，可用 `CMAKE_BUILD_PARALLEL_LEVEL=2 bash scripts/install.sh` 降低并发。若还需要复现参考机的 CCD，请在安装前设置 `AF3_CCD_GZ` 指向已保存的 `components.cif.gz`，并将 `AF3_CCD_SHA256` 设为解压后 CIF 的散列 `7d27a429c6f2c1d45c34f72f087bfbdcb0e3233dc37bb39cb9b94a44e1004d31`。普通安装会下载当时的 CCD，并将散列记入 `$AF3_HOME/ccd.sha256`。

## 换自己的序列或 MSA

- **手头有 A3M**：复制示例的 `job.json` 到任务目录，修改 `name`、每条链的 `sequence` 和 `modelSeeds`。在对应蛋白链填写 `"unpairedMsaPath": "my_protein.a3m"`，把 A3M 放在 JSON 旁边，首条查询序列要与该链序列一致。已有 `"unpairedMsa": ""` 时用路径字段替换它。多链可逐链提供比对，有配对信息可另用 `pairedMsaPath`。随后把原生命令中的 `JOB` 或 Docker 的 `/input` 挂载改到新任务，并使用新的输出目录。
- **只有蛋白序列，希望先取得 A3M**：在装有 ColabFold 的独立环境中，把单条蛋白写入 `query.fasta`，执行 `colabfold_batch query.fasta msa_out --msa-only`。从 `msa_out` 中取该蛋白的 `.a3m`，按上一条接入 AF3。公共搜索服务会接收查询序列。[ColabFold 说明](https://github.com/sokrypton/ColabFold)
- **由 AF3 在本地搜库**：准备一份只含目标链 `id` 和 `sequence` 的新蛋白任务，省略该链的 MSA 和模板字段；显式空字符串或 `templates: []` 会跳过对应搜索。运行官方源码根目录的 `bash fetch_databases.sh /data/af3_databases` 下载数据库（约 252 GB，展开约 630 GB）。把推理命令的 `--run_data_pipeline=false` 换成 `--run_data_pipeline=true --db_dir=/data/af3_databases`。Docker 还需在镜像名前加 `-v /data/af3_databases:/data/af3_databases:ro`；原生环境则需另在 `PATH` 准备兼容的 `jackhmmer`、`nhmmer`、`hmmalign`、`hmmsearch` 和 `hmmbuild`。输出的 `*_data.json` 可作为下一次直接推理的输入。[官方数据库说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md#obtaining-genetic-databases) · [JSON 输入规范](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/input.md)

## 来源与许可

示例 A 链来自人 GLP-1R，B 链来自人胰高血糖素原。受体 A3M 为 2026-07-17 用 ColabFold 公共服务搜索 P43220 的 24–463 位所得，保留了比对记录的原始标识。[GLP-1R / P43220](https://www.uniprot.org/uniprotkb/P43220/entry) · [胰高血糖素原 / P01275](https://www.uniprot.org/uniprotkb/P01275/entry) · [UniProt 条款](https://www.uniprot.org/help/license)

部署脚本与中文说明采用本仓库的 MIT 许可。AlphaFold 3 源码、模型权重和输出分别遵循上游条款。[本仓库许可](LICENSE) · [AF3 源码许可](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/LICENSE) · [权重条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/WEIGHTS_TERMS_OF_USE.md) · [输出条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/OUTPUT_TERMS_OF_USE.md)
