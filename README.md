# af3_dep

在 Linux 上原生部署 **AlphaFold 3 v3.0.3**，用 NVIDIA GPU 运行自己的 AF3 JSON。安装脚本共用一套锁定的依赖，启动脚本根据作业实际选择的 GPU 配置推理。随仓的人 GLP‑1(7–37) 与 GLP‑1R 示例包含受体 MSA，可从安装一直走到结构验收。

上游正式支持的单卡配置为 A100 80 GB 和 H100 80 GB。本仓库在 V100 32 GB 完成了示例预测；其他架构的本仓库验证范围见[环境与验收记录](docs/environment.md)。[官方硬件说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#accelerator-hardware-requirements)

## 选择安装方式

- **服务器支持 GPU 容器**：可直接按官方 v3.0.3 指南构建镜像并运行预测。使用 Docker 的用户可从安装指南开始；集群提供 Singularity 的用户可直接看对应章节。V100 用户还需在启动容器时传入下文两项参数。[官方 Docker 安装与运行指南](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md) · [官方 Singularity 步骤](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md#running-using-singularity-instead-of-docker)
- **服务器限制容器，或需要原生 Python 环境**：按下一节安装。已有匹配的 AF3 环境和权重时，可直接设置路径并运行示例。

## 原生安装

准备一台 Linux x86_64 GPU 节点，使用与 CUDA 12 运行环境兼容的 NVIDIA 驱动，备好 Conda、GCC/G++ 10 或更新版本、Git、Make、zlib 开发文件、curl、tar 和 gzip。安装阶段需要联网访问 Conda、PyPI、GitHub、GitLab 和 wwPDB。官方建议至少 64 GB 主存。以下命令均从本仓库根目录运行。[官方安装前提](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
gcc --version
g++ --version
conda --version
bash scripts/install.sh
```

脚本将 AF3 源码、构建依赖和独立 Python 环境放入 `~/.local/share/af3_dep/`，默认使用 AF3 自带的 `uv.lock`。如果节点提供多套编译器，可先设置 `AF3_CC` 和 `AF3_CXX` 为配套的可执行文件路径。共享集群上请在已分配的 GPU 节点完成最终检查。[环境、空间与排错](docs/environment.md)

**模型参数由每位使用者按 DeepMind 的授权流程取得。** 把获准使用的 `af3.bin.zst` 放到私有目录 `~/alphafold3_models/`，或用 `AF3_MODEL_DIR` 指向已有目录。此仓库只提供部署工具和示例输入。[官方申请与使用条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md#obtaining-model-parameters)

## 按 GPU 选择参数

`run.sh` 读取 JAX 可见设备列表，默认使用其中第 0 张卡。集群已设置 `CUDA_VISIBLE_DEVICES` 时，保留调度器的设置。单个作业内有多张可见卡时，可用 `AF3_GPU_DEVICE=1` 选择其中第 2 张。启动日志会打印型号、计算能力（CC）、attention 后端、XLA 参数和显存设置。

| 实际选中的 GPU | 脚本自动设置 | 上游依据 |
| --- | --- | --- |
| CC ≥ 8.0，如 A100、H100 | 默认 `--flash_attention_implementation=triton`。设置 `--xla_gpu_enable_triton_gemm=false` 规避编译时间过长；这项开关作用于矩阵乘法，Triton attention 仍可使用。 | [编译时间规避参数](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#compilation-time-workaround-with-xla-flags) |
| CC 7.x，如 V100 | 使用 `--flash_attention_implementation=xla` 走 XLA attention，并在 `XLA_FLAGS` 中加入 `--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`，规避该架构的已知数值问题。 | [V100 说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#nvidia-v100) · [7.x 的 XLA 设置](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#cuda-capability-7x-gpus) · [attention 后端定义](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/run_alphafold.py#L329-L339) · [AF3 启动时的强制检查](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/run_alphafold.py#L901-L927) |
| CC 6.x | 选择 `xla`。6.0 是此版本 AF3 的源码下限；仍需在具体 GPU 上验证驱动、依赖和推理结果。 | [上游其他硬件记录](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#other-hardware-configurations) |

### V100 的两个参数在哪里设置？

使用本仓库的 `bash scripts/run.sh` 时，[GPU 启动脚本](scripts/gpu_run.py) 会识别 7.x 设备并自动设置两项，按原样使用 `job.json` 即可。直接运行官方 AF3 时，把它们放在启动命令中：

| 设置 | 谁读取、起什么作用 | 在哪里写 |
| --- | --- | --- |
| `--flash_attention_implementation=xla` | AF3 读取这个命令行参数，选择 V100 支持的 XLA attention 实现。 | 接在 `python run_alphafold.py` 后面，与 `--json_path` 等参数同级。 |
| `--xla_disable_hlo_passes=custom-kernel-fusion-rewriter` | XLA 编译器通过环境变量 `XLA_FLAGS` 读取它，跳过一个 GPU 内核融合优化步骤，规避 7.x 设备的已知数值问题。 | 原生运行时，在启动 Python 前将该选项加入 `XLA_FLAGS`。用 Docker 时，在 `docker run` 的镜像名**之前**加 `-e XLA_FLAGS=--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`；如有其他必需的 XLA 选项，将它们一并放入同一变量。 |

**复现 V100 32 GB 示例**时，下面这条命令显式启用实测的统一内存配置。两项 7.x 兼容参数由脚本自动加入。显存充足的作业可以直接用下一节的通用命令。

```bash
TF_FORCE_UNIFIED_MEMORY=true XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=2.0 \
  bash scripts/run.sh examples/glp1_glp1r/job.json results/v100-01
python3 examples/glp1_glp1r/verify.py results/v100-01/glp1_glp1r
```

默认使用 GPU 显存，预分配比例为 `0.95`，适合独占卡。统一内存允许显存紧张时借用主存，发生换页会拖慢推理。上游统一内存示例比例为 `3.2`，本仓库的 V100 示例使用 `2.0`。这些比例描述内存预算，卡的物理显存容量固定。[官方显存设置](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#gpu-memory) · [统一内存说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/performance.md#unified-memory)

## 跑通第一个复合物

```bash
python3 examples/glp1_glp1r/verify.py
bash scripts/run.sh examples/glp1_glp1r/job.json results/example-01
python3 examples/glp1_glp1r/verify.py results/example-01/glp1_glp1r
```

A 链是人 GLP‑1R 成熟受体 24–463（440 aa），B 链是天然 GLP‑1(7–37) 游离酸（31 aa）。A 链使用随附的 7,479 条序列 A3M；B 链使用空 MSA，两条链均无模板。该例使用 seed 1 和一个扩散样本。验证程序会读取 AF3 输出，检查实际使用的受体 MSA、两条链的序列、采样设置、结构 CIF 和排名。重复试跑时换一个新的输出目录。

| 成功后看哪里 | 内容 |
| --- | --- |
| `results/example-01/glp1_glp1r/seed-1_sample-0/` | 此次采样的结构 CIF 和置信度文件 |
| `results/example-01/glp1_glp1r/glp1_glp1r_ranking_scores.csv` | 每个 seed/sample 的排序分数 |
| `results/example-01/glp1_glp1r/glp1_glp1r_data.json` | 实际进入推理的输入，可检查 MSA 或复用 |

示例 A3M 来自 2026-07-17 通过 ColabFold 公共 MSA 服务对 P43220 24–463 的搜索。受体序列出处为 [UniProt P43220](https://www.uniprot.org/uniprotkb/P43220/entry)，肽序列来自[人胰高血糖素原 P01275](https://www.uniprot.org/uniprotkb/P01275/entry)。坐标的科学解释还需结合置信度和实验信息。

## 换成自己的任务

准备符合 AF3 格式的 `job.json`，为各链选择 MSA/模板策略。运行脚本按传入文件工作，无任何固定受体、配体或链名。只要输入本身符合 AF3 的规则，也可使用上游支持的核酸、配体和修饰。`*Path` 相对该 JSON 所在目录解析。种子由 JSON 的 `modelSeeds` 指定，每个种子的样本数由 `AF3_SAMPLES` 控制，脚本默认 1。

```bash
bash scripts/run.sh work/my_job/job.json results/my-job-01
# 需要每个 seed 五个样本时
AF3_SAMPLES=5 bash scripts/run.sh work/my_job/job.json results/my-job-05
```

有现成 A3M 可以直接推理；从序列开始的用户可选 ColabFold 外部搜索或完整的本地 AF3 数据管线。[怎样获取和使用自己的 MSA](docs/msa.md) · [官方 JSON 输入规范](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/input.md)

## 许可与来源

本仓库原创部署脚本和说明采用 [MIT 许可](LICENSE)。AF3 源码、模型权重、模型输出以及第三方数据分别适用上游条款。示例 A3M 含第三方序列比对记录，随文件保留原始序列标识。复用或再分发相关材料时请同时查看其来源条款。[AF3 源码许可](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/LICENSE) · [权重条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/WEIGHTS_TERMS_OF_USE.md) · [输出条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/OUTPUT_TERMS_OF_USE.md) · [UniProt 使用条款](https://www.uniprot.org/help/license)
