# af3_dep

在 Linux 的 NVIDIA V100 上部署 AlphaFold 3，使用自己的序列、MSA 和模型参数完成结构预测。项目固定 AF3 **v3.0.3**，提供原生安装脚本和通用 JSON 运行入口。随仓附带一个可以直接运行的 **人 GLP‑1(7–37) 与 GLP‑1R** 示例，受体的比对文件也已准备好。

## 首次安装

准备一台 Linux x86_64 GPU 节点，安装能识别 V100 的 NVIDIA 驱动、Conda、GCC/G++ 10 或更新版本、Git、Make、zlib 开发文件、curl、tar 和 gzip。安装阶段需要联网访问 Conda、PyPI、GitHub、GitLab 和 wwPDB。官方建议至少 64 GB 主存。以下命令均从本仓库根目录运行。

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
gcc --version
g++ --version
conda --version
bash scripts/install.sh
```

脚本将 AF3 源码、构建依赖和独立 Python 环境放入 `~/.local/share/af3_dep/`，默认使用 AF3 自带的 `uv.lock`。如果节点提供多套编译器，可先设置 `AF3_CC` 和 `AF3_CXX` 为配套的可执行文件路径。共享集群上请在已分配的 GPU 节点完成最终检查。[环境、空间与排错](docs/environment.md)

**模型参数由每位使用者按 DeepMind 的授权流程取得。** 把获准使用的 `af3.bin.zst` 放到私有目录 `~/alphafold3_models/`，或用 `AF3_MODEL_DIR` 指向已有目录。此仓库只提供部署工具和示例输入。[官方申请与使用条款](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md#obtaining-model-parameters)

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
