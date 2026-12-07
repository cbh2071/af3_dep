# 从自己的序列到 MSA

只有运行 GLP‑1R 示例时才使用仓库内的 `receptor.a3m`。其他蛋白应使用各自序列的比对。截短、标签和插入都影响查询序列；单蛋白 A3M 的第一条序列应与目标链完全相同。

## 外部搜索：单条蛋白

在单独的 ColabFold 环境中将目标蛋白写成 `query.fasta`，运行：

```bash
colabfold_batch query.fasta msa_out --msa-only
find msa_out -type f -name '*.a3m'
```

使用公共 MMseqs2 服务时会向服务发送查询序列。将搜索得到的单链 A3M 命名为 `query.a3m`，与 `query.fasta` 放在同一任务目录。在这个目录执行下列命令，会创建 `job.json` 并检查 A3M 的第一条序列与输入是否一致。已有 A3M 可直接从这一步开始。

```bash
python3 - <<'PY'
import json
from pathlib import Path

def first_record(path):
    lines = Path(path).read_text().splitlines()
    if not lines or not lines[0].startswith(">"):
        raise ValueError(f"Expected FASTA header in {path}")
    end = next((i for i, line in enumerate(lines[1:], 1) if line.startswith(">")), len(lines))
    return "".join(lines[1:end]).strip()

sequence = first_record("query.fasta")
assert sequence and first_record("query.a3m") == sequence, "MSA query differs from FASTA"
chain = {"id": "A", "sequence": sequence, "unpairedMsaPath": "query.a3m",
         "pairedMsa": "", "templates": []}
job = {"name": "my_protein", "dialect": "alphafold3", "version": 3,
       "modelSeeds": [1], "sequences": [{"protein": chain}]}
with open("job.json", "x") as out:
    json.dump(job, out, indent=2)
PY
```

AF3 按 `job.json` 所在目录解析 `unpairedMsaPath`。按 [中文预测步骤](../README.md) 运行时，原生方式把 `JOB` 指向新 JSON 的完整路径，Docker 方式把整个任务目录挂载为 `/input`。两种方式都为本次运行选一个新的输出目录，保留 `--run_data_pipeline=false` 以使用已有比对。完成后可在 `*_data.json` 的目标链下查看 `unpairedMsa`。

这个例子只有一条蛋白。多链可按链分别提供 `unpairedMsaPath`；如需使用配对信息，应准备相应的配对 MSA 或使用 AF3 的本地搜索。`templates: []` 表示无模板。对私有序列可在自己的基础设施上搜索。[ColabFold 使用说明](https://github.com/sokrypton/ColabFold#generating-msas-for-large-scale-structurecomplex-predictions) · [AF3 输入规范](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/input.md)

## 本地搜索：由 AF3 生成 MSA 和模板

管理员准备上游 v3.0.3 配套数据库、HMMER 工具及系统命令 `wget`、`tar`、`zstd`。官方 Dockerfile 给出了带相应补丁的 HMMER 3.4 构建步骤。将 `jackhmmer`、`nhmmer`、`hmmalign`、`hmmsearch`、`hmmbuild` 放入 `PATH`。数据库下载约 252 GB，展开约 630 GB；多台 GPU 节点可共享只读数据库。

```bash
export AF3_DB_DIR=/data/af3_databases
bash "${AF3_SOURCE_DIR:-${AF3_HOME:-$HOME/.local/share/af3_dep}/src/alphafold3-v3.0.3}/fetch_databases.sh" "$AF3_DB_DIR"
```

对需要搜索的蛋白链，在 `job.json` 的 `protein` 对象中只写 `id` 和 `sequence`，省略 `unpairedMsa`、`pairedMsa`、`templates` 以及对应路径字段。显式空 MSA 或空模板表示跳过相应搜索。原生安装用户可在已设置 README 中 `PYTHON` 和 `AF3` 的终端里先独立完成搜库。将下面的 `JOB` 和 `OUT` 改为自己的路径。

```bash
JOB=/path/to/my_job/job.json
OUT=/path/to/results/search-01
"$PYTHON" "$AF3" --json_path="$JOB" --output_dir="$OUT" --db_dir="$AF3_DB_DIR" \
  --run_data_pipeline=true --run_inference=false
```

输出的 `*_data.json` 包含搜索得到的比对和模板。进入 GPU 推理时，把 README 示例命令的 `--json_path` 指向这个文件，使用 `--run_data_pipeline=false` 并指定新的输出目录，即可复用搜索结果。要在 Docker 中搜库，需额外挂载数据库目录，如 `-v /data/af3_databases:/data/af3_databases:ro`，并将容器内路径传给 `--db_dir`。[官方安装与数据库说明](https://github.com/google-deepmind/alphafold3/blob/v3.0.3/docs/installation.md)
