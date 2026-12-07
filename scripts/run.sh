#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/run.sh INPUT.json OUTPUT_DIRECTORY" >&2
  exit 2
fi
[[ -r "$1" && -r "$AF3_SOURCE_DIR/run_alphafold.py" && -x "$AF3_PYTHON_BIN" ]] || {
  echo "Check the input path, AF3_SOURCE_DIR and AF3_NATIVE_ENV." >&2; exit 2;
}
[[ -d "$AF3_MODEL_DIR" ]] || { echo "Set AF3_MODEL_DIR to your model directory." >&2; exit 2; }
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_disable_hlo_passes=custom-kernel-fusion-rewriter"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export TF_FORCE_UNIFIED_MEMORY="${TF_FORCE_UNIFIED_MEMORY:-true}"
export XLA_CLIENT_MEM_FRACTION="${XLA_CLIENT_MEM_FRACTION:-2.0}"
args=(--run_data_pipeline=false)
if [[ "${AF3_SEARCH:-0}" == 1 ]]; then
  : "${AF3_DB_DIR:?Set AF3_DB_DIR to the AF3 genetic database directory.}"
  [[ -d "$AF3_DB_DIR" ]] || { echo "Missing AF3_DB_DIR" >&2; exit 2; }
  args=(--run_data_pipeline=true "--db_dir=$AF3_DB_DIR")
fi
exec "$AF3_PYTHON_BIN" "$AF3_SOURCE_DIR/run_alphafold.py" \
  "--json_path=$1" "--output_dir=$2" "--model_dir=$AF3_MODEL_DIR" \
  "${args[@]}" --run_inference=true --flash_attention_implementation=xla \
  "--num_diffusion_samples=${AF3_SAMPLES:-1}" "--jax_compilation_cache_dir=$AF3_CACHE_DIR"
