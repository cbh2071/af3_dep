#!/usr/bin/env bash
# Source from the installation and run entry points.
AF3_HOME="${AF3_HOME:-$HOME/.local/share/af3_dep}"
AF3_SOURCE_DIR="${AF3_SOURCE_DIR:-$AF3_HOME/src/alphafold3-v3.0.3}"
AF3_NATIVE_ENV="${AF3_NATIVE_ENV:-$AF3_HOME/venv}"
AF3_PYTHON_BIN="$AF3_NATIVE_ENV/bin/python"
AF3_MODEL_DIR="${AF3_MODEL_DIR:-$HOME/alphafold3_models}"
AF3_CACHE_DIR="${AF3_CACHE_DIR:-$HOME/.cache/af3_dep/jax-v3.0.3}"
