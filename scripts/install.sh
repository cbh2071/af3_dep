#!/usr/bin/env bash
set -euo pipefail

AF3_VERSION="v3.0.3"
AF3_COMMIT="7b197fe859790fc3e04d03ea70dd0b9ba48881c9"
AF3_ARCHIVE_SHA256="728725e0e8af486156f27c9abfee07c9c0b929dd87c1862488874dc5bd0a9ea5"
AF3_HOME="${AF3_HOME:-$HOME/.local/share/af3_dep}"
AF3_SOURCE_DIR="${AF3_SOURCE_DIR:-$AF3_HOME/src/alphafold3-$AF3_VERSION}"
AF3_NATIVE_ENV="${AF3_NATIVE_ENV:-$AF3_HOME/venv}"
AF3_PYTHON_BIN="$AF3_NATIVE_ENV/bin/python"
AF3_PYTHON_ENV="${AF3_PYTHON_ENV:-$AF3_HOME/python312}"
AF3_UV_BIN="${AF3_UV_BIN:-$AF3_PYTHON_ENV/bin/uv}"
AF3_BUILD_DEPS_DIR="${AF3_BUILD_DEPS_DIR:-$AF3_HOME/build-deps}"
AF3_CC="${AF3_CC:-$(command -v gcc || true)}"
AF3_CXX="${AF3_CXX:-$(command -v g++ || true)}"
mkdir -p "$(dirname "$AF3_SOURCE_DIR")" "$AF3_HOME"

command -v conda >/dev/null || {
  echo "conda is required for the native AF3 runtime" >&2
  exit 1
}
command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v tar >/dev/null || { echo "tar is required" >&2; exit 1; }
[[ -x "$AF3_CC" && -x "$AF3_CXX" ]] || {
  echo "GCC/G++ 10 or newer is required (AF3_CC=$AF3_CC, AF3_CXX=$AF3_CXX)" >&2
  exit 1
}
for compiler in "$AF3_CC" "$AF3_CXX"; do
  [[ "$("$compiler" -dumpversion | cut -d. -f1)" -ge 10 ]] || {
    echo "Select GCC and G++ >= 10 with AF3_CC and AF3_CXX." >&2; exit 1;
  }
done

ensure_build_dependency() {
  local name="$1"
  local download_url="$2"
  local commit="$3"
  local expected_sha256="$4"
  local archive="$AF3_BUILD_DEPS_DIR/$name.tar.gz"
  local dependency_dir="$AF3_BUILD_DEPS_DIR/$name"
  local marker="$dependency_dir/.af3_dependency_commit"
  local temporary_dir

  mkdir -p "$AF3_BUILD_DEPS_DIR"
  if [[ -f "$marker" ]] && [[ "$(tr -d '[:space:]' < "$marker")" == "$commit" ]]; then
    return
  fi
  if [[ -e "$dependency_dir" ]]; then
    echo "Unverified AF3 build dependency already exists: $dependency_dir" >&2
    exit 1
  fi
  if [[ ! -f "$archive" ]] || ! echo "$expected_sha256  $archive" | sha256sum --check --status; then
    rm -f "$archive.part"
    curl --fail --location --retry 5 --retry-all-errors \
      "$download_url" \
      --output "$archive.part"
    mv "$archive.part" "$archive"
  fi
  echo "$expected_sha256  $archive" | sha256sum --check
  temporary_dir="$(mktemp -d "$AF3_BUILD_DEPS_DIR/.${name}.XXXXXX")"
  tar -xzf "$archive" --strip-components=1 -C "$temporary_dir"
  printf '%s\n' "$commit" > "$temporary_dir/.af3_dependency_commit"
  mv "$temporary_dir" "$dependency_dir"
}

ensure_ccd_snapshot() {
  local ccd_url="https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
  local expected_cif_sha256="${AF3_CCD_SHA256:-}"
  local resource_dir="$AF3_BUILD_DEPS_DIR/cifpp/rsrc"
  local gzip_path="$resource_dir/components.cif.gz"
  local cif_path="$resource_dir/components.cif"

  local receipt="$AF3_HOME/ccd.sha256"
  if [[ -s "$receipt" && -z "$expected_cif_sha256" ]]; then
    read -r expected_cif_sha256 _ < "$receipt"
  fi
  if [[ -s "$cif_path" && -n "$expected_cif_sha256" ]] && echo "$expected_cif_sha256  $cif_path" | sha256sum --check --status; then
    sha256sum "$cif_path" > "$receipt"
    return
  fi
  if [[ -n "${AF3_CCD_GZ:-}" ]]; then
    gzip_path="$AF3_CCD_GZ"
  elif [[ ! -s "$gzip_path" ]]; then
    rm -f "$gzip_path.part"
    curl --fail --location --retry 10 --retry-all-errors --connect-timeout 30 \
      "$ccd_url" --output "$gzip_path.part"
    gzip -t "$gzip_path.part"
    mv "$gzip_path.part" "$gzip_path"
  fi
  rm -f "$cif_path.part"
  gzip -dc "$gzip_path" > "$cif_path.part"
  [[ -s "$cif_path.part" ]]
  if [[ -n "$expected_cif_sha256" ]]; then
    echo "$expected_cif_sha256  $cif_path.part" | sha256sum --check
  fi
  mv "$cif_path.part" "$cif_path"
  sha256sum "$cif_path" > "$receipt"
}

source_marker="$AF3_SOURCE_DIR/.af3_source_commit"
if [[ -d "$AF3_SOURCE_DIR/.git" ]]; then
  actual_commit="$(git -C "$AF3_SOURCE_DIR" rev-parse HEAD)"
  if [[ "$actual_commit" != "$AF3_COMMIT" ]]; then
    echo "Unexpected AlphaFold 3 source commit: $actual_commit" >&2
    exit 1
  fi
elif [[ -f "$source_marker" ]]; then
  actual_commit="$(tr -d '[:space:]' < "$source_marker")"
  if [[ "$actual_commit" != "$AF3_COMMIT" ]]; then
    echo "Unexpected AlphaFold 3 source marker: $actual_commit" >&2
    exit 1
  fi
else
  if [[ -e "$AF3_SOURCE_DIR" ]]; then
    echo "Unverified AF3 source directory already exists: $AF3_SOURCE_DIR" >&2
    exit 1
  fi
  temporary_dir="$(mktemp -d)"
  trap 'rm -rf "$temporary_dir"' EXIT
  archive="$temporary_dir/alphafold3.tar.gz"
  curl --fail --location --retry 5 --retry-all-errors \
    "https://codeload.github.com/google-deepmind/alphafold3/tar.gz/refs/tags/$AF3_VERSION" \
    --output "$archive"
  echo "$AF3_ARCHIVE_SHA256  $archive" | sha256sum --check
  mkdir -p "$AF3_SOURCE_DIR"
  tar -xzf "$archive" --strip-components=1 -C "$AF3_SOURCE_DIR"
  printf '%s\n' "$AF3_COMMIT" > "$source_marker"
fi

if [[ ! -x "$AF3_PYTHON_ENV/bin/python" ]]; then
  conda create --yes --prefix "$AF3_PYTHON_ENV" python=3.12.13 pip
fi

ensure_build_dependency \
  abseil-cpp \
  https://codeload.github.com/abseil/abseil-cpp/tar.gz/d7aaad83b488fd62bd51c81ecf16cd938532cc0a \
  d7aaad83b488fd62bd51c81ecf16cd938532cc0a \
  3a1f642ea21f45b220a01708d06b46042a3b750f31772b52371d6268f02d5bbc
ensure_build_dependency \
  pybind11 \
  https://codeload.github.com/pybind/pybind11/tar.gz/2e0815278cb899b20870a67ca8205996ef47e70f \
  2e0815278cb899b20870a67ca8205996ef47e70f \
  a50dfa85eda59b4c95180dd06baec89437ee1bc28ba92c5d9d1f853738ddd490
ensure_build_dependency \
  pybind11_abseil \
  https://codeload.github.com/pybind/pybind11_abseil/tar.gz/bddf30141f9fec8e577f515313caec45f559d319 \
  bddf30141f9fec8e577f515313caec45f559d319 \
  a92e5faba0397eb4a6ba79317ab57de7891dc69ca8848cf2326abe28d5179c8f
ensure_build_dependency \
  cifpp \
  https://codeload.github.com/pdb-redo/libcifpp/tar.gz/ac98531a2fc8daf21131faa0c3d73766efa46180 \
  ac98531a2fc8daf21131faa0c3d73766efa46180 \
  5fa208efa5aa7890b2a31ac1743ffb4dfc8bdc2605f590cc4639cc8922b18890
ensure_build_dependency \
  dssp \
  https://codeload.github.com/PDB-REDO/dssp/tar.gz/57560472b4260dc41f457706bc45fc6ef0bc0f10 \
  57560472b4260dc41f457706bc45fc6ef0bc0f10 \
  6cf3068527117e9a613728633a62f489af8890d5c30e7db919183b470e972258
ensure_build_dependency \
  eigen3 \
  https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
  3.4.0 \
  8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
ensure_build_dependency \
  libmcfp \
  https://codeload.github.com/mhekkel/libmcfp/tar.gz/refs/tags/v1.3.1 \
  v1.3.1 \
  28d298940d48610f45ea357c5b34c0d9e8c072cbb5e3582c27ce9a9038c1c400
ensure_build_dependency \
  boost-rx \
  https://codeload.github.com/boostorg/regex/tar.gz/refs/tags/boost-1.83.0 \
  boost-1.83.0 \
  1aa9cbe85e9a0077b20a3da3d1a48dbf2b9564d1c770e0cc5895354aff9f4616
ensure_ccd_snapshot

"$AF3_PYTHON_ENV/bin/python" -m pip install "uv==0.9.24"
if [[ ! -x "$AF3_NATIVE_ENV/bin/python" ]]; then
  "$AF3_UV_BIN" venv --python "$AF3_PYTHON_ENV/bin/python" "$AF3_NATIVE_ENV"
fi

CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_ABSEIL-CPP=$AF3_BUILD_DEPS_DIR/abseil-cpp \
-DBUILD_TESTING=OFF \
-DFETCHCONTENT_SOURCE_DIR_PYBIND11=$AF3_BUILD_DEPS_DIR/pybind11 \
-DFETCHCONTENT_SOURCE_DIR_PYBIND11_ABSEIL=$AF3_BUILD_DEPS_DIR/pybind11_abseil \
-DFETCHCONTENT_SOURCE_DIR_CIFPP=$AF3_BUILD_DEPS_DIR/cifpp \
-DFETCHCONTENT_SOURCE_DIR_DSSP=$AF3_BUILD_DEPS_DIR/dssp \
-DFETCHCONTENT_SOURCE_DIR_MY-EIGEN3=$AF3_BUILD_DEPS_DIR/eigen3 \
-DFETCHCONTENT_SOURCE_DIR_LIBMCFP=$AF3_BUILD_DEPS_DIR/libmcfp \
-DFETCHCONTENT_SOURCE_DIR_BOOST-RX=$AF3_BUILD_DEPS_DIR/boost-rx"

sync_args=(sync --project "$AF3_SOURCE_DIR" --frozen --all-groups --no-editable)
if ! "$AF3_PYTHON_BIN" -c \
  'import importlib.metadata as m; assert m.version("alphafold3") == "3.0.3"' \
  >/dev/null 2>&1; then
  sync_args+=(--reinstall-package alphafold3)
fi

CC="$AF3_CC" CXX="$AF3_CXX" CMAKE_ARGS="$CMAKE_ARGS" \
  CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-8}" \
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ALPHAFOLD3=3.0.3 \
  UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT="$AF3_NATIVE_ENV" \
  "$AF3_UV_BIN" "${sync_args[@]}"
LIBCIFPP_DATA_DIR="$AF3_BUILD_DEPS_DIR/cifpp/rsrc" "$AF3_NATIVE_ENV/bin/build_data"

"$AF3_PYTHON_BIN" -c \
  'import jax; devices = jax.local_devices(backend="gpu"); assert devices; print([(d.device_kind, d.compute_capability) for d in devices])'

echo "Installed native AlphaFold 3 $AF3_VERSION ($AF3_COMMIT)."
printf 'Python: %s\nAF3 entry point: %s\n' "$AF3_PYTHON_BIN" "$AF3_SOURCE_DIR/run_alphafold.py"
