#!/usr/bin/env bash
set -euo pipefail

PYTHON_VERSION="3.12.11"
CUDA_COMPILER_RELEASE="12.9"
GCC_VERSION="13.2.0"
CMAKE_VERSION="3.31.6"
TORCH_VERSION="2.11.0"
TORCHVISION_VERSION="0.26.0"
TORCHAUDIO_VERSION="2.11.0"
TRANSFORMERS_VERSION="4.57.6"
BOTORCH_VERSION="0.15.1"
GPYTORCH_VERSION="1.14"
LINEAR_OPERATOR_VERSION="0.6"
SCIKIT_LEARN_VERSION="1.7.2"
PANDAS_VERSION="2.3.3"
PYARROW_VERSION="25.0.0"
PYYAML_VERSION="6.0.3"
NUMPY_VERSION="1.26.4"
VLLM_COMMIT="e9f331d72e90f34614363101528afe6c6fcdf7c5"
VLLM_REPOSITORY="https://github.com/vllm-project/vllm.git"
PYTORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu129"

prefix=".qwen-vllm"
source_dir=".qwen-vllm-source"
python_bin="python3.12"
check_only=0

usage() {
  printf '%s\n' \
    "Usage: $0 [--prefix DIR] [--source-dir DIR] [--python PATH] [--check-only]" \
    "" \
    "Build the checksum-pinned Qwen/vLLM production environment." \
    "The command refuses to reuse or replace an existing prefix/source tree."
}

while (($#)); do
  case "$1" in
    --prefix)
      prefix="${2:?--prefix requires a directory}"
      shift 2
      ;;
    --source-dir)
      source_dir="${2:?--source-dir requires a directory}"
      shift 2
      ;;
    --python)
      python_bin="${2:?--python requires an executable}"
      shift 2
      ;;
    --check-only)
      check_only=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf 'Required command is unavailable: %s\n' "$1" >&2
    exit 1
  fi
}

require_command "$python_bin"
require_command git
require_command gcc
require_command nvcc

actual_python="$("$python_bin" -c 'import platform; print(platform.python_version())')"
actual_gcc="$(gcc -dumpfullversion -dumpversion)"
actual_cuda="$(nvcc --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p' | head -n 1)"

if [[ "$actual_python" != "$PYTHON_VERSION" ]]; then
  printf 'Python %s is required; found %s\n' "$PYTHON_VERSION" "$actual_python" >&2
  exit 1
fi
if [[ "$actual_gcc" != "$GCC_VERSION" ]]; then
  printf 'GCC %s is required; found %s\n' "$GCC_VERSION" "$actual_gcc" >&2
  exit 1
fi
if [[ "$actual_cuda" != "$CUDA_COMPILER_RELEASE" ]]; then
  printf 'CUDA compiler release %s is required; found %s\n' \
    "$CUDA_COMPILER_RELEASE" "${actual_cuda:-unknown}" >&2
  exit 1
fi

printf '%s\n' \
  "python=$PYTHON_VERSION" \
  "cuda_compiler_release=$CUDA_COMPILER_RELEASE" \
  "gcc=$GCC_VERSION" \
  "cmake=$CMAKE_VERSION" \
  "torch=$TORCH_VERSION" \
  "transformers=$TRANSFORMERS_VERSION" \
  "botorch=$BOTORCH_VERSION" \
  "pandas=$PANDAS_VERSION" \
  "pyarrow=$PYARROW_VERSION" \
  "vllm_commit=$VLLM_COMMIT"

if ((check_only)); then
  exit 0
fi

if [[ -e "$prefix" || -e "$source_dir" ]]; then
  printf '%s\n' \
    "Refusing to reuse an existing prefix or source directory." \
    "Choose new --prefix and --source-dir paths." >&2
  exit 1
fi

"$python_bin" -m venv "$prefix"
"$prefix/bin/python" -m pip install "cmake==$CMAKE_VERSION"
"$prefix/bin/python" -m pip install \
  --extra-index-url "$PYTORCH_CUDA_INDEX" \
  "torch==$TORCH_VERSION" \
  "torchvision==$TORCHVISION_VERSION" \
  "torchaudio==$TORCHAUDIO_VERSION"
"$prefix/bin/python" -m pip install "transformers==$TRANSFORMERS_VERSION"

git clone --filter=blob:none "$VLLM_REPOSITORY" "$source_dir"
git -C "$source_dir" checkout --detach "$VLLM_COMMIT"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$VLLM_COMMIT"

"$prefix/bin/python" -m pip install \
  --extra-index-url "$PYTORCH_CUDA_INDEX" \
  -r "$source_dir/requirements/build/cuda.txt"
"$prefix/bin/python" -m pip install \
  --extra-index-url "$PYTORCH_CUDA_INDEX" \
  -r "$source_dir/requirements/cuda.txt"

VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false \
  "$prefix/bin/python" -m pip install \
  --no-build-isolation \
  "$source_dir"

"$prefix/bin/python" -m pip install \
  "botorch==$BOTORCH_VERSION" \
  "gpytorch==$GPYTORCH_VERSION" \
  "linear-operator==$LINEAR_OPERATOR_VERSION" \
  "scikit-learn==$SCIKIT_LEARN_VERSION" \
  "pandas==$PANDAS_VERSION" \
  "pyarrow==$PYARROW_VERSION" \
  "PyYAML==$PYYAML_VERSION" \
  "numpy==$NUMPY_VERSION"

VLLM_USE_V1=1 TOKENIZERS_PARALLELISM=false \
  "$prefix/bin/python" -c \
  'import botorch, pandas, pyarrow, torch, transformers, vllm; print(f"torch={torch.__version__}"); print(f"transformers={transformers.__version__}"); print(f"vllm={vllm.__version__}"); print(f"botorch={botorch.__version__}"); print(f"pandas={pandas.__version__}"); print(f"pyarrow={pyarrow.__version__}")'

printf '%s\n' \
  "Build complete." \
  "Before running, export VLLM_USE_V1=1 and TOKENIZERS_PARALLELISM=false." \
  "Run from the release root with PYTHONPATH=src and $prefix/bin/python."
