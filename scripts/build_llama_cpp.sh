#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
llama_dir="${1:-$project_dir/.local/llama.cpp}"
revision=8642541b255bfb5dc39cd351a178be09013a55d6
patch_file="$project_dir/scripts/patches/llama-cpp-plamo2-rope.patch"

if [[ ! -d "$llama_dir" ]]; then
    mkdir -p "$(dirname "$llama_dir")"
    git clone --depth 1 --branch b11960 https://github.com/ggml-org/llama.cpp.git "$llama_dir"
fi
if [[ "$(git -C "$llama_dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected llama.cpp $revision. Choose a new build directory; existing checkout was not changed." >&2
    exit 1
fi
if git -C "$llama_dir" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "PLaMo 2 RoPE fix already applied."
else
    git -C "$llama_dir" apply --check "$patch_file"
    git -C "$llama_dir" apply "$patch_file"
fi
# Leave out llama-server's web UI, which the CLI does not use. llama.cpp downloads it from a Hugging Face bucket by
# build number; this shallow clone counts as build 1, so it got the bucket's latest UI, which b11960 rejects.
# Assets that an earlier build downloaded would still be embedded and checked, so remove them.
rm -rf "$llama_dir/build/tools/ui/dist" "$llama_dir/build/tools/ui/.ui-stamp"
cmake -S "$llama_dir" -B "$llama_dir/build" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$llama_dir/build" --config Release \
    -j "${CMAKE_BUILD_PARALLEL_LEVEL:-8}" --target llama-server llama-quantize llama-bench
echo "llama-server: $llama_dir/build/bin/llama-server"
