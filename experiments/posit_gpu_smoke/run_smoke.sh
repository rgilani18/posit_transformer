#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
upstream="$root/upstream"
softposit="$upstream/SoftPosit"
rpack="$upstream/libRpack"

make -C "$softposit/build/Linux-x86_64-GCC"
make -C "$rpack"

g++ -Wall -O2 -std=gnu++17 -fopenmp \
    -D___MPLAPACK_BUILD_WITH__POSIT__ \
    -DCL_TARGET_OPENCL_VERSION=120 \
    "$root/smoke_gemm.cpp" \
    -I"$rpack" \
    -I"$softposit/source/include" \
    -L"$rpack" -lRpack -lOpenCL \
    "$softposit/build/Linux-x86_64-GCC/softposit.a" \
    -llapack -lopenblas \
    -o "$root/smoke_gemm.exe"

OPENCL_GEMM_BLOCKSIZE=8 "$root/smoke_gemm.exe"
