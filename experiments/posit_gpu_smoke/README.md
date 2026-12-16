# Isolated posit GPU smoke test

This pilot is separate from the Transformer experiment. It builds the `dadeba/posit_gpu` OpenCL GEMM code and compares one warmed 32x32 Posit32 GPU GEMM against the repository's CPU GEMM reference.

The upstream `RgemmG` dispatches matrices smaller than 32 rows or columns to the CPU, so the smoke test uses 32x32 to exercise the OpenCL path. It checks maximum absolute CPU/GPU error against `1e-4`; its timing includes host/device transfers but excludes initial OpenCL setup and kernel compilation.

## Run from MSYS2 UCRT64

After installing the MSYS2 build/OpenCL dependencies and preparing the patched SoftPosit dependency:

```bash
cd /d/trans_posit/experiments/posit_gpu_smoke
bash run_smoke.sh
```

The local checkout includes minimal Windows/MSYS2 portability adjustments in the isolated dependency tree. The test is a Posit32 GEMM feasibility check; it is not Posit16, Transformer training, or a full performance benchmark.

## FP16 capability

`probe_fp16.cpp` queries the selected OpenCL GPU for `cl_khr_fp16`. On the tested Intel Iris Xe, it reports `cl_khr_fp16=yes`. This confirms that the device advertises the OpenCL half-precision extension; it does not yet test an FP16 GEMM kernel.

```bash
g++ -O2 -std=gnu++17 probe_fp16.cpp -lOpenCL -o probe_fp16.exe
./probe_fp16.exe
```
