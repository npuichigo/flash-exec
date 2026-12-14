# Open diagnostic on H100

Compute Sanitizer's `initcheck` reported uninitialized reads in consumers
of BF16 cuBLAS output during Qwen3 and Qwen3.5 checks. The default model
path still has this warning. The [pipeline](../pipeline/README.md)
smoke test passed `memcheck`. These tools look for different problems.

[gemm.cu](gemm.cu) reproduces the warning without Flash Exec, stdexec,
model weights or CUDA Graphs. It computes an 8,224 × 16 result from two
all-ones inputs with an inner dimension of 1,024. All operations run on
one stream. A separate kernel checks every result. The output is allocated
before the call. With beta zero the previous values are immaterial under
the [cuBLAS contract](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasgemmex).

| Configuration | Wrong values / 131,584 | memcheck | initcheck |
| --- | ---: | --- | --- |
| BF16 with FP32 compute | 0 | Clean | Reports reads in the comparison kernel |
| Fill output with BF16 NaNs before the same call | 0 | Clean | Clean |
| Fresh output with pedantic FP32 compute | 0 | Clean | Clean |

The test used an H100 80 GB HBM3, driver 615.71.09, CUDA 12.8 and
cuBLAS reporting version 120804. Compute Sanitizer 2026.3 produced the
table with tensor checks enabled. Both 2025.1 and 2026.3 reproduced
the same pattern with default `initcheck` settings. On this machine the
normal path selected an NVJET kernel. Changing the compute mode also
changed the kernel.

These results are consistent with incomplete tracking of writes in
that kernel. They cannot rule out separate faults in model code or prove
the cause of the warning. Pre-initializing memory can hide real defects.
Neither control changes the production path.

## Run independently

```bash
mkdir -p build/check
nvcc -O3 -std=c++20 -arch=sm_90 -lineinfo results/async-20261214/diagnostics/gemm.cu \
  -lcublas -o build/check/gemm
for mode in "" --poison --pedantic; do
  compute-sanitizer --tool memcheck --check-tensor-ops yes build/check/gemm $mode
  compute-sanitizer --tool initcheck --check-tensor-ops yes --print-limit 3 build/check/gemm $mode
done
```

The executable exits unsuccessfully on an API error or incorrect value.
Use `--error-exitcode 17` before the executable to make a diagnostic
from the tool fail a shell check as well. Kernel selection and reporting
can vary by GPU and toolkit.
