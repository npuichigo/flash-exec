# Open diagnostic on H100

For the separate numerical failure under `racecheck`, see the
[paged attention test](attention.md).

Compute Sanitizer's `initcheck` reported uninitialized reads in consumers
of BF16 cuBLAS output during Qwen3 and Qwen3.5 checks. The default model
path still has this warning. The [pipeline](../pipeline/README.md)
smoke test passed `memcheck`. These tools look for different problems.

[gemm.cu](gemm.cu) reproduces the warning without Flash Exec, stdexec,
model weights or CUDA Graphs. It computes an 8,224 × 16 result from two
all-ones inputs with an inner dimension of 1,024. All operations run on
one nonblocking stream. By default a separate kernel checks every result.
The output is allocated before the call. With beta zero the previous values are immaterial under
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

## Does this require a custom CUDA kernel?

With `--host`, the CPU fills both inputs and checks the output. The
program waits for the cuBLAS stream before copying the result back. It
launches no test kernels. The same diagnostic moves to the source of
`cudaMemcpy`. All 131,584 copied values still equal 1,024.

We repeated both paths with matching cuBLAS and cuBLASLt packages
12.8.4.1, 12.8.5.5, 12.9.3.13, 13.1.1.3 and 13.11.0.59. For each pair
we ran all three configurations under both tools in Compute Sanitizer
2026.3 and 2026.4. The table's pattern held across all 120 runs. We
compiled the 12.x test with CUDA 12.8 and the 13.x test with CUDA 13.0.

These results are consistent with incomplete tracking of writes in
that kernel. They cannot rule out separate faults in model code or prove
the cause of the warning. Pre-initializing memory can hide real defects.
Neither control changes the production path.

## Run independently

```bash
mkdir -p build/check
nvcc -O3 -std=c++20 -arch=sm_90 -lineinfo results/async-20261214/diagnostics/gemm.cu \
  -lcublas -o build/check/gemm
ldd build/check/gemm | grep libcublas
for path in "" --host; do
  for mode in "" --poison --pedantic; do
    compute-sanitizer --tool memcheck --check-tensor-ops yes build/check/gemm $path $mode
    compute-sanitizer --tool initcheck --check-api-memory-access yes \
      --check-tensor-ops yes --print-limit 5 build/check/gemm $path $mode
  done
done
```

The executable exits unsuccessfully on an API error or incorrect value.
Use `--error-exitcode 17` before the executable to make a diagnostic
from the tool fail a shell check as well. Kernel selection and reporting
can vary by GPU and toolkit.
