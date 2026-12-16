# Build and use Flash Exec

Use CMake 3.24 or newer, C++20 and a recent GCC or Clang on Linux. We
tested GCC 12 and Clang 23. The default CPU build exercises the engine,
streaming and cancellation tests without weights. Use a fresh build
directory when changing compilers or backends.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu -j4
ctest --test-dir build/cpu --output-on-failure
```

Build [Qwen2.5-Omni](../docs/omni.md) with `-DFLASH_EXEC_BUILD_OMNI=ON`
or [Qwen3-TTS](../docs/tts.md) with `-DFLASH_EXEC_BUILD_TTS=ON`.
Both optional packages use CUDA driver headers and the driver library.
They build independently of the Qwen3 and Qwen3.5 text backends.
Their Python dependencies are only needed at runtime.
To include the [native TTS backend](../docs/tts.md#native-cuda), select
`FLASH_EXEC_BACKEND=cuda` or `hopper` as well. This adds NVCC and cuBLAS.
With a CUDA 12.8 or newer toolkit, `hopper` enables the
[small-batch TTS projections](../docs/tts.md#hopper-projections).
You can leave FlashInfer out of a speech-only build.

## Getting stdexec

A normal checkout fetches [the tested revision](https://github.com/NVIDIA/stdexec/tree/3251827c2d6366e638820bbdf811eb71d02755db)
at configure time and checks the archive digest in [Stdexec.cmake](Stdexec.cmake).
It uses headers directly. Choose one of these alternatives when integrating
the library or working offline.

* Pass `-DFLASH_EXEC_STDEXEC_ROOT=/path/to/stdexec` to use a checkout with
  `include/` and `LICENSE.txt`.
* Use `-DFLASH_EXEC_USE_SYSTEM_STDEXEC=ON` and set `CMAKE_PREFIX_PATH` to
  the installation prefix. A parent project that already provides
  `STDEXEC::stdexec` can call `add_subdirectory` directly.
* Extract the source ZIP described below. CMake automatically uses
  `third_party/stdexec` when those headers are present.

### Make an offline source ZIP

The `source-dist` target needs Python 3.10+ with the standard library.
Configure a top-level build with the default dependency or a checkout.
The target includes the configured headers and license, source, examples,
tests and benchmarks. Keep weights, results, CUDA and optional kernel
providers separate. In a Git checkout the target packages the working
copies of tracked source files. It skips untracked experiments.

```sh
cmake --build build/cpu --target source-dist
unzip build/cpu/flash-exec-source.zip -d build/offline
cd build/offline/flash-exec
sha256sum -c SHA256SUMS --quiet
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

The source bundle normalizes timestamps, permissions and entry order.
The manifest checks the extracted contents. The build prints a separate
digest of the whole ZIP. A build using an installed stdexec package leaves
that dependency to the package manager and omits the ZIP target.

## Build just the engine

If your application supplies a [`Runner`](../src/README.md), build
`FlashExec::engine` with the bundled models disabled. The following
commands install the engine and build the first-token example in a
separate CMake project against that installation. They need no CUDA
toolkit or model weights.

```sh
cmake -S . -B build/core -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BUILD_QWEN=OFF
cmake --build build/core -j4
ctest --test-dir build/core --output-on-failure
cmake --install build/core --prefix "$PWD/build/core-prefix"
cmake -S tests/consumer -B build/core-consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/core-prefix"
cmake --build build/core-consumer -j4
ctest --test-dir build/core-consumer --output-on-failure
```

Your application can then link the engine and include `<flash/engine.hpp>`.

```cmake
find_package(FlashExec CONFIG REQUIRED)
target_link_libraries(app PRIVATE FlashExec::engine)
```

For an application that already owns CUDA graphs, add
`-DFLASH_EXEC_BUILD_GRAPH_LOOP=ON` at configure time. This builds
`graph-loop.so` with the CUDA toolkit’s driver headers and library.
The [DiT example](../tools/dit.py) lends three captured graphs to
the [frame queue](../include/flash/graph.hpp) for one denoising run.

## Use the installed library

The default package exports two CMake targets. The core target
`FlashExec::engine` provides the scheduler, runner interface and streams.
`FlashExec::qwen` adds the selected model backend and links the core.
Use [`<flash/models/qwen3.hpp>`](../include/flash/models/qwen3.hpp) or
[`<flash/models/qwen35.hpp>`](../include/flash/models/qwen35.hpp) for
the corresponding loader. The latter requires the Qwen3.5 CUDA build.
The [standalone consumer](../tests/consumer/main.cpp) reads token IDs via
`co_await` and checks a Qwen3-0.6B completion.

```sh
cmake --install build/cpu --prefix "$PWD/build/prefix"
cmake -S tests/consumer -B build/consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer -j4
build/consumer/consumer qwen3.fxq
```

For another application that already defines the executable `app`, link it
with the installed package as follows.

```cmake
find_package(FlashExec CONFIG REQUIRED)
target_link_libraries(app PRIVATE FlashExec::qwen)
```

When Flash Exec fetched or bundled stdexec, its install includes the headers
and license. When it consumed an installed package, the same provider must
be discoverable in the consumer project.

## CUDA and real model checks

Use a CUDA toolkit with cuBLAS and set the target architecture for your
GPU. Our H100 runs used CUDA 12.8 and architecture 90. Export local model
snapshots with PyTorch and safetensors. The C++ runtime reads the resulting
files directly. Use a Qwen3-0.6B snapshot for the Qwen3 test fixture.

```sh
python3 tools/export.py "$QWEN3" qwen3.fxq
python3 tools/export_qwen35.py "$QWEN35" qwen35.fxq
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DFLASH_EXEC_TEST_WEIGHTS="$PWD/qwen3.fxq" \
  -DFLASH_EXEC_TEST_QWEN35="$PWD/qwen35.fxq" \
  -DFLASH_EXEC_BUILD_BENCHMARKS=ON
cmake --build build/gpu -j4
ctest --test-dir build/gpu --output-on-failure
build/gpu/choose-city qwen35.fxq
```

Both test weight paths are optional. Qwen3.5-0.8B is text-only and
uses greedy decoding. Disable this model at configure time with
`-DFLASH_EXEC_BUILD_QWEN35=OFF`. The Linux asyncio adapter builds
as `stream.so` and can be disabled with `-DFLASH_EXEC_BUILD_STREAM=OFF`.

For paged Qwen3 on Hopper, use `-DFLASH_EXEC_BACKEND=hopper` and
`-DFLASH_EXEC_FLASHINFER_ROOT=/path/to/flashinfer/data` from
`flashinfer-python` 0.7.7. Rebuild if your previous FlashInfer headers
predate the [Hopper prefill fix](https://github.com/flashinfer-ai/flashinfer/pull/6160).
The headers are compiled into the binary. Upgrading the wheel alone
leaves existing executables unchanged. [Hopper.cmake](Hopper.cmake)
checks for the known double arrival and also supports
optional FlashAttention 3 and XQA providers. For native nvexec, use the
plain CUDA backend, Clang as the CUDA compiler and
`-DFLASH_EXEC_ENABLE_NVEXEC=ON`. The default CUDA scheduler uses the
engine's own event polling.

### Reuse Hopper attention in another model

A Hopper build with `FLASH_EXEC_FLASHINFER_ROOT` set provides
`FlashExec::hopper_attention` to targets in
the same CMake build, including parent projects that use
`add_subdirectory`. Each provider compiles once with its own CUDA
headers. A model links the resulting objects and includes
[`cuda/attention/providers.cuh`](../src/cuda/attention/providers.cuh).
The installed Qwen archive already contains the selected kernels.
The separate attention target is available from a source checkout.

```cmake
# In a C++ and CUDA project with an existing my_model target.
set(FLASH_EXEC_BUILD_QWEN OFF CACHE BOOL "")
set(FLASH_EXEC_BACKEND hopper CACHE STRING "")
add_subdirectory(flash-exec)
target_link_libraries(my_model PUBLIC FlashExec::engine
                               PRIVATE FlashExec::hopper_attention)
```

The current FlashInfer prefill path uses BF16, 128 elements per head
and 256 tokens per KV page. The [standalone test](../tests/attention.cpp)
uses 16 query heads sharing eight KV heads. It swaps two page mappings
and checks every output of a prompt and its continuation against the
causal mean, both eager and in CUDA Graphs. To run it on an H100, point
`FI` at the `flashinfer/data` directory described above.

```sh
cmake -S . -B build/attention -DCMAKE_BUILD_TYPE=Release \
  -DFLASH_EXEC_BACKEND=hopper -DFLASH_EXEC_FLASHINFER_ROOT="$FI" \
  -DFLASH_EXEC_BUILD_QWEN=OFF -DFLASH_EXEC_TEST_ATTENTION=ON
cmake --build build/attention --target test-attention -j4
ctest --test-dir build/attention -R '^attention$' --output-on-failure
```

Use `test-attention --repeat 128` for a longer run. Add `--eager` to
disable graph capture. We observed wrong values under `racecheck`
even when it reported zero hazards. Check the program exit status and
[the open attention diagnostic](https://github.com/npuichigo/flash-exec/blob/main/results/async-20261214/diagnostics/attention.md).

## Configure each Qwen3 engine

Pass [`qwen::Options`](../include/flash/models/qwen3/options.hpp) to `load` or
`make_runner` to choose a backend, attention provider, graph capture
policy and memory budget per instance. For example, these engines use
different streams and graph policies in a CUDA build with nvexec.

```cpp
#include <flash/models/qwen3.hpp>

void compare(const std::string& checkpoint) {
    using namespace flash;
    constexpr Limits limits{.slots = 2, .context = 128, .rows = 256};
    auto captured = qwen::load(checkpoint, limits, {});
    auto eager = qwen::load(checkpoint, limits,
                            {.backend = qwen::Backend::nvexec, .graphs = false});
    auto answers = ex::sync_wait(ex::when_all(
        captured.generate({{785, 6722, 315, 9625, 374}, 2}),
        eager.generate({{785, 6722, 315, 9856, 374}, 2})));
}
```

An explicit `{}` selects library defaults. Omitting the argument reads
the environment at construction for compatibility with the CLI. To
override just one setting, start with `qwen::Options::from_environment()`
and modify the returned value before loading. Each GPU engine allocates
its own copy of the model and its own KV cache.

On Hopper, `.prepare_mixed = true` captures and instantiates mixed prefill
graphs during construction. CUDA uploads each graph on first use.
Use FlashInfer with bucketed graphs and
separate decode rows, a single compute stream and GEMM tuning off
(the defaults). No graphs are prepared if the limits exclude mixed
batches, for example with eight slots or fewer. Preparation covers
the shared backbone only. Decode, sampling and exact prompt graphs
still warm up on demand. [The replay test](../tests/prepared.cmake)
checks the first real batch at each selected width.

For Hopper, `.kv_tokens = 131072` caps the paged cache at 512 pages of
256 tokens each. Leave the field empty for an automatic budget or set it
to zero for the full slot table. A positive budget must hold at least one
complete context. The [provider tests](../tests/paged.py) cover page
reuse and graph replay. See [the CLI mapping](../src/models/qwen3/options.cpp)
for the matching `FLASH_*` variables. Boolean flags take `0` or `1`.
