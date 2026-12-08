# miniBUDE Benchmark

miniBUDE scores many ligand poses against a protein with the BUDE force field.
It is a small, memory-light benchmark that stresses the floating-point pipelines
of a device.

- Upstream project: <https://github.com/UoB-HPC/miniBUDE>
- Pinned reference: commit `2b23c27e80792f48fdf12a3ed232620160979e4c`
- Upstream kernel arithmetic: `src/serial/fasten.hpp` of that commit

This port evaluates the same energy equations with alpaka 3.x. One SIMD lane
scores one pose and alpaka selects the SIMD width for the target, so there is no
poses-per-work-item (ppwi) or work-group-size setting. The backend is selected at
run time from the backends compiled into the binary. The pinned commit is the
reference for the data format, the energy metrics, and the validation tolerance.

## What is measured

The program uploads the deck once and copies the final energies back after the
timed region. Allocation and host-to-device copies are reported separately as
`context_ms` and are excluded from the statistics.

Timing runs two warmup `transform` launches, then a configurable number of
measured launches. Each sample brackets `transform` with
`std::chrono::high_resolution_clock` and stops after `onHost::wait(queue)`. For
every measurement the program reports the sum, average, minimum, maximum, and
population standard deviation of the kernel time. It derives:

- `giga_interactions/s = nposes * natlig * natpro / runtime`
- `gflop/s` from the per-pose operation count `28 + natlig * (20 + 40 * natpro)`
- `gfinst/s` from the per-pose instruction count `25 * natpro * natlig * nposes`

`runtime` is the average kernel time in seconds. The operation count uses an
effective ppwi of one because one SIMD lane scores one pose; the per-pose math is
unchanged by the automatically selected SIMD width.

## Getting deck data

The repository does not store benchmark input data. Clone upstream and use its
`data/bm1` deck:

```bash
git clone https://github.com/UoB-HPC/miniBUDE.git /tmp/miniBUDE
git -C /tmp/miniBUDE checkout 2b23c27e80792f48fdf12a3ed232620160979e4c
```

The deck directory must contain `ligand.in`, `protein.in`, `forcefield.in`,
`poses.in`, and `ref_energies.out`.

## Build

From the alpaka source tree:

```bash
cmake -S . -B build \
  -Dalpaka_BENCHMARKS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS=-march=native
cmake --build build --target miniBUDE -j
```

> To force the portable EmuSimd fallback instead of std::simd, configure with
> `-Dalpaka_SIMD=EMULATION`. The default `DEFAULT` uses std::simd when the
> compiler supports it and falls back automatically. The CMake variable is
> case-sensitive; `ALPAKA_DISABLE_STD_SIMD` is only the compile definition
> alpaka adds internally.

`-march=native` is recommended for CPU runs. `-Dalpaka_COMPILE_PEDANTIC=ON`
enables the warning set used by CI.

### CPU executors

`--backend host:cpu:cpuSerial` runs the serial executor and is always available.
`--backend host:cpu:cpuOmpBlocks` runs the OpenMP block executor and is compiled
in only when OpenMP is enabled, for example with `-Dalpaka_DEP_OMP=ON`.
`--backend host` runs every compiled host executor, including `host:numaCpu`
devices when hwloc is available.

### oneAPI / SYCL

Enable the oneAPI backend and the device kinds you want at configure time:

```bash
cmake -S . -B build -Dalpaka_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS=-march=native \
      -Dalpaka_DEP_ONEAPI=ON \
      -Dalpaka_ONEAPI_IntelGpu=ON -Dalpaka_ONEAPI_Cpu=ON
      # optional NVIDIA/AMD kinds (both OFF by default):
      # -Dalpaka_ONEAPI_NvidiaGpu=ON -Dalpaka_ONEAPI_NvidiaGpu_ARCH=80
      # -Dalpaka_ONEAPI_AmdGpu=ON    -Dalpaka_ONEAPI_AmdGpu_ARCH=gfx1100
```

Every oneAPI device kind is enabled at build time; NVIDIA and AMD are OFF by
default. For an Intel-GPU-only binary, disable the SYCL CPU kind so it drops out
of `--list`:

```bash
cmake -S . -B build -Dalpaka_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS=-march=native \
      -Dalpaka_DEP_ONEAPI=ON -Dalpaka_ONEAPI_IntelGpu=ON -Dalpaka_ONEAPI_Cpu=OFF
```

`--list` prints one line per compiled `api:deviceKind:executor` combination and
device, and uses a local device index within each combination; `-d N` selects
that local index. Every SYCL device kind uses the single `exec::oneApi`
executor. Select a kind with `oneApi:intelGpu`, `oneApi:nvidiaGpu`,
`oneApi:amdGpu`, or `oneApi:cpu`; `oneApi` runs every enabled kind in sequence.
NVIDIA and AMD SYCL devices additionally require the corresponding oneAPI plugin
at run time. When CUDA, HIP, and oneAPI are enabled in the same build, alpaka
requires linking `alpaka::oneapi` explicitly; see the warning printed by alpaka's
CMake.

## Run

```bash
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1 -n 1024 -i 1 --backend host:cpu:cpuSerial
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1 --backend host
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1 --backend host:cpu
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1 --backend host:cpu:cpuOmpBlocks --csv
./build/benchmark/miniBUDE/miniBUDE --deck /tmp/miniBUDE/data/bm1 --backend oneApi:intelGpu
./build/benchmark/miniBUDE/miniBUDE --list
```

## Command line options

| Option | Meaning | Default |
| --- | --- | --- |
| `--deck DIR` | Input deck directory | required |
| `-i`, `--iter N` | Measured kernel launches | `8` |
| `-n`, `--poses N` | Number of poses, `0` means all | `0` |
| `-d`, `--device N` | Local device index within each selected backend | `0` |
| `--csv` | Print results as CSV | off |
| `-l`, `--list` | List compiled backends and their devices | off |
| `-h`, `--help` | Print help | off |
| `--backend SELECTOR` | `auto` or `api[:deviceKind[:executor]]` | `auto` |

Both `--option value` and `--option=value` are accepted. Integer values are
parsed with `std::from_chars`; signs, overflow, and trailing characters are
rejected with exit code 2. `--ppwi` and `--wgsize` are not supported: alpaka
selects the SIMD width automatically, and passing either option exits with code 2.

## Backend selection

`--backend` accepts `auto` or a positional selector:

| Selector | Meaning |
| --- | --- |
| `auto` | Every compiled backend that has at least one available device. |
| `api` | Every compiled device kind and supported executor for that API. |
| `api:deviceKind` | Every executor supported by that device kind. |
| `api:deviceKind:executor` | Exactly that backend. |

Canonical names are matched case-insensitively:

- **api**: `host`, `cuda`, `hip`, `oneApi`
- **deviceKind**: `cpu`, `nvidiaGpu`, `amdGpu`, `intelGpu`
- **executor**: `cpuSerial`, `cpuOmpBlocks`, `cpuTbbBlocks`, `gpuCuda`, `gpuHip`, `oneApi`

`host:numaCpu` is included when hwloc is available and runs as part of `auto`,
`host`, and `host:numaCpu`. NUMA CPU devices use the regular host executors.

A partial selector runs every matching compiled backend sequentially and prints
one result block or CSV row per backend. `auto` skips compiled backends without
an available device; an explicit selector reports one as an error. The process
exits 0 only if every run passes; it exits 2 when the selector matches nothing,
an explicit selector has no available device, or a selected device index is out
of range.

`-d N` is applied to every matched backend, so `auto -d 1` fails on a backend
that exposes only one device, such as `host:cpu`.

The `api::oneApi` API registers only the `exec::oneApi` executor for all four
SYCL device kinds. This is one executor across four device kinds, not four
executors. Use `oneApi:<kind>` to choose one kind:

| Selector | alpaka device | executor |
| --- | --- | --- |
| `oneApi:intelGpu` | `api::oneApi`, `deviceKind::intelGpu` | `exec::oneApi` |
| `oneApi:nvidiaGpu` | `api::oneApi`, `deviceKind::nvidiaGpu` | `exec::oneApi` |
| `oneApi:amdGpu` | `api::oneApi`, `deviceKind::amdGpu` | `exec::oneApi` |
| `oneApi:cpu` | `api::oneApi`, `deviceKind::cpu` | `exec::oneApi` |

`auto` runs every compiled backend that has an available device, in the order
`--list` shows them. This includes host, NUMA CPU, and all enabled GPU APIs. A
single binary can enable the host API, one GPU language, and OpenMP; CUDA and HIP
are mutually exclusive. Requesting a backend that was not compiled in produces a
runtime error that lists the compiled `api:deviceKind:executor` labels.

## Correctness

The computed energies are compared against `ref_energies.out`. Entries where
both the reference and the computed energy have magnitude below one are skipped.
For all other entries the relative difference is

```text
diff = |ref - calc| / ref
```

using the signed reference denominator as upstream does. The run passes when
`100 * max(diff) < 0.025`, that is a tolerance of 0.025%. The program prints the
first eight per-pose failures, then `PASS` or `FAIL` together with the maximum
difference, and exits non-zero on failure.

## Results

Benchmark results are not stored in this repository. Record the hardware,
compiler, alpaka commit, deck, and full command line next to any measurement.
