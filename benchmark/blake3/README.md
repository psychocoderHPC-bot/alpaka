# blake3 benchmark

Portable single-source BLAKE3 benchmark built on alpaka's SIMD and `SimdAlgo`
concurrent abstractions. One SIMD lane hashes one independent 1 KiB chunk or
parent node; tree reduction uses level-grouped plans (with CPU subtree fusion).

## Build

```sh
cmake -S benchmark/blake3 -B build -G Ninja -Dalpaka_USE_SOURCE_TREE=ON \
      -Dalpaka_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target blake3_alpaka
```

By default GCC/Clang builds (except AppleClang) use `-march=native` so the
portable SIMD path can select the widest host vector width. That makes the
binary host-specific; configure with `-DBLAKE3_PORTABLE_BUILD=ON` for a
portable build.

## Options

- `--validate`, `--validate-simd`: official test vectors (all paths, or width>1
  packed path only). `--validate-simd` rejects `--pack-budget=1`, skips with a
  note and exit status 77 when the backend cannot provide width>1, and reports
  the actual validated width/mode in its summary.
- `--pack-budget=N`: `SimdAlgo` concurrency budget in `uint32` elements.
  Supported powers of two: `1, 2, 4, 8, 16` (`1=W1`, `2=W2`, `4=W4`,
  `8=W8` or GPU W4x2, `16=W16` or GPU W4x4). Larger budgets (`32`, `64`) are
  rejected with a diagnostic.
- `--shared-input`: all logical messages read one physical message buffer for
  fair working-set comparison. Benchmark only (rejected with `--validate`).
  The chunk SIMD width is clamped to the largest power-of-two divisor of
  `chunksPerMsg` (or W=1) so a pack never crosses a logical message boundary;
  fallback verification declines an incompatible opposite launch. Throughput
  uses logical bytes, while end-to-end transfer covers only the single shared
  buffer; the output prints this caveat with `inputBytes`.
- `--queue=MODE`: queue policy `auto`, `blocking`, or `nonblocking`. `auto`
  uses a blocking queue on CPU device kinds (caller thread executes directly,
  avoiding callback-thread enqueue overhead) and a nonblocking queue on GPU
  device kinds. Explicit `--queue=blocking` is rejected on GPU backends because
  GPU blocking queues synchronize after every enqueue.
- `--tree-fuse-height=N`, `--prefer-packed`, `--force-scalar`, `--verify`,
  `--no-verify`, `--backend=X`, `--require-backend=X`.

## Tests

CTest covers both execution modes, the fused tree (SIMD and scalar), W2
(GPU-gated and CPU all-backend) and W4 packed budgets, unsupported-budget,
`--validate-simd --pack-budget=1`, and shared-input validation diagnostics,
shared-input packed smoke, and non-embedded fallback verification (distinct,
shared, and shared with 3/20-chunk layouts). Aligned raw-byte fast paths are
limited to little-endian hosts; big-endian hosts fall back to byte-safe lane
loads; shared-input packs crossing message boundaries use byte-safe per-lane
loads.
