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

By default GCC/Clang builds use `-march=native` so the portable SIMD path can
select the widest host vector width. That makes the binary host-specific;
configure with `-DBLAKE3_PORTABLE_BUILD=ON` for a portable build.

## Options

- `--validate`, `--validate-simd`: official test vectors (all paths, or width>1
  packed path only). `--validate-simd` skips with a note and exit status 77 when
  the backend cannot provide width>1.
- `--pack-budget=N`: `SimdAlgo` concurrency budget in `uint32` elements.
  Supported powers of two: `1, 2, 4, 8, 16` (`1=W1`, `2=W2`, `4=W4`,
  `8=W8` or GPU W4x2, `16=W16` or GPU W4x4). Larger budgets (`32`, `64`) are
  rejected with a diagnostic.
- `--shared-input`: all logical messages read one physical message buffer for
  fair working-set comparison. Benchmark only (rejected with `--validate`).
  Throughput uses logical bytes, while end-to-end transfer covers only the
  single shared buffer; the output prints this caveat with `inputBytes`.
- `--tree-fuse-height=N`, `--prefer-packed`, `--force-scalar`, `--verify`,
  `--no-verify`, `--backend=X`, `--require-backend=X`.

## Tests

CTest covers both execution modes, the fused tree, W2 (GPU-gated) and W4 packed
budgets, unsupported-budget and shared-input validation diagnostics, shared-input
packed smoke, and non-embedded fallback verification (distinct and shared).
Aligned raw-byte fast paths are limited to little-endian hosts; big-endian hosts
fall back to byte-safe lane loads.
