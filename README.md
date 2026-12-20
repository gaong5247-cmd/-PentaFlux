# PentaFlux / DPL-X v0.1

Experimental CPU-only freestyle Gomoku engine (15x15 / 19x19). DPL-X is a sparse learned lookup-table model, **not NNUE**. The [separate trainer](https://github.com/gaong5247-cmd/-PentaFlux-TRAINER) generates labeled roots from Rapfi.

- 8-neighbor directional codes, four directions, two bits per neighbor (empty, friendly, enemy, boundary); reverse-canonicalized.
- Sparse learned value/policy tables; unordered hashed direction-pair interactions for move ranking. Three 65,536-entry FP32 arrays, 768 KiB of weights.
- Incremental value evaluation on make/unmake: only occupied centers affected by a changed cell are refreshed. No neural matrix products.
- Sparse supervised SGD, side-to-move teacher-score regression and candidate pair ranking. Current trainer is streaming and single-threaded; it is a baseline, not a measured throughput claim.
- Portable scalar baseline and compile-time AVX2 gather kernel. The AVX2 artifact must only run on AVX2-capable CPUs; runtime dispatch is future work.
- Node-limited iterative-deepening alpha-beta, immediate win/block detection, hand-crafted tactical ordering. A selective 12-move interior beam makes this a prototype, not a complete tactical proof search.

## Build

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

For an AVX2-specific artifact add `-DPF_AVX2=ON` using a different build directory. Linux direct build also works: `g++ -std=c++20 -O3 src/main.cpp -o pentaflux`.

## Training and execution

```powershell
.\build\Release\pentaflux.exe train ..\-PentaFlux-TRAINER\runs\teacher001 first.pfx 3 0.001
.\build\Release\pentaflux.exe first.pfx
```

For Linux use `./build/pentaflux` (actual path depends on generator). A final optional argument to `train` loads an initial model before continuing. Output is an FP32 native-endian PFX1 file (not yet a portable quantized format). `pentaflux test` exercises incremental make/unmake, parser, and immediate tactical search. Running with no model starts with zero learned weights and the hand-crafted tactical ordering.

The protocol supports basic Piskvork `START`, `RESTART`, `BEGIN`, `TURN`, `BOARD`, `ABOUT`, `END`; `INFO` is currently ignored and the search uses a fixed 20,000-node budget. It supports freestyle only, not Renju or exact-five. Not yet tournament ready.

## Next milestones

1. Real Rapfi teacher smoke run and held-out group-level validation.
2. Profile training, add packed records, SIMD dispatch, sparse feature caching, and parallel CPU weight updates.
3. Zobrist hashing, TT/PVS, deeper threat proofs (VCF/VCT), proper time control.
4. Independent PentaFlux self-play with terminal outcomes, replay mixing and champion gating. The current PF1 teacher pipeline is not yet an RL implementation.
5. Quantization and measured old-CPU inference/learning benchmarks.
