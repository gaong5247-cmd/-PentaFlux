# PentaFlux / DPL-X v0.2.0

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

For an AVX2-specific artifact add `-DPF_AVX2=ON` using a different build directory. Linux direct build also works: `g++ -std=c++20 -O3 -pthread src/main.cpp -o pentaflux`.

## Training and execution

```powershell
.\build\Release\pentaflux.exe train ..\-PentaFlux-TRAINER\runs\teacher001 first.pfx 3 0.001
.\build\Release\pentaflux.exe first.pfx
```

For Linux use `./build/pentaflux` (actual path depends on generator). A final optional argument to `train` loads an initial model before continuing. Output is an FP32 native-endian PFX1 file (not yet a portable quantized format). `pentaflux test` exercises incremental make/unmake, parser, and immediate tactical search. Running with no model starts with zero learned weights and the hand-crafted tactical ordering.

## Engine protocols

The default is Piskvork/Gomocup. Explicit modes share the same board/search/model:

```powershell
.\build\Release\pentaflux.exe --protocol piskvork --model first.pfx
.\build\Release\pentaflux.exe --protocol yixin --model first.pfx
.\build\Release\pentaflux.exe --protocol gtp --model first.pfx
```

`gomocup` is an alias for `piskvork`; `gtp`, `yixin`, and `piskvork` can also be passed positionally. `--mode` is an alias for `--protocol`. The model flag is optional. Existing `pentaflux MODEL` remains valid. For YixinBoard select the executable as a Gomocup/Piskvork engine; `YXSHOWINFO` automatically activates the extensions even in default mode. If the GUI supports launch arguments, explicitly select `--protocol yixin`. The CMake build also creates `pbrain-PentaFlux.exe` (`pbrain-PentaFlux` on Linux) alongside the main executable. For GUI launchers without argument support, put your trained PFX1 model beside the executable as `pentaflux.pfx`; it will be loaded automatically if no model is specified.

| Protocol | Supported commands / behavior |
| --- | --- |
| Piskvork | `START`, `RESTART`, `BEGIN`, `TURN`, `BOARD`, `TAKEBACK`, `ABOUT`, `END`, `STOP`; `INFO RULE`, `MAX_NODE`, `MAX_DEPTH`, `TIMEOUT_TURN`, `TIMEOUT_MATCH`, `TIME_LEFT`; bounded search and threaded cancellation |
| YixinBoard (Rapfi-style subset) | `YXSHOWINFO`, `YXBOARD`, `YXNBEST`, `YXBLOCK`, `YXBLOCKUNDO`, `YXBLOCKRESET`, `YXSTOP`, `YXSHOWFORBID`, `YXSEARCHDEFEND`, `TRACEBOARD`, `LOADMODEL`; `INFO SHOW_DETAIL` for detailed PV/evaluation and realtime best move messages |
| GTP v2-framed Gomoku adapter | `protocol_version`, `name`, `version`, `known_command`, `list_commands`, `quit`, `boardsize`, `clear_board`, `komi` (compatibility no-op), `play`, `genmove`, `reg_genmove`, `undo`, `showboard`, `time_settings`, `time_left`, `final_score`, `rules`, `set_depth`, `set_nodes` |

GTP supports request IDs, blank-line-terminated responses, comments, case-insensitive commands, and coordinates skipping I with row 1 at the bottom; Piskvork uses zero-based `x,y` with origin at the upper left. GTP is an adapter for **Gomoku**, not a Go engine: passes/handicap/territory scoring and Go rules are not implemented. A terminal Gomoku win is reported as `B+1` or `W+1`. `reg_genmove` does not make the move. The time controls currently use a simple per-turn budget, not a complete tournament clock manager.

YixinBoard emits `INFO PV`, `NUMPV`, `DEPTH`, `SELDEPTH`, `NODES`, `TOTALNODES`, `TOTALTIME`, `SPEED`, `EVAL`, `WINRATE`, `BESTLINE`, `PV DONE` (WINRATE is an **uncalibrated** logistic estimate), plus final `MESSAGE REALTIME BEST` in realtime mode. PV lines come from the completed search; candidate count can be smaller than requested in forced lines. `YXNBEST` plays the returned best move, matching Rapfi. `YXBOARD` accepts an alternating move sequence and does not start a search. `YXSEARCHDEFEND` exposes root candidate analysis, not a VCT proof.

Only **15x15 and 19x19 freestyle** are implemented. Renju, exact-five, Swap/Swap2, walls/passes, rectangular boards, opening balancing, Rapfi/Yixin database features, persistent hash, pondering, start-depth tuning, and parallel search are not implemented. Unsupported database/hash commands do not pretend to work. `THREAD_NUM` only supports 1 for now. YixinBoard GUI integration has not yet been tested with the actual GUI. The text protocol tests can be run with `python tests/protocol_test.py PATH_TO_EXECUTABLE` (also registered with CTest when Python is installed).

Not yet tournament ready.

## Next milestones

1. Real Rapfi teacher smoke run and held-out group-level validation.
2. Profile training, add packed records, SIMD dispatch, sparse feature caching, and parallel CPU weight updates.
3. Zobrist hashing, TT/PVS, deeper threat proofs (VCF/VCT), complete tournament time control.
4. Independent PentaFlux self-play with terminal outcomes, replay mixing and champion gating. The current PF1 teacher pipeline is not yet an RL implementation.
5. Quantization and measured old-CPU inference/learning benchmarks.
