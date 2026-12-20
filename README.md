# PentaFlux / DPL-X v0.6.0

Experimental CPU-only freestyle Gomoku engine (15x15 / 19x19). DPL-X is a sparse learned lookup-table model, **not NNUE**. The [separate trainer](https://github.com/gaong5247-cmd/-PentaFlux-TRAINER) generates labeled roots from Rapfi.

- 8-neighbor directional codes, four directions, two bits per neighbor (empty, friendly, enemy, boundary); reverse-canonicalized.
- Sparse learned value/policy tables; unordered hashed direction-pair interactions for move ranking. Three 65,536-entry FP32 arrays, 768 KiB of weights.
- Incremental value evaluation on make/unmake: only occupied centers affected by a changed cell are refreshed. No neural matrix products.
- Sparse supervised SGD, side-to-move teacher-score regression and candidate pair ranking. Current trainer is streaming and single-threaded; it is a baseline, not a measured throughput claim.
- Portable scalar baseline and compile-time AVX2 gather kernel. The AVX2 artifact must only run on AVX2-capable CPUs; runtime dispatch is future work.
- Node-limited iterative-deepening alpha-beta, immediate win/block detection, Zobrist TT, interior PVS, killer/history ordering, guarded LMR and verified null-move pruning. A selective 12-move interior beam makes this a prototype, not a complete tactical proof search.

## Search v0.5 and later

- Incremental Zobrist keys include board size, stone colors and side to move.
  A private direct-mapped TT is allocated per search (64–65,536 entries,
  scaled to the node budget) and stores depth, bound, move and normalized
  mate scores. No cross-model or cross-worker TT sharing.
- Interior PVS uses a null window for later moves and full-window re-search
  when necessary. Root candidates retain full windows for PF1/PF2 MultiPV.
- Killer/history and TT move ordering reorder only the existing interior
  beam. LMR reduces a late quiet non-PV move by one ply and restores full
  depth on an alpha improvement. Potential gapped three-or-better threats for
  either color are excluded.
- Null-move pruning is a virtual side flip, never an actual legal move.
  It is limited to quiet non-PV nodes at depth >= 5 with a static margin,
  no nearby potential three-or-better threats for either color, and a
  reduced-depth real-move verification. It is still heuristic, not a proof.
- `search-bench` compares the previous-style search (new heuristics disabled)
  with the optimized search on the same randomized nonterminal boards and
  node/depth budgets. It is not an Elo or strength benchmark.

```powershell
.\build\Release\pentaflux.exe search-bench --model first.pfx --positions 16 --nodes 20000 --depth 8
```

Existing PFX1 weights and PF1/PF2 datasets are compatible. Search behavior
has changed, so selfplay, arena and curriculum manifests are versioned:
finish incomplete older runs using their original executable, then start a
new output directory with the last completed champion. Completed v0.4/v0.5
arenas can still be used by standalone promotion. Do not reuse an old
run directory for v0.6 search. TT is search-local, not a configurable GUI hash.

## VCF / VCT proof stage (v0.6)

- VCF (victory by continuous fours) searches attacker moves that create
  immediate winning squares, follows forced blocks, and proves a win when
  two distinct winning squares remain and the defender cannot win first.
  Both straight and gapped threats are recognized.
- VCT (victory by continuous threats) additionally searches selected
  three-threat moves that can create a double winning threat on a follow-up.
  At these defender AND nodes it explicitly checks **every legal reply**.
  An attack is reported as proven only when every required defensive branch
  has a valid continuation. Candidate selection and depth limits make both
  solvers incomplete: UNKNOWN means no proof found, not no forced win.
- An opponent immediate win is checked before an attacker expands threats.
  Root blocklists are honored. Proof search is root-only; the standard
  alpha-beta engine handles unresolved positions and defensive play.
- Proof nodes count against the same per-move search budget. VCF uses up to
  1/8 of the node budget (maximum 512 proof nodes, 13 plies); VCT is enabled
  at >= 2048 nodes, uses up to 1/4 (maximum 2048 proof nodes, 9 plies).
  The initial ordinary root pass retains a node reserve. Cancellation
  and time limits are observed during proof search. On proof success the
  root emits a winning score and a representative legal line; the proof
  stage can be more selective in its returned MultiPV candidates.
- Standalone analysis supports larger budgets, configurable proof depth,
  and reports a representative line, never a fictional mate when exhausted.

```powershell
.\build\Release\pentaflux.exe threat --moves 111,110,112,0,113,14,84,210,99,224 --mode vcf --depth 5 --nodes 10000
.\build\Release\pentaflux.exe threat --moves 111,0,113,14,97,210,127,224 --mode vct --depth 5 --nodes 10000
```

Input is alternating black/white move history, zero-based row-major cell
indices (x + size*y). The first example is a five-ply VCF; the second is
a five-ply VCT where a VCF-only search reports UNKNOWN. Both run without
a learned model. Freestyle rules only.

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

## CPU selfplay and replay training

Use a trained PFX1 network. Each worker plays independent games with the same
read-only DPL-X weights; no GPU, teacher engine, or Python runtime is required.

```powershell
.\build\Release\pentaflux.exe selfplay --model first.pfx --out runs/selfplay-smoke --games 8 --workers 6 --nodes 128 --root-width 12 --depth 4
.\build\Release\pentaflux.exe selfplay --model first.pfx --out runs/gen001 --games 64 --workers 6 --nodes 512 --root-width 24 --seed 42
```

- A node budget is per move, and each game uses one CPU worker. Progress reports
  completed games, validated positions, searched positions/sec, nodes/sec and
  black/white/draw/capped counts; incomplete games are not yet saved.
- By default, 2–6 nonterminal randomized opening moves diversify games; until
  ply 16, play samples from the top four root moves according to score and
  temperature (150 score units). Immediate wins and forced single moves are
  deterministic. Later moves pick the best searched line.
- Full games play to a freestyle five-or-more win or full-board draw. Explicit
  `--max-ply` caps a game; capped games without a terminal result have unknown
  outcome, not a fabricated draw. `--size 19` enables 19x19 boards.
- Each completed game is a separate atomically published `.pf2` file. Rerun
  the same command to resume; a different worker count is allowed. The manifest
  protects against accidentally mixing different model weights/search settings.
  Use a fresh output directory for each new generation or settings change.
  Do not run multiple processes against the same output directory.
- PF2 line format: `PF2 size game_id outcome ply history... played count move score ...`.
  The outcome is relative to the side to move: -1 loss, 0 draw, +1 win, 2 unknown.
  Only searched positions are recorded, not the randomized opening moves.
  Search scores are clipped to ±10000 for training and represent search
  estimates, not calibrated win probabilities.

Mixed replay training can continue from the original model while keeping it intact:

```powershell
.\build\Release\pentaflux.exe train-mixed --teacher "..\-PentaFlux-TRAINER\runs\teacher003" --selfplay runs\gen001 --init first.pfx --out candidate001.pfx --teacher-ratio 0.85 --rows 10000 --epochs 2 --lr 0.001 --outcome-weight 0.35
```

Each epoch randomly interleaves exactly the requested proportions of PF1
teacher and PF2 selfplay samples (rounded to whole rows). Shards are shuffled
and streamed; if a source is smaller than the quota, it is replayed. For known
outcomes, the scalar value target blends the search target and actual result;
unknown outcomes retain only the search target. Policy updates use ranked
search candidates. `train` also accepts PF2 and mixed-format directories.
An existing output model is never overwritten by `train-mixed`. The candidate
must be strength-tested before promotion; use the arena and loop commands
below. A held-out training validation split is not yet implemented. Run `python tests/selfplay_test.py PATH_TO_EXE`
to test the pipeline with a small synthetic model.

## Paired arena, promotion, and automatic training

No external engine, GPU or Python is needed for these commands.

```powershell
.\build\Release\pentaflux.exe arena --champion first.pfx --candidate candidate001.pfx --out runs/arena001 --games 400 --workers 6 --nodes 2048 --threshold 0.55
.\build\Release\pentaflux.exe promote --champion first.pfx --candidate candidate001.pfx --arena runs/arena001 --out champion001.pfx
```

Arena games are freestyle and play until a genuine win or full-board draw.
Each random, nonterminal opening is used twice, once with the candidate playing
black, once with the candidate playing white. Both models have identical
deterministic search budgets. Only the opening is randomized. Six CPU workers
play independent pairs; the game count must be even. Rerun with the same
settings and unchanged models to reuse completed pairs; workers can change.
Pair files contain full game histories and are checked for correct terminal
results, legal moves and the configured opening before reuse. Use the same
binary/build and platform for reproducible resume.

Score = (wins + 0.5 * draws) / games, always from the candidate's perspective.
The gate is score >= threshold (default 0.55; no early stopping). Elo delta =
400 log10(score / (1-score)); endpoints can be infinite. The conservative
95% Hoeffding interval treats each opening pair's average score as one
independent bounded observation; the Elo interval transforms its endpoints.
It is not a rating against other engines, and the gate does not require the
confidence interval to exclude 50%. The standalone arena never changes models.
Promotion validates all pair histories and summary with the arena manifest,
checks both model fingerprints and only writes a new output model if the gate
passes (exit 2 if rejected). Existing models are never overwritten.

### Automatic loop

```powershell
.\build\Release\pentaflux.exe loop --init first.pfx --teacher "..\-PentaFlux-TRAINER\runs\teacher003" --out runs/curriculum001 --generations 100 --games 10000 --workers 6 --nodes 512 --arena-games 400 --arena-nodes 2048 --rows 100000 --epochs 2 --start-teacher 0.85 --end-teacher 0 --threshold 0.55
```

Each generation runs selfplay with the current champion, trains a candidate
on the new PF2 data mixed with PF1 teacher rows, then runs an independent
paired arena. The teacher proportion decreases linearly from 85% in
generation 1 to 0% in generation 100 (for a one-generation run it stays at
the start ratio). Training is 100,000 sampled rows per epoch by default,
not necessarily the whole replay; undersized sources are cycled.
Every generation keeps its candidate, arena, selfplay and immutable
champion.pfx, even if the candidate loses. Only a promoted candidate becomes
the next champion. At full completion the run's root champion.pfx is published.

For a quick smoke run use a different output directory and reduce
`--generations 2 --games 16 --arena-games 8 --rows 1000 --epochs 1`.
To pause a real 100-generation run after a specific generation, add
`--stop-after 1` (or another absolute generation number). Remove or increase
that flag to continue. After unexpected interruption rerun the same command.
Completed selfplay games, completed arena pairs, completed candidate files and
completed generations are reused. Incomplete training restarts from the
previous champion instead of trying to resume partial SGD updates.
The manifest binds all substantive training settings, initial model and PF1
file contents. Do not edit data/settings mid-run or run two processes on the
same directory. New settings require a new output directory.
Run `python tests/league_test.py PATH_TO_EXE` for an end-to-end test.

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

1. Held-out group-level validation and teacher/selfplay target calibration.
2. Profile training, add packed records, SIMD dispatch, sparse feature caching, and parallel CPU weight updates.
3. Deeper/interior threat proof integration, defensive threat analysis, ablation and external arena validation, complete tournament time control.
4. Longer-term replay across generations, opening suite diversity and statistically stronger promotion experiments.
5. Quantization and measured old-CPU inference/learning benchmarks.
