# PentaFlux / DPL-X2 v0.8.4

Experimental CPU-only freestyle Gomoku engine (15x15 / 19x19). DPL-X is a sparse learned lookup-table model, **not NNUE**. The [separate trainer](https://github.com/gaong5247-cmd/-PentaFlux-TRAINER) generates labeled roots from Rapfi.

- 8-neighbor directional codes, four directions, two bits per neighbor (empty, friendly, enemy, boundary); reverse-canonicalized.
- Sparse learned value/policy tables; unordered hashed direction-pair interactions for move ranking. Three 65,536-entry FP32 arrays, 768 KiB of weights.
- Incremental value evaluation on make/unmake: only occupied centers affected by a changed cell are refreshed. No neural matrix products.
- Sparse supervised SGD, side-to-move teacher-score regression and candidate pair ranking. Current trainer is streaming and single-threaded; it is a baseline, not a measured throughput claim.
- Portable scalar baseline and compile-time AVX2 gather kernel. The AVX2 artifact must only run on AVX2-capable CPUs; runtime dispatch is future work.
- Node-limited iterative-deepening alpha-beta, immediate win/block detection, Zobrist TT, interior PVS, killer/history ordering, guarded LMR and verified null-move pruning. A selective 12-move interior beam makes this a prototype, not a complete tactical proof search.

## Tactical horizon and single-PV play (v0.8.4)

- Four-direction incremental bit-lines track legal winning squares for both
  colors. At a static-search leaf, an immediate win receives a mate score;
  two distinct enemy winning squares are a forced loss unless we can win
  first. A unique enemy winning square is defended and the forced sequence
  is searched until quiet or the existing search limits are reached.
- Protocol single-PV play and paired arena games probe later root moves with
  a null window and re-search improving candidates at full width. Selfplay,
  reanalysis and GUI MultiPV requests retain exact full-window root scores.
  Use `search-bench --single-pv 1` to benchmark the single-PV path.
- PFX1/PFX2 and PF1/PF2/PFB1 remain compatible. **Start a fresh selfplay,
  reanalysis, arena or curriculum output directory** when upgrading: the
  run manifests now bind the search revision to avoid mixing old and new
  results. Completed older arenas remain readable for standalone promotion.
- The tactical correction is not a complete VCT solution and the selective
  interior width remains 12. Measure playing strength with paired games on
  actual trained models; search throughput alone is not Elo.

## GENSFEN-style packed teacher data (v0.8.3)

The engine reads native binary `.pfb` (PFB1) teacher shards directly anywhere
PF1 is accepted: `train`, `train-mixed --teacher`, and `loop --teacher`.
Existing PF1/PF2 text, PFX1/PFX2 models, and model paths are unchanged.
A teacher directory may contain either or both formats (do not duplicate the
same data in both). Single-candidate records train value only; ranking
gradients require multiple candidates with meaningful score differences.

PFB1 is a 4-byte ASCII magic `PFB1` followed by variable-length records:
`size:u8, ply:u16, count:u8, history:u16[ply], (move:u16,score:i16)[count]`.
All multibyte fields are little endian; board size 15/19, count 1–16.
Scores retain Rapfi's native side-to-move semantics, not WDL or outcomes.
No padding or text parsing is needed. Binary readers reject malformed,
truncated or illegal records. The existing whole-shard validation split and
resume fingerprints also work with packed shards.

Example (generate shards in the TRAINER repo first):

```powershell
.\build\Release\pentaflux.exe train "..\-PentaFlux-TRAINER\runs\gensfen_smoke" gensfen_first.pfx 3 0.001
```

The new mixed budget is a throughput/quality experiment, not a strength
guarantee. Test held-out score accuracy and paired arena results against
fixed-budget teacher data at equal generation wall time.


## DPL-X2 sparse residual architecture (v0.8)

PFX1 remains the default for old training commands and loads unchanged.
PFX2 is opt-in with `--architecture x2` on `train-mixed` and `loop`,
or `upgrade-model INPUT OUTPUT`. The original three banks are copied
bit-for-bit, and both new banks start at zero: the upgrade alone does not
improve strength or change the mathematical evaluation.

Each new value/policy bank has 300,688 FP32 weights:

| Family | Entries per head |
| --- | ---: |
| Exact radius-2 directional pattern (4 neighbors) | 256 |
| Exact radius-3 directional pattern (6 neighbors) | 4,096 |
| Exact unordered radius-2 directional pair | 32,896 |
| Exact unordered four-direction threat tuple (base-6) | 1,296 |
| Independently mixed radius-4 directional pair residual | 262,144 |

Total: **797,984 weights (~3.04 MiB)** including the original radius-4
directional value/policy and hashed policy pair banks. Each occupied center/
candidate uses 21 additional lookups per relevant head, scaled by 0.5.
The exact pair and tuple indices have no hash collisions; the large pair
bank still hashes and may collide. Its independent 18-bit mixer supplements,
rather than replaces, the old 16-bit policy hash.

A precomputed 65,536-entry line lookup extracts the inner patterns and
classifies the centered line as quiet, latent three, open three, four,
two immediate winning squares, or five. Gaps and blocked edges are
included. Sorting the four threat classes gives distinct learned tuple
features for e.g. double-three, four-three and double-four. These are
local freestyle pattern descriptors, not Renju forbidden-move decisions
or proofs of a forced win. Both heads learn short, medium, long and
cross-direction information. Existing VCF/VCT proof search is unchanged.

X2 make/unmake caches the contribution and directional codes of each
occupied center; only the changed direction of a neighboring center is
recoded. The residual sum has a scalar path and an AVX2 gather path.
Stable sparse updates use the same feature maps for inference/training,
merge repeated features, and respect the separate value/policy LRs.

`--freeze-base 1` trains only the residual banks so the original learned
weights remain intact (default 0 trains all banks). PFX2 requires the stable
optimizer; legacy remains available for PFX1. PFX2 is native-endian FP32
with the original three banks followed by the residual value and policy
banks. Old executables cannot read PFX2. PF1 and PF2 records are unchanged.

Example: evaluate new features while preserving the old champion's weights:

```powershell
.\build\Release\pentaflux.exe loop --init runs/curriculum_v07/initial.pfx --teacher "..\-PentaFlux-TRAINER\runs\teacher003" --out runs/curriculum_v08_x2 --architecture x2 --freeze-base 1 --generations 100 --stop-after 3 --games 2000 --workers 6 --nodes 2048 --reanalyze-nodes 8192 --reanalyze-stride 4 --reanalyze-min-depth 2 --arena-games 400 --arena-nodes 8192 --rows 100000 --epochs 1 --lr 0.001 --policy-lr 0.0005 --start-teacher 0.90 --end-teacher 0.70 --outcome-weight 0.20 --adaptive-lr 0 --threshold 0.55
```

Use an immutable completed champion instead of the example initial path
if that champion is stronger. No new hardware is required. The expanded
feature set costs memory and training work; actual performance/strength
must be measured, not inferred from parameter count.

Development smoke benchmark (Linux, GCC AVX2, 100,000 sampled rows,
local small synthetic PF2 dataset, 1 epoch): PFX1 66.7k rows/s, X2
with frozen base 41.9k rows/s. On 32 synthetic search positions at 2,048
nodes, optimized search measured about 141k/150k NPS respectively with
the two trained models. Those are not matched-strength comparisons,
Windows measurements, or evidence of an Elo gain. Scalar and AVX2
regression suites cover both architectures.

## Dual promotion / gradual progression (v0.8.2)

Opt in with `--promotion dual` to separate the current training lineage
(`latest.pfx`) from the official best-tested model (`champion.pfx`).
The original strict mode is still the default and unchanged.

Every candidate plays paired games against the previous **latest**:

| Candidate score vs latest | Default action |
| --- | --- |
| < 47% | Reject, keep previous latest |
| 47% to < 50% | Run 400 additional games on independently seeded openings; retain if pooled score reaches 50% |
| 50% to < 55% | Accept as the next latest, official champion unchanged unless periodic comparison passes |
| >= 55% | Accept as latest and qualify for official promotion evaluation |

The official model changes only on a >=55% score **against the actual
official champion**. Strong local wins can reuse their arena if the
previous latest and official champion are identical; otherwise they trigger
a separate official match. Every five attempted generations (and at the
last planned generation), the surviving latest is tested against the
official champion if they differ. If that head-to-head score is below 47%,
another independently seeded paired match confirms the regression. A
pooled score below 47% rolls the exploratory lineage back to the official
champion. Identical models never require a redundant official match.

The thresholds are configurable via `--latest-threshold 0.50`,
`--reject-threshold 0.47`, `--threshold 0.55`, `--retry-games 400`, and
`--champion-every 5`. Retries pool actual win/draw/loss counts, not rounded
percentages. Arena logs still report paired score uncertainty. These
thresholds are **heuristics**, not statistical proof of improvement:
accepting ties and near-ties can drift, and a 47% result alone is not strong
evidence of regression. The protected champion and periodic comparisons
reduce that risk but do not guarantee monotonic Elo.

Example with growing data budgets:

```powershell
.\build\Release\pentaflux.exe loop --init runs/curriculum_v07/initial.pfx --teacher "..\-PentaFlux-TRAINER\runs\teacher003" --out runs/curriculum_v082_dual --promotion dual --latest-threshold 0.50 --reject-threshold 0.47 --retry-games 400 --champion-every 5 --architecture x2 --freeze-base 1 --generations 100 --stop-after 5 --selfplay-positions 40000 --selfplay-positions-step 20000 --workers 6 --nodes 2048 --reanalyze-nodes 8192 --reanalyze-ratio 0.5 --reanalyze-min-depth 2 --arena-games 400 --arena-nodes 8192 --rows 100000 --rows-step 20000 --epochs 1 --lr 0.001 --policy-lr 0.0005 --start-teacher 0.90 --end-teacher 0.70 --outcome-weight 0.20 --adaptive-lr 0 --threshold 0.55
```

Both selfplay and reanalysis use latest, and training starts from latest.
The teacher ratio's accepted-generation schedule and adaptive LR count
retained latest updates, not official promotions. Rollback counts as a
rejection. Rejected candidates remain on disk for reproducibility but
are not used as next-generation models.

Each generation retains immutable `candidate.pfx`, `latest.pfx`,
`champion.pfx`, `arena`, any retry/official arenas, and a PFGEN2 record
binding both model lineages and all used summaries. Root `latest.pfx` and
`champion.pfx` are refreshed after every completed generation, and repaired
on resume; use the official model to play rated games. Interrupted stages
reuse completed pairs. Completed generations validate their recorded
summaries and fingerprints without replaying the games. Dual mode uses
a new PFLOOP7 run manifest; choose a fresh output directory when switching
from strict mode. Earlier fixed/growing strict runs remain resumable.

## Growing CPU curriculum (v0.8.1)

To scale the data budget with each attempted generation, even when the
candidate is rejected, use position-target selfplay and proportional
reanalysis:

```powershell
.\build\Release\pentaflux.exe loop --init runs/curriculum_v07/initial.pfx --teacher "..\-PentaFlux-TRAINER\runs\teacher003" --out runs/curriculum_v081_growth --architecture x2 --freeze-base 1 --generations 100 --stop-after 3 --selfplay-positions 40000 --selfplay-positions-step 20000 --workers 6 --nodes 2048 --reanalyze-nodes 8192 --reanalyze-ratio 0.5 --reanalyze-min-depth 2 --arena-games 400 --arena-nodes 8192 --rows 100000 --rows-step 20000 --epochs 1 --lr 0.001 --policy-lr 0.0005 --start-teacher 0.90 --end-teacher 0.70 --outcome-weight 0.20 --adaptive-lr 0 --threshold 0.55
```

| Attempt | Training rows/epoch | Minimum raw selfplay rows | Nominal reanalysis searches |
| ---: | ---: | ---: | ---: |
| 1 | 100,000 | 40,000 | ~20,000 |
| 2 | 120,000 | 60,000 | ~30,000 |
| 3 | 140,000 | 80,000 | ~40,000 |
| 10 | 280,000 | 220,000 | ~110,000 |
| 100 | 2,080,000 | 2,020,000 | ~1,010,000 |

`--rows-step` and `--selfplay-positions-step` add to their respective
initial budgets per attempted generation. `--max-rows` and
`--max-selfplay-positions` optionally clamp the growth (default: one
billion, also bounded by the selfplay game safety limit). For example
`--max-rows 500000 --max-selfplay-positions 400000` limits later CPU cost.
Growth of volume is independent of teacher ratio, which by default still
decreases only after accepted promotions. Sampled training rows can
repeat positions when a source is smaller than its quota.

Position mode validates complete PF2 games until the row target is met
or exceeded, so the actual count can be slightly higher. Deterministic
batches of at most 32 games are scheduled from committed row counts;
worker scheduling/count does not change which game IDs are selected.
A safety cap of one million games can be adjusted with
`--selfplay-max-games N`. Exceeding that cap without reaching the target
fails rather than claiming success. Choose either fixed `--games` or
`--selfplay-positions`, not both. Standalone selfplay additionally supports
`--positions N --max-games N`.

`--reanalyze-ratio 0.5` allocates exactly round(0.5 * actual raw rows)
search attempts (at least one), with seeded, no-replacement per-shard
sampling. **Retained** rows can be fewer because of the existing minimum
depth and played-move quality filters; no fake scores are filled in.
Do not also specify `--reanalyze-stride`. Standalone reanalysis uses
`--ratio 0.5` in place of `--stride`. The loop trains and replays
refined sources, not duplicated raw/refined versions. Budgets count
validated games and actual search attempts, not an estimate of game length.

Run the same command after interruption, changing only `--workers` or
`--stop-after` if needed. Existing fixed-budget PFLOOP5/PFSELF4/
PFREANALYZE2 manifests still work. New growth runs use PFLOOP6,
position selfplay PFSELF5 and proportional reanalysis PFREANALYZE3;
use a fresh directory when switching modes. A 100-generation unrestricted
run means 109 million training rows for one epoch per generation and
substantial additional searching; no Elo improvement is guaranteed.

## Search v0.5 and later

- Incremental Zobrist keys include board size, stone colors and side to move.
  A private direct-mapped TT is allocated per search (64–65,536 entries,
  scaled to the node budget) and stores depth, bound, move and normalized
  mate scores. No cross-model or cross-worker TT sharing.
- Interior PVS uses a null window for later moves and full-window re-search
  when necessary. Root candidates retain full windows for PF1/PF2 MultiPV;
  single-PV play uses root PVS since v0.8.4.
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
run directory for changed search. v0.8 retains the v0.6 search rules and PF1/PF2 compatibility; the loop and reanalysis manifest formats change. TT is search-local, not a configurable GUI hash.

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

For Linux use `./build/pentaflux` (actual path depends on generator). A final optional argument to `train` loads an initial model before continuing. Output is an FP32 native-endian PFX1 or PFX2 file matching the input architecture (not yet a portable quantized format). `pentaflux test` exercises incremental make/unmake, parser, and immediate tactical search. Running with no model starts with zero learned weights and the hand-crafted tactical ordering.

## CPU selfplay and replay training

Use a trained PFX1 or PFX2 model. Each worker plays independent games with the same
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

### Stable DPL-X optimizer (v0.7)

For PFX1, the native file format and 196,608 parameter tables are unchanged. PFX2 extends the same stable optimizer with residual banks.
No GPU or neural tensor library is required.

- Value training uses a soft binary cross-entropy on the tanh evaluation,
  with a bounded aggregate feature step after merging signed duplicate
  indices. Incorrect saturated predictions can still recover. Known PF2
  outcomes blend into the search target, discounted when the game actually
  played an inferior exploratory move. Teacher/self score scales are
  separately configurable (`--teacher-scale`, `--self-scale`, default 600);
  this is not a claim of calibrated WDL.
- Policy/interaction training uses candidate-only softmax distillation with
  confidence proportional to the spread of search scores. Exact ties alone
  do **not** overwrite existing move preferences. A weak additional
  outcome gradient (default 0.05) uses the detached current policy as the
  reference, only for competitive explored/tied moves with known win/loss,
  excluding large-regret and mate-like scores. This is noisy, conservative
  credit assignment, not proof the played move caused the outcome.
  Models never learn fabricated labels for unsearched moves.
- Separate `--lr` (value) and `--policy-lr` (defaults to half value LR),
  with zero allowed to freeze either head. `--optimizer legacy` restores
  the old MSE/pairwise update (no outcome-driven policy) for controlled
  comparisons with the same modern sampler. Validation always uses the
  stable evaluation objective to make metric comparisons consistent.
  `--policy-temperature` (600), `--policy-outcome-weight` (0.05).
  Direction reversal and permutation already give exact mathematical D4
  symmetry (up to floating-point rounding); rotating/reflection-augmenting
  the same sample would duplicate equivalent features.
- Each epoch interleaves exact teacher/current/replay quotas. A bounded
  row shuffle buffer (512 default) mixes adjacent positions; full source
  passes are cycled only when needed. Repeat `--replay PF2_DIR` to add
  older data, and use `--replay-ratio .35` to specify the fraction of
  the *selfplay* quota drawn from older data.
- Whole-shard held-out validation (`--validation-ratio .05`, fixed filename
  hash, approximately 5%) is never used for this run's weight updates.
  PF2 splits are game-grouped; PF1 splits are shard-grouped. Very small or
  single-file sources may have no held-out shards; use a larger dataset
  for meaningful validation. Validation is measured before and after
  epochs (up to `--validation-rows 2000` per source). An original
  checkpoint may already have seen these records, so this is a holdout for
  the new updates, not a guarantee of independent pretraining data.
  Do not supply duplicate copies of a game as different sources.
- Logs report value MSE/CE, policy CE for non-tied search labels,
  multicandidate rows, nonzero logit-gradient rows, tie rows,
  outcome-credit rows and replay counts. `ranking_pairs` now counts
  candidate alternatives including ties, not the old number of positive
  score-gap updates. A nonzero logit gradient can still cancel in shared
  sparse features.

`train` also accepts PF2 and mixed-format directories using the improved
optimizer, without held-out splitting. An existing output model is never
overwritten by `train-mixed`. Strength must be confirmed with an arena.
Run `python tests/training_test.py PATH_TO_EXE` for integration tests.

### Optional deeper reanalysis

```powershell
.\build\Release\pentaflux.exe reanalyze --model first.pfx --input runs/gen001 --out runs/reanalyzed001 --nodes 16384 --depth 10 --min-depth 2 --workers 6 --stride 4
```

Reanalysis performs real searches on old PF2 histories, keeping their actual
played move and outcome. If the played move is no longer searched, that
position is skipped (never invent a candidate score). `--stride` samples
every Nth row, and `--files` optionally limits randomly selected shards.
A manifest binds the source/model/settings. Completed output shards can be
reused. Output contains sampled PF2 positions, **not full selfplay games**;
use it as a training source, not as a selfplay resume directory. Use it as
a replacement for the same raw games, not alongside duplicate originals.
Reanalysis is optional. Set `--reanalyze-nodes 8192` (strictly greater
than selfplay nodes) on the loop to insert a resumable parallel deeper
search stage before each candidate training. `--reanalyze-stride 4` and
`--reanalyze-min-depth 2` are loop defaults. Low-depth rows are skipped,
except proven VCF/VCT/immediate wins. Mean newly completed depth, shallow
skips, and proof/immediate counts are reported. Reanalysis uses only the
champion, not Rapfi; deeper searches are better-budget labels, not a
guarantee of truth. The loop trains/replays the refined files instead of
the raw versions. This costs additional CPU time. Standalone reanalysis
defaults to 16,384 nodes, depth 10 and minimum completed depth 1.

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
on new PF2 data, recent replay and PF1 teacher rows, then runs an independent
paired arena. By default the teacher proportion decreases with **accepted**
promotions, not failed attempts; `--schedule generations` restores the old
linear per-generation schedule. The previous four generations contribute
35% of the selfplay quota (when available). Additional external PF2 sources
may be supplied with repeated `--replay`. After consecutive rejections,
value/policy learning rates halve per attempt, down to 1/8 of their initial
rates (value floor 1e-8); a promotion resets the rejection streak.
Use `--adaptive-lr 0` to disable this behavior, or `--replay-gens 0`
and `--replay-ratio 0` to disable historical replay. These heuristics
are not a guarantee of improvement. Training is 100,000 sampled rows per
epoch by default, not necessarily the whole dataset; undersized sources cycle.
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
file contents and external replay signatures. v0.8 requires a fresh loop output directory (PFLOOP5); existing PFX1/PFX2 champions and completed PF2 data remain usable. Reanalysis also requires a new output directory (PFREANALYZE2). Do not edit data/settings mid-run or run two processes on the
same directory. New settings require a new output directory.
Run `python tests/league_test.py PATH_TO_EXE` for an end-to-end test.

## Engine protocols

The default is Piskvork/Gomocup. Explicit modes share the same board/search/model:

```powershell
.\build\Release\pentaflux.exe --protocol piskvork --model first.pfx
.\build\Release\pentaflux.exe --protocol yixin --model first.pfx
.\build\Release\pentaflux.exe --protocol gtp --model first.pfx
```

`gomocup` is an alias for `piskvork`; `gtp`, `yixin`, and `piskvork` can also be passed positionally. `--mode` is an alias for `--protocol`. The model flag is optional. Existing `pentaflux MODEL` remains valid. For YixinBoard select the executable as a Gomocup/Piskvork engine; `YXSHOWINFO` automatically activates the extensions even in default mode. If the GUI supports launch arguments, explicitly select `--protocol yixin`. The CMake build also creates `pbrain-PentaFlux.exe` (`pbrain-PentaFlux` on Linux) alongside the main executable. For GUI launchers without argument support, put your trained PFX1/PFX2 model beside the executable as `pentaflux.pfx`; it will be loaded automatically if no model is specified.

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
4. Stronger promotion experiments, calibrated source targets and independent external opening/engine benchmarks.
5. Quantization and measured old-CPU inference/learning benchmarks.
