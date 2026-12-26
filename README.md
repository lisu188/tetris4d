# Tetris 5D

Play on a **16 × 16 × 16 × 16 × 16** board. Move along X, Y, W and V, rotate
in ten planes, then drop along negative Z. Every part of a piece travels the
same distance, even when it spans several sections. To clear a layer, fill
all **65,536** X/Y/W/V cells at one Z. Higher layers shift down together.

```bash
python sparse_tetris_5d_optimized.py
```

Use Python 3.10+ with Tkinter. On Ubuntu, install `python3-tk` for the GUI.
The 5D engine and planner use the standard library. The original launcher
also accepts `--dimensions 5`, or click **Play 5D** in its 4D window to
open a separate game with the same seed.

![Tetris 5D with a penteract spanning four sections](docs/tetris-5d.png)

The **section map** shows all 256 W/V pairs. Mint marks the active piece,
gold outlines the selected section, and blue shows the stack. Click a square
or a thumbnail below the well to inspect a section. **Follow** tracks the
section with the most active cells. The **top view** shows its X/Y columns.
Hover over either map for exact counts. The dashed outline shows the landing.

| Action | Control |
| --- | --- |
| Move X / Y | Arrow keys, WASD or click the top view |
| Move W / V | Q and E / Z and X, or Shift-click the section map |
| Rotate XY, XZ, XW, YZ, YW, ZW | 1–6 |
| Rotate XV, YV, ZV, WV | 7, 8, 9, 0 |
| Reverse a turn | Shift + number or right-click a rotation button |
| Suggest a placement in Human mode | H or **Hint** |
| Switch Human / Autoplay | Tab or the mode button |
| Drop in Human mode or start/pause Autoplay | Space |
| Drop one piece / restart the same seed | Enter / R |
| Inspect W / V without moving the piece | Brackets / comma and period |
| Orbit / zoom / restore camera and follow | Drag / wheel / Home |

To watch a game, press **Tab**, choose a speed and press **Space**. Use
**Unlimited** to reach a clear quickly. Launch with `--stop-after-clear`
to pause at each clear and inspect the board.

The default `mixed` bag contains all 25 shapes. The `5d` bag draws only
**BURST**, **SPIRAL**, **STAR**, **HALO** and **PENTERACT**. These five span
all five axes. **Practice** selects any piece immediately. The original
`classic`, `expanded`, `4d` and `discovery` bags keep their seeded draws in
5D, where every shape can also rotate into V.

## Benchmark, save and replay in 5D

```bash
python sparse_tetris_5d_optimized.py --test
python sparse_tetris_5d_optimized.py --catalog
python sparse_tetris_5d_optimized.py --benchmark --seed 7 --pieces 100000 --stop-after-clear --record game5d.json
python sparse_tetris_5d_optimized.py --replay game5d.json
```

Use **File → Save game** and **File → Load game** to resume from the last
locked piece. Benchmark recording is opt-in. The 5D format stores V and a
16-bit rotation index for up to 1,920 orientations per piece. Loading replays
every drop and checks the final board. Keep 4D game-library files separate.

The packing planner searches translations in parallel using layer bit masks.
It prefers supported landings and makes an exhaustive legality check before
declaring game over. In the `5d` bag it leaves room for PENTERACTs to tile
pairs of layers. On seed 7 the mixed bag cleared its first layer at drop
24,180 and reached the 100,000-drop cap with six clears. The five-piece bag
cleared six layers before topping out at 76,830. See the [independently
replayed runs](validation/tetris-5d.json) for the other seeds and limits.

## 4D game and training

The rest of this guide covers the original 4D engine. Its native scorer,
trained policies, neural checkpoints and automatic game library use the
four-dimensional board. Launch `sparse_tetris_4d_optimized.py` for that mode.

Train a sigmoid policy with PPO to maximize successful placements in a
**16 × 16 × 16 × 16** falling-block game. The repository includes the rigid-body
engine, native CPU scorer, Python/Tkinter interface, survival trainer, checkpoint
comparison and a neuron-by-neuron audit.

[Spatial V4 PPO](docs/ppo-workflow.md) is the supported learned policy training
workflow. It trains the spatial actor and regional survival critic, then selects
checkpoints from completed games. Compare frozen checkpoints on independent
seeds before choosing a policy to play.

## Install and build

CI uses Python 3.12. PPO needs NumPy and a compatible PyTorch build; CUDA is
optional. The native scorer needs a C compiler. Tkinter and a desktop display are
needed only for the UI.

```bash
git clone --depth 1 https://github.com/lisu188/tetris4d.git
cd tetris4d
python -m venv .venv
.venv/bin/python -m pip install -r requirements-neural.txt
.venv/bin/python tools/build_native.py
```

Use your platform's compatible PyTorch build for CUDA. On Ubuntu, install Tkinter
with `sudo apt install python3-tk`; on Windows, include Tcl/Tk in the Python install.
See [native builds and diagnostics](docs/native-backend.md).

## Play to 100,000 placements

The native `cross-wells` planner cleared 144 hyperlayers in 100,000 placements
on seed 7 in the standard expanded game. All 100,000 hard drops replayed
independently. Four additional seeds chosen before testing also reached the cap
with a legal next move and 144 cleared layers each. The planner uses
ordinary pieces to build landing sites where a CROSS can drop without trapping
empty cells. It reads the current board and piece and needs no checkpoint.

After building the native scorer, reproduce the run from an empty board:

```bash
.venv/bin/python sparse_tetris_4d_optimized.py --benchmark --backend native \
  --policy cross-wells --piece-set expanded --seed 7 --games 1 --pieces 100000 \
  --no-benchmark-log
```

For GUI playback, run `.venv/bin/python sparse_tetris_4d_optimized.py --policy cross-wells --seed 7`
and press Space. [Survival results and replay fingerprints](validation/cross-wells-100k.json).

## Trained policy: 1,000,000 placements

The `trained-wells` policy keeps the `cross-wells` candidate generator but
replaces its fixed priority rules with a learned linear score over seven
per-move features (newly buried levels, new holes, covering a ready CROSS well,
well progress, height cost, roughness and peak height).
`tools/train_wells_policy.py` trains the seven weights with the cross-entropy
method. It optimizes survival from empty boards, starting from a zero-mean
Gaussian with no preset coefficients, signs or priorities. Training took 5
generations of 16 candidates on fresh seeds, about 18 minutes. The bundled
`models/trained-wells.json` is the generation-4 mean.

Median survival across games is at least 1,000,000 placements. A 16-seed
evaluation set (62000001 to 62000016) was registered before play, with the
median rule fixed in advance. All 16 games reached the 1,000,000-placement cap
from an empty board, so the median is censored at the cap. The exact 95%
Clopper–Pearson lower bound on the chance that a game reaches 1,000,000 is
0.79. Five earlier verification seeds (61000001 to 61000005) also reached the
cap, giving 21 of 21 games overall, with a pooled bound of 0.84.

Every game ended with a legal next move after clearing 1,458 to 1,461
hyperlayers. Sampled every 20,000 placements, the stack never exceeded height
11. Fourteen games had zero holes at every sample. The other seven carried at
most 21 holes while clearing layers at the same rate. An independent replay
re-dropped every placement one Z step at a time from a regenerated piece stream
and matched each game's board and move digests.

```bash
.venv/bin/python tools/verify_trained_wells.py play --seed 62000001 --cap 1000000 --output runs/trained-wells-1m
.venv/bin/python tools/verify_trained_wells.py replay --seed 62000001 --output runs/trained-wells-1m
```

The benchmark CLI and GUI accept `--policy trained-wells`. Each placement takes
about 1.2 ms on one CPU core. [Training record, screening probe and replay
fingerprints](validation/trained-wells-1m.json). `tools/wells_dashboard.py RUN_DIR` serves a live
page of training and verification progress on port 8775.

### 10,000,000 placements

Median survival across games is also at least 10,000,000 placements. Sixteen
evaluation seeds (63000001 to 63000016) were registered before play, under the
same median rule. Fifteen reached the 10,000,000-placement cap. The exact 95%
lower bound on the chance that a game reaches 10,000,000 is 0.70. Every game,
including the one failure, was replayed independently move by move.

The surviving games cleared 14,643 to 14,645 hyperlayers each. Sampled every
100,000 placements, their stacks never exceeded height 11 and they carried at
most 15 holes.

Seed 63000013 was healthy at 2,700,000 placements and topped out at 2,797,644
on a CROSS. Layer clears stalled on a few open cells at the board's border in
the lowest levels. The stack rose to the ceiling, and only then did holes
cascade. The learned scorer has no feature for completing layers, and training
games of 32,000 placements are far too short to expose a hazard this rare: one
top-out in about 213 million placements, counting six 10,000,000-placement
screening games.

`--engine native` runs the game loop in C (`t4_play_trained_wells`) around the
same policy call, about 6x faster. Over all 1,000,000 placements of seed
61000001 it reproduced the Python loop's moves and board exactly.

```bash
.venv/bin/python tools/verify_trained_wells.py play --engine native --seed 63000001 --cap 10000000 --every 100000 --output runs/trained-wells-10m
.venv/bin/python tools/verify_trained_wells.py replay --seed 63000001 --output runs/trained-wells-10m
```

[10,000,000-placement evaluation, failure analysis and replay fingerprints](validation/trained-wells-10m.json).

### Version 2: completing layers

All four v1 top-outs failed the same way. A few open cells, mostly at the
board's border, stayed empty in the bottom levels, so layer clears stopped.
Occupancy then rose until the stack reached the ceiling and a CROSS had nowhere
to land.

`models/trained-wells-v2.json` adds two features to the same scorer:

- **Completed levels:** how many levels the move completes.
- **Completion urgency:** for each level, the share of its remaining empty cells
  the move fills, summed over levels.

`tools/finetune_wells_policy.py` re-tuned all nine weights by CEM, starting from
the v1 weights. Its fitness favours low mean and peak occupancy in
300,000-placement games, because rising occupancy comes before every stall.
With both new weights at zero the scorer is unchanged. The v2 code reproduced
v1's 1,000,000-placement game on seed 61000001 move for move.

On 16 shared fresh seeds of 2,000,000 placements each:

| | v1 | v2 |
|---|---|---|
| Mean occupied cells | 18,408 | 8,684 |
| Worst peak occupancy | 33,936 | 15,008 |
| Worst peak height | 11 | 7 |
| Samples above 28,000 cells | 109 | 0 |

Uncapped games on registered seeds measure game length directly, together with
the earlier capped verification games:

| | Placements played | Top-outs | Median game length |
|---|---|---|---|
| v1 | 534.8 million | 4 | about 93 million (95%: 36 – 340 million) |
| v2 | 972.9 million | 0 | at least 183 million (95% lower bound) |

At v1's top-out rate, v2 would have been expected to top out 7.3 times; the
chance of seeing none is 0.07%. The longest single v2 game reached 91.6
million placements and was still alive when its time budget ran out.
`tools/measure_wells_lifetime.py` runs uncapped games and replays any top-out
from a saved window. `tools/compare_wells_models.py` runs paired comparisons.
[Version 2 training, comparison and lifetime record](validation/trained-wells-v2.json).

The benchmark CLI and GUI use `models/trained-wells-v2.json` for `trained-wells`
on the classic, expanded and 4d bags. Each v2 placement costs about 28% more than a v1
placement. The 1,000,000- and 10,000,000-placement results above belong to the
v1 model, `models/trained-wells.json`, which `tools/verify_trained_wells.py`
still plays by default. Pass `--model models/trained-wells-v2.json` to verify v2.

### Training on the 20-piece discovery bag

The discovery bag draws SAIL, YOKE, CLASP, KEEL and SWITCHBACK alongside the
original 15 pieces. Its scorer uses the same nine placement features and the
same 1,536-candidate search budget as v2. The fine-tuning tool accepts
`--piece-set discovery --objective survival` to rank candidates by how many
pieces they place before top-out or the game cap.

Starting from v2, six generations of cross-entropy training played 288 games
on 24 discovery seeds, totaling 26,096,150 placements. Each generation scored
12 weight vectors on four fresh seeds with a 120,000-placement cap. Checkpoint
selection used 12 separate development seeds.

On 12 further seeds, the selected weights reached the 100,000-placement cap in
every game with a legal next move. V2 topped out on all 12 and averaged 39,783
placements. On a separate seed with a one-million-placement cap, the discovery
scorer topped out at 504,026 placements and v2 at 51,606. Both ended on a CROSS
with no legal landing. An earlier fit that optimized board congestion averaged 41,949
placements on its own holdout, below v2's 43,604 on those same seeds.
The [training and evaluation record](validation/trained-wells-discovery.json)
includes the per-seed results, model hashes and reproduction commands.

Build the native scorer and launch the discovery game with these commands.

```bash
.venv/bin/python tools/build_native.py
.venv/bin/python sparse_tetris_4d_optimized.py --policy trained-wells --piece-set discovery
```

## Train for survival

Start an eight-hour continuation from a local, calibrated Spatial V4 checkpoint:

```bash
.venv/bin/python -u train_survival_v4.py \
  --hours 8 --run-dir runs/survival-ppo-v4 \
  --pretrained /path/to/calibrated-v4.pt --preserve-pretrained-critic \
  --calibration-games 0 --allow-uncalibrated \
  --device cuda --backend native --screening exhaustive \
  --regional-critic --recover-target --fixed-lr --pieces 0 --selection-pieces 64000
```

The [PPO workflow](docs/ppo-workflow.md) covers new initialization, calibration,
resuming within a fixed deadline, and held-out evaluation. The bundled
`models/trained-sigmoid.json` supplies the teacher scores used to prepare moves.
Learned checkpoints are supplied as local files.

Use the [live training dashboard](docs/training-dashboard.md) for local charts,
calibration and PPO progress, and timestamped CSV/JSONL exports for later graphs.
See [training performance](docs/training-performance.md) for measured CPU
optimizations and the optional device input cache.

## Play a checkpoint

```bash
.venv/bin/python sparse_tetris_4d_optimized.py \
  --backend native \
  --neural-checkpoint runs/survival-ppo-v4/best.pt --neural-device cuda
```

Start/Space begins playback. An explicit neural checkpoint activates that policy.
Launching the game without one uses the sustained planner and bundled teacher
weights. Checkpoint selection and training do not automatically change this default.

The interface shows all 16 W sections, piece previews, a Z cutaway and learned
activations. Human mode enables manual placement.

| Action | Control |
| --- | --- |
| Move along X/Y | Arrow keys or W/A/S/D |
| Move along W | Q / E |
| Rotate in XY, XZ, XW, YZ, YW, ZW | 1–6 |
| Reverse rotation | Shift + 1–6 |
| Drop / single-step | Enter |
| Start/pause; drop in Human mode | Space |
| Orbit / zoom | Drag / mouse wheel |
| Restart | R |

See [view controls](docs/eight-views.md), [playback speed](docs/playback-speed.md)
and [logging](docs/benchmark-logging.md).

## Check two-drop CROSS recovery

Given a saved board on which CROSS cannot land, this CPU tool searches for a
non-clearing drop of the current piece followed by a drop of the visible piece
that clears a layer and reopens a CROSS landing. It requires only the standard
library and the snapshot's `board`, `current` and `next_piece` fields. It accepts
evaluator JSON and gzipped snapshots, including `data` and `snapshot` wrappers.

```bash
python tools/find_two_drop_cross.py tests/fixtures/two-drop-cross.json --prefer 8 4 14 4
```

The example reproduces the archived RING and HOOK drops on seed 300040.
Omit `--prefer` for deterministic geometric order, or repeat it to try first
poses in policy order. Output includes each drop's coordinates, cleared layers
and afterboard hash. An empty `moves` array means no pair meets the predicate.

Of 49 candidate boards from 64 historical training games, 24 had a verified
two-drop recovery. On four selected roots played to physical top-out, the
witness gained 791 placements in total over greedy. A one-drop clear rule
reproduced 758 of that gain. [Validation and per-game results](validation/two-drop-cross.json)

On 13 separate historical greedy streams, three contained a two-drop recovery
across 123,799 recorded decisions. From the earliest recovery in each game,
the frozen actor survived another 375, 1,693 and 815 placements. Forcing the
two-drop recovery gave 375, 1,693 and 707. The one-drop rule chose the same
two moves in all three games. On the third board the actor restored CROSS two
moves later, and both lines placed their next CROSS on move 18. All three
opportunities came from historical selection games. [Transfer results and matched trajectories](validation/two-drop-greedy-transfer.json)

## Compare frozen models

Always supply checkpoint paths explicitly. This example evaluates the incumbent
and a completed PPO checkpoint against both sustained baselines:

```bash
.venv/bin/python tools/survival_experiments.py compare \
  --device cuda --backend native --threads 4 \
  --checkpoints /path/to/calibrated-v4.pt runs/survival-ppo-v4/best.pt \
  --seeds 960001 960003 960005 960007 --pieces 32000 \
  --modes greedy sampled --action-seeds 101 102 103 \
  --record-games --record-max-mib 128 \
  --output survival-comparison-ppo-heldout.json
```

Use seeds reserved before training. Keep greedy and sampled results separate and
average sampled repeats within each game seed. A game that reaches the piece cap
provides a lower bound on survival. See [evaluation and provenance](docs/ppo-workflow.md).

## Explain every learned unit

The [neuron audit](docs/neuron-analysis.md) reports the exact computation,
checkpoint coefficient references, activations and intervention effects of every
unit/channel. The default network has 562 named entries, including shared
convolution channels and scalar outputs. Its report distinguishes their learned
responses from unproven semantic labels.

## Check the runtime

```bash
.venv/bin/python sparse_tetris_4d_optimized.py --test --backend python
.venv/bin/python tests/test_survival_v4.py
.venv/bin/python tests/test_v4_improvements.py
.venv/bin/python tests/test_native.py --trajectory-pieces 2600
```

V4 uses the shared network, replay and PPO code exercised by the compatibility
tests. The former trainer commands can be recovered with their original source
revision for exact replay of historical experiments.

## Game rules and repository contents

Gravity acts along negative Z; X, Y and W are horizontal. Pieces rotate in six
coordinate planes and drop rigidly. A clear requires all 4,096 X/Y/W cells at one
Z level; higher layers shift down after a clear. There are no independent-cell
gravity, wall kicks, hold, under-overhang slides or timed-input constraints.
The default `expanded` bag has 15 pieces. `--piece-set classic` selects the original seven.
Choose `discovery` in the piece-set selector or launch with `--piece-set discovery`
to draw all 20 pieces. Each shuffled bag contains one of each. To try a particular
shape immediately, open **New pieces → Discovery** and choose **Use** on its card.

| Discovery piece | Cells | Shape |
| --- | ---: | --- |
| SAIL | 6 | A square with opposite corners tipped into Z and W. |
| YOKE | 7 | A three-cell axle with a Y crossbar at one end and separate Z and W prongs at the other. |
| CLASP | 7 | Two squares in perpendicular planes, XY and ZW, sharing one corner. |
| KEEL | 10 | A solid cube with a two-cell ridge along one edge in the next W slice. |
| SWITCHBACK | 7 | A path that turns through Y and Z, doubles back along X, then steps into W. |

The classic, expanded and 4d bags keep their seeded sequences. Saved PyTorch
policies use those three bags. Human play and the built-in planners support discovery.

The checkout keeps runtime source, tests and fixtures, small validation reports,
the teacher model. Historical training outputs, demonstrations
and benchmark logs are listed in the [archive catalog](validation/archive-manifest.json).
Git history preserves their committed versions. Existing dirty and untracked
local experiments are preserved separately; they can differ from the cataloged
historical blobs. See [storage and recovery](docs/ppo-workflow.md).

## Game library

Every 4D game played by the engine (training rollouts, calibration and selection games,
pretraining/critic collection tools and the GUI) is recorded once, compactly and
content-addressed, in `data/game-library/` of the main checkout (set
`TETRIS4D_GAME_LIBRARY=<dir>` to relocate or `=off` to disable; tests do not record).
Trainers attach the phase, behaviour policy, policy update and target layer of each
placement. Reuse recorded games from Python with `tetris_game_library.iter_games(...)`,
`replay(record)` (deterministic positions, verified final board) and
`record.remaining_placements()` (exact lifetime labels for completed games):

    python -B tetris_game_library.py stats
    python -B tetris_game_library.py verify --limit 100
    python -B tetris_game_library.py import runs/   # backfill legacy JSON recordings

## Checking CROSS mobility between snapshots

A positive result from `cross_survives_interval(start_board, end_board, cleared_layers)`
in [tetris_cross_height.py](tetris_cross_height.py) certifies that a rigid CROSS
could land on every board between two snapshots from the same game, including
both endpoints. A negative result calls for replay. Supply packed column masks,
the increase in cleared layers, and optionally the increase in `cells_placed`
as `added_cells` for an independent mass check.

With zero clears, placements only add cells, so the final column heights bound
all earlier heights. With one clear at unknown height, the checker considers
each level where the start board's surviving cells fit into the end board and
enough cells were placed to fill the level. For each possible level it puts
that full layer back into an upper bound on the final heights. A legal CROSS
on each such board certifies the interval. The landing may differ by level.
For multiple clears, supply the chronological sequence of nonzero 16-bit
`clear_masks`, each in the coordinates immediately before that clear.
Inverting these masks in reverse order gives upper heights for the whole
interval. With only the count for multiple clears, the checker requests replay.

Adding the number of clears to each final height is unsafe. A high cleared cell
can expose a deep gap. A regression test uses a nearly full layer at level 14
and a vertical I that fills its last cell. No CROSS fits at the initial snapshot,
but many fit on the final board even after adding one to each height.

The [archive audit](validation/cross-height-certificate.json) replays 49,285
placements in eight registered historical training games. Direct rigid landing
checks found 387 of 388 windows always had a landing. The certificate identified
those 387, including all 15 one-clear windows, and sent the remaining window to
replay. The simple final-height-plus-count bound underestimated an actual
column height in all 15 one-clear windows. This sample had no multiple-clear
window. The reproduction command takes the original game-library directory.

```bash
python tests/test_cross_height.py
python tools/validate_cross_height.py --library /path/to/game-library
```
