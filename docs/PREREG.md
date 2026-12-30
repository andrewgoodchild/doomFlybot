# Pre-registration

Pass lines and readings, written before each run. Changes after seeing results are marked here.

Notes for readers of the public copy (2026-12-31): "the notebook" is a private working log and is not published. Commits
before 2026-12-18 were squashed, so the history shows the order of registration and run only for SP2 and R9a. The scripts
`run_graph.sh` and `dn_fit.py` named in stages X to X3 followed DOOM-x-Fly's unlicensed code closely and were removed;
[DOOMXFLY_PORT.md](DOOMXFLY_PORT.md) describes what they did. The text of each stage is otherwise as written, and later
notes are dated.

## F0: data and speed (written 2026-12-02, before the download)

F0 has no hypothesis. It fixes two facts that size every later stage.

### F0a: what is in the files (`flybot/inspect_data.py`)

Recorded to `results/f0_import.json`: the columns and row counts of the three flat files, the number of
neurons and connections, the spread of connection weights, the share of neurons with each predicted
transmitter, and how many cells of these types are present: R1–R6, L1, L2, L3, Mi1, Tm1, T4 and T5 (all
subtypes), LPLC2, LC4, DNp01 (giant fibre), and all descending neurons.

Readings:

- **Eye input:** if the annotations place visual cells on the eye's column grid, the eye maps pixels to
  columns. If not, F1's pre-registration must say how columns are assigned before any state is computed.
- **Reflex stage:** F2 goes ahead only if LPLC2 and DNp01 are both present on both sides.

### F0b: how fast is one step (`flybot/bench.py`)

One step is one multiply of the connection matrix by the state of every neuron. Timed on a random sparse
matrix of 165,000 neurons at two sizes, 25.6 million and 4.6 million connections (the full graph and
DOOM-x-Fly's pruned one), for batches of 1, 16 and 72, on the CPU with 4 threads and on the GPU. Recorded to
`results/f0_bench.json` with the load average at the time.

Reading, fixed now:

- **Budget for F1:** 20 graphs, 100,000 frames each, 2 steps a frame, in 24 hours of compute. That is
  4 million frame-steps, so at most 21.6 ms per frame-step (batch time divided by batch size).
- **Full graph** if its best configuration meets 21.6 ms. **Pruned graph** if only that one does. If neither
  does, F1 is cut to fewer frames before fewer graphs, and the cut is written here before F1 runs.
- **Caveat:** the machine is loaded, so the times are upper bounds. The load average is recorded and no
  attempt is made to benchmark on a quiet machine.

### F0 as read (2026-12-02)

- **Eye input:** the annotations carry column positions, so the eye maps pixels to columns. Photoreceptors
  are incomplete, so it drives L1, L2 and L3.
- **Reflex stage:** LPLC2 and DNp01 are present on both sides. F2 goes ahead.
- **Speed:** the full graph meets the budget on the GPU (9.2 ms against 21.6 ms). F1 uses the full graph.

### F0c: the neuron graph (`flybot/build_graph.py`), added after F0 was written

Not in the registration above. The weight table turned out to cover every segment, so a step to cut out the
traced-neuron graph was added and run on 2026-12-02 before this note was written. It makes no choice a later
stage depends on except "status is Traced", and has no pass line.

### F0d and F0b again (written 2026-12-02, before either runs)

Both follow from review of F0.

- **F0b on the real graph** (`flybot/bench.py --graph`): the first benchmark used random matrices. The real
  graph has the same number of connections (25.56 million) but uneven degrees. Same budget, 21.6 ms a
  frame-step. If the real graph misses it, F1 is cut as F0b says.
- **F0d: path length** (`flybot/paths.py`): the fewest synapses from L1, L2 and L3 to the descending neurons,
  the visual projection neurons, T4 and T5, LPLC2 and DNp01, counting connections of at least 1, 5 and 20
  synapses.
- **Reading, fixed now:** steps per frame in every later stage is set so that a signal can cross the median
  shortest path from the eye to the descending neurons, at the 5-synapse threshold, within one frame's steps
  times 4 frames. Later stages also read out at a registered lag, not only the same frame.

### F0d and F0b again, as read (2026-12-02)

- **Speed:** 7.1 ms a frame-step on the real graph. The full graph is used.
- **Steps:** the median shortest path at 5 synapses is 3, so the rule needs 1 step a frame. 2 steps a frame
  is used, which also meets it. Readouts at lags of 0, 2 and 4 frames.

## Fixed for every later stage (written 2026-12-02, before any state is computed)

- **Eye input:** L1, L2 and L3, by column. Not the photoreceptors, which are incomplete and lopsided.
  *Changed 2026-12-02, before any state was computed:* the eye is flyvis, and what it hands over is set in
  stage P. L3 is not in the hand-over because MaleCNS places it on the grid in the right eye only.
- **Signs:** acetylcholine excites. GABA, glutamate and histamine inhibit. This follows Shiu et al. 2024 as
  described in secondary sources; the paper's methods are still to be read and this line is confirmed or
  changed, with a note, before stage P runs.
- **Modulators and unknowns:** dopamine, serotonin, octopamine, unclear and missing (2.7 % of output synapses
  together) are set to zero. Shiu et al. treat the modulators as excitatory; that is run as a sensitivity arm
  in stage P, not as the main model.
- **One rule for every graph:** gain, regulariser and any fitted setting are chosen by the same written rule
  on each graph. If per-cell-type settings are ever fitted, every null graph is fitted the same way.
- **Readout population:** the descending neurons (1,314 by superclass) and the visual projection neurons
  (9,201), not all 165,122.
- **Splits:** train and test by episode, never by frame.

## Stage P: does the model see like a fly? (written 2026-12-02, before any state is computed on the fly graph)

A positive control. If the real wiring fails a check here, a null on Doom for anything built on that check
says nothing about the wiring.

### What was done before this was written

- **The eye was chosen:** flyvis (Lappalainen et al. 2024), model `flow/0000/000`, as it comes. Andrew's
  decision, 2026-12-02.
- **flyvis was run alone on the stimuli (P0)**, three times, to check it is used correctly
  (`results/p0_flyvis_check*.json`). No fly-graph state was computed. What changed between runs: drifting
  gratings gave weak tuning, so flyvis's own test (a single moving edge) was added; the receding disc used to
  appear at the moment it began to move, so every disc now sits still for a second first; and flyvis's T4a,
  T4b, T5a and T5b preferred the opposite horizontal direction to the one named, so the canvas is flipped
  left to right before flyvis sees it.
- **The scripts were written** (`flybot/core.py`, `flybot/p_stage.py`) and will be run once on a rewired graph
  with a seed not used below (`degree:99`) to check they work. No real-wiring number is seen before the
  registered run.

### The model

- **Eye:** flyvis at a 10 ms step on a 403-pixel canvas, 13 pixels and 5.8 degrees a column (flyvis's nominal
  figure), covering 721 columns. Both eyes see the same canvas, each in its own frame: +x is toward the back
  of that eye's field, +y is down.
- **Hand-over (shallow):** the 12 cell types that flyvis models and MaleCNS places on its column grid in both
  eyes: L1, L2, L5, C3, Mi1, Mi4, Mi9, T1, Tm1, Tm2, Tm9, Tm20. Each such MaleCNS cell is held at
  relu(flyvis activity) of its type at its column, divided by one constant (the 99.9th centile over all
  hand-over types and stimuli) and clipped to 0–1. Columns outside flyvis's 721 are held at the type's value
  under grey. T4 and T5 are **not** handed over: the fly graph has to produce direction tuning itself.
- **Column match:** with p = hex2 − 19 and q = hex1 − 18, flyvis column (u, v) = (−q, q − p). This assumes
  that up is hex1 + hex2 (measured from cell positions, correlation 0.96) and that the front of the eye is
  toward larger hex1 − hex2 (inferred from lamina cell positions, correlation 0.6 to 0.8, not documented).
- **Core:** `r <- 0.5 r + 0.5 tanh(relu(g · Σ s·w·r / in))`, one step per 10 ms: w the synapse count, `in`
  the receiver's total input synapses, s the sign fixed above, all 25.6 million connections.
- **Gain rule, the same for every graph:** g is the largest of 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64 at which,
  under a grey screen for 100 steps from rest, the unclamped neurons' mean change between steps 80 and 100 is
  under 0.001 and fewer than 5 % of them are above 0.9. If none settles, 0.25.

### Stimuli (`flybot/eye_flyvis.py`)

0.5 s of grey, then 2 s: bright and dark flashes; a square grating (30 degrees a cycle, 1 cycle a second) in
4 directions; a bright and a dark edge sweeping −30 to +30 degrees in 4 directions; and at 5 spots (centre and
20 degrees front, back, up, down) a dark disc that sits for 1 s then grows from 5 to 60 degrees in 1 s, one
that shrinks the same way, and one that stays full size and only darkens.

A cell's response is its mean rate from 0.1 s after the motion starts to the end of the clip (2 s of edge or
grating, 1 s of disc), minus its mean over the 0.1 s before. An edge takes the whole 2 s to cross, so a
shorter window would favour one direction at each cell. A contrast index between two responses a and b is (a⁺ − b⁺) / (a⁺ + b⁺), with negatives set to 0.
Cells with a⁺ + b⁺ under 0.0001 are counted as not responding and left out.

### Checks and pass lines, on the real wiring

| Check | Measure | Pass |
|---|---|---|
| P1 direction | For each of T4a–d (bright edges) and T5a–d (dark edges): the index between the known preferred direction and its opposite, over responding cells. Known: a back, b front, c up, d down | median index above 0.1 and over 60 % of responding cells preferring the known direction, in at least 6 of the 8 subtypes |
| P2 wide-field cells | HSN, HSE, HSS (6 cells): grating moving back against front | at least 5 of 6 respond more to back |
| P3 looming | LPLC2 (185 cells): growing disc against shrinking disc, averaged over the 5 spots | median index above 0.1 and over 60 % of responding cells preferring growth |
| P4 escape cell | DNp01 (2 cells): growing against shrinking | both respond more to growth |

Reported without a pass line: H2 (front over back), VS (down over up), LC4, the share of LPLC2 preferring
growth over darkening alone, and the descending neurons as a whole.

### Arms

- **Real**, and **mirror**: the real wiring with the eye's front and back swapped at the hand-over.
- **Nulls:** weights shuffled, signs shuffled, degree-preserving rewire (seeds 1 and 2), type-preserving
  rewire (seeds 1 and 2). A rewire permutes the receiving ends of connections, over all connections or within
  each pair of cell types. The rewire that also keeps column offset is not built yet and is not in this stage.
- **A wiring result needs more than a pass:** the real arm's measure must lie outside every null arm's, on the
  side of the known answer. With two draws an arm this is a first look, not a test; F2 carries the test.

### Readings, fixed now

- **P1 passes on real:** the shallow hand-over is the model for F1 and F2.
- **P1 fails on real and passes on mirror:** the front-of-eye inference was wrong. The mirror match becomes
  the model, logged as a correction, and the other checks are read from the mirror arm.
- **P1 fails on both:** the fly graph in this simple model does not compute direction from its inputs. The
  hand-over is deepened to include T4 and T5 (each given the column of its strongest inputs), that choice is
  written here first, and P2 to P4 are run again. This is one of the two runs the stage is allowed.
- **P3 fails in the final hand-over:** F2 is not run. F1 can run.
- **P2 or P4 fails, P1 and P3 pass:** reported; nothing is gated on them.
- **Every null arm also passes a check:** the check does not depend on the wiring at this depth, and is
  reported that way.

### Cost

About 40 s of GPU a graph, 8 graphs: about 5 minutes. Run through pueue, one job.

### Stage P, first run, as read (2026-12-02; `results/p_stage.json`)

| Check | Real wiring | Verdict |
|---|---|---|
| P1 direction | no subtype of 8 meets the line: median index −0.01 to +0.16, share preferring the known direction 0.49 to 0.58 | **Fail** |
| P1 on the mirror arm | none of 8; the four horizontal subtypes change sign, the vertical ones do not | Fail |
| P2 wide-field cells | 6 of 6 prefer back, responding about twice as much (0.07–0.09 against 0.02–0.04) | Pass |
| P3 looming | LPLC2 median index 1.0, all 182 responding cells prefer growth to shrinking | Pass on its line, **not a looming result** (below) |
| P4 escape cell | both DNp01 prefer growth to shrinking | Pass on its line, same caveat |

- **P1 fails on both arms**, so by the reading fixed above the hand-over is deepened to include T4 and T5.
- **The front-of-eye inference looks right.** On the mirror arm the wide-field cells reverse (0 of 6 prefer
  back, H2 0 of 2 prefer front), and the weak horizontal indices change sign.
- **P3's measure was confounded by brightness,** as the smoke test suggested before the run. LPLC2 responds
  as much to a disc that only darkens (0.0121) as to one that grows (0.0133), and falls for one that shrinks
  (−0.0152). Only 49 % of cells prefer growth to darkening. That is a response to darkening, not to looming.
- **The nulls that keep cell types pass P2 to P4 as well.** Weights shuffled and both type-preserving rewires
  give the same signs as the real wiring (HS 6 of 6, LPLC2 index 1.0). The degree rewires and the sign shuffle
  give LPLC2 index −1.0. So what P2 to P4 show at this depth is carried by which cell types connect and with
  what sign, not by which cell connects to which.
- **Where the real wiring does stand apart:** size. HS responds 0.07–0.09 on the real wiring against at most
  0.009 on any null, and VS prefers down in 18 of 18 against 11 to 17 of 18 on the rewires. No pass line was
  set on size, so this is an observation.
- **Not expected:** with weights shuffled, T4 shows more direction tuning than the real wiring (median index
  0.22 to 0.34, in about 370 responding cells, at gain 1 where the real wiring's rule gave 4). Not followed up.
- **Cost, corrected:** about 16 minutes, not 5. The type-preserving rewires took over 4 minutes each.

### Stage P, second run (written 2026-12-02, after the first run was read and before the second)

The second and last run the stage is allowed. Everything is as in the first run except:

- **Hand-over (deep):** T4a–d and T5a–d are also held at flyvis's values. Each T4 cell is placed on the
  column from which it gets most Mi1 synapses, each T5 on the column from which it gets most Tm1, Tm2 and Tm9
  synapses, always measured on the real graph, so every arm clamps the same cells at the same columns.
- **P1 is not read:** the motion cells are no longer computed by the graph.
- **P3 is replaced, after seeing the first run:** growth against darkening alone, in place of growth against
  shrinking. Pass: LPLC2 median index above 0.1 and over 60 % of responding cells preferring growth. This is
  a change made after seeing results and is marked as one; its reason (the brightness confound) was noted
  before the first run. The old measure is still reported.
- **P4 likewise:** DNp01, growth against darkening, both cells.
- **P2 unchanged.**
- **Arms:** real, weights, signs, degree:1, degree:2, type:1, type:2. No mirror arm.
- **Readings:** P3 fails → F2 is not run on this model, and the stage ends with that written up. P3 passes on
  the real wiring and on the type-preserving rewires alike → looming preference here is a property of cell
  types, and F2 would be testing types, not wiring; that goes to Andrew before F2 is planned.
- **Cost:** about 15 minutes of GPU. Queued stashed; released by Andrew.

### Stage P, second run, as read (2026-12-02)

`results/p_stage_deep.json`. Growth against darkening is the index (loom − dim) / (|loom| + |dim|).

| Arm | Gain | HS prefer back (of 6) | LPLC2 index, growth vs darkening | LPLC2 share preferring growth | DNp01 index (cells preferring growth) |
|---|---|---|---|---|---|
| Real | 2 | 6 | −0.03 | 45 % | 0.09 (2 of 2) |
| Weights shuffled | 1 | 6 | 0.04 | 58 % | 0.05 (2 of 2) |
| Signs shuffled | 4 | 6 | 0.16 | 77 % | 0.33 (2 of 2) |
| Degree rewire 1 | 4 | 3 | 0.04 | 84 % | 1.00 (1 responding) |
| Degree rewire 2 | 4 | 4 | 0.09 | 83 % | 0.55 (2 of 2) |
| Type rewire 1 | 2 | 6 | 0.09 | 88 % | 0.09 (2 of 2) |
| Type rewire 2 | 4 | 6 | 0.03 | 79 % | 0.05 (2 of 2) |

- **P3 fails on the real wiring:** the index is −0.03 against a line of 0.1, and 45 % of cells prefer growth
  against a line of 60 %. LPLC2's mean response is 0.0049 to the growing disc and 0.0043 to the darkening one.
  The old measure (growth against shrinking) is 1.0, as before. Driving T4 and T5 from flyvis did not help.
- **P4:** both DNp01 cells prefer growth to darkening, by a small margin (index 0.09). No line was set on size.
- **P2 passes, and now tests little:** with T4 and T5 held, the wide-field cells are one synapse from the eye.
  HS, H2 and all 18 VS cells prefer the known direction on the real graph, and equally on the weight-shuffled
  and type-preserving graphs. The degree rewires lose it.
- **No arm passes P3's two lines together on a pattern that favours the real wiring.** The signs-shuffled graph
  is the only one over both lines, on a baseline near saturation (0.23).
- **Reading, as registered:** P3 fails, so F2 is not run on this model and stage P ends here. This was the
  second and last run the stage allowed.
- **Cost:** 24 minutes, not the 15 estimated. The two type-preserving rewires took 623 s and 400 s on a GPU
  shared with other jobs (load 53).

## F1: probes on recorded Doom frames (written 2026-12-02, before any state is computed for it)

Run by Andrew's decision after stage P ended. Stage P showed this model computes neither direction nor looming
in the fly graph, so F1 is not a test of the fly's motion circuits. It asks only whether the real wiring passes
the player's own motion on to its output cells better than rewired graphs do.

**One thing already seen:** a pipeline test on 6 segments of 40 frames ran a random rewire and, by mistake,
the real wiring with a shuffled eye. From the real wiring I saw the gain chosen (2), the mean rate and the share
of cells that vary. No probe was fitted on it and its states were deleted.

### What is run

- **Frames:** 96 segments of 150 frames (4.3 s), 16 from each of the six shared recordings (MAP01–03, random
  and replay policies), each from a different episode, drawn with seed 0. The first 30 frames of each segment
  are not probed.
- **Eye:** flyvis as in stage P, two steps a frame (a step is 1/70 s). The screen is split down the middle,
  the right half to the right eye and the left half, mirrored, to the left eye, so the midline is at the front
  of each eye's field. Luminance is the mean of red, green and blue. Outside the screen the canvas holds the
  segment's mean luminance.
- **Layout, main (`stretch`):** the half screen fills the eye's height, about 21 by 31 columns for 45 by 74
  degrees. **Layout, second (`true`):** flyvis's nominal 5.8 degrees a column, about 8 by 12 columns.
- **Hand-over:** the deep one of stage P's second run (20 cell types, T4 and T5 included). Cells on the left
  take the left eye's values, cells on the right the right eye's.
- **Core:** as in stage P. Two steps a frame; the leak stays 0.5 a step. Gain by stage P's rule, with flyvis's
  state under a uniform grey screen as the settled input. Signs as fixed above.
- **Readout:** the descending and visual projection neurons that are not clamped, at lags of 0, 2 and 4 frames.
- **Targets:** turn (degrees a frame), forward movement and sideways movement (map units a frame), each the
  change since the frame before. *Changed from the proposal:* distance to the wall ahead is dropped, because
  the recordings carry position and heading only.
- **Probe:** ridge regression, features centred and not rescaled, five folds split by episode, the penalty
  chosen from seven values on one held-back training fold. The score is R² on held-out episodes, pooled over
  folds. A constant prediction scores 0.
- **Arms, `stretch`:** real, weights, signs, degree ×2, type ×2, type-and-column ×2, random, shuffled eye, and
  two that use no fly graph: flyvis's own output (`no_core`) and a 16 × 12 copy of the frames (`pixels`).
  **Arms, `true`:** real, type, type-and-column, `no_core`, `pixels`.
- **Type-and-column rewire:** receivers are swapped only among cells of the same type, side and eye column,
  inside connections from the same sending type. It moves 56 % of connections; the type rewire moves 76 %.

### Measure and readings

The measure is the mean R² over the three targets on the `stretch` layout. Differences from the real wiring
carry a 95 % interval from resampling whole segments 1,000 times.

- **Not readable:** `no_core` and `pixels` both score under 0.1. The targets cannot be read from these
  segments, and the stage says nothing.
- **For the wiring:** the real wiring beats every rewired graph, each interval excludes zero, and its lead over
  the best of them is larger than the largest gap between two draws of one rewire.
- **Cell types only:** the real wiring is within the interval of the type or type-and-column rewires and beats
  the degree rewires and the random graph.
- **Against the wiring:** the real wiring sits inside the range of the rewired graphs.
- **Whether the core adds anything:** the real wiring against `no_core`. If `no_core` scores as well or
  better, the fly graph adds nothing to what flyvis already gives a linear readout.
- **Expected:** cell types only, with `no_core` at or above every graph.

### Runs and cost

One run. A second only to fix a fault in the code, logged as such. The eye takes about 15 minutes of CPU a
layout and runs now. The states take over an hour of GPU and are queued stashed for Andrew. The probes are
about 45 minutes of CPU.

### F1, as read (2026-12-03)

`results/f1_probe_stretch.json`, `results/f1_probe_true.json`, `results/f1_states_*.json`. Mean R² over turn,
forward and sideways movement on held-out episodes, 11,520 frames. A constant prediction scores 0.

| Arm (`stretch` layout) | Gain | Mean R² | Turn | Forward | Sideways | Real minus this, 95 % interval |
|---|---|---|---|---|---|---|
| Weights shuffled | 1 | 0.135 | 0.103 | 0.236 | 0.066 | −0.016 to +0.005 |
| **Real** | 4 | **0.130** | 0.102 | 0.235 | 0.055 | |
| Type-and-column rewire 1 | 4 | 0.128 | 0.109 | 0.203 | 0.071 | −0.013 to +0.019 |
| Type rewire 2 | 4 | 0.117 | 0.070 | 0.238 | 0.043 | +0.000 to +0.027 |
| Shuffled eye (real wiring) | 4 | 0.110 | 0.104 | 0.181 | 0.044 | +0.004 to +0.037 |
| Signs shuffled | 4 | 0.109 | 0.077 | 0.202 | 0.048 | +0.010 to +0.031 |
| Type-and-column rewire 2 | 4 | 0.108 | 0.103 | 0.165 | 0.055 | +0.006 to +0.042 |
| Random | 4 | 0.101 | 0.066 | 0.183 | 0.055 | +0.015 to +0.041 |
| Type rewire 1 | 2 | 0.099 | 0.061 | 0.183 | 0.052 | +0.019 to +0.044 |
| Degree rewire 2 | 4 | 0.077 | 0.051 | 0.140 | 0.040 | +0.039 to +0.067 |
| Degree rewire 1 | 4 | 0.075 | 0.051 | 0.135 | 0.040 | +0.039 to +0.070 |
| flyvis's output, no fly graph | | 0.045 | 0.016 | 0.098 | 0.021 | +0.067 to +0.105 |
| 16 × 12 pixels, no fly graph | | 0.004 | −0.002 | 0.018 | −0.003 | +0.106 to +0.146 |

`true` layout: real 0.101, type-and-column rewire 0.086, type rewire 0.079, flyvis's output 0.020, pixels 0.004.

- **By the registered line the stage is not readable:** flyvis's output (0.045) and the pixels (0.004) both
  score under 0.1. That line was meant to catch targets that cannot be decoded at all. It was badly drawn: a
  linear probe on unscaled pixels or flyvis rates cannot be expected to read motion, and every graph scores
  above both. The registered reading stands. What follows is description, not a result under the registration.
- **The real wiring does not stand apart.** The weight-shuffled graph scores as high or higher, and one
  type-and-column rewire is within the interval. "For the wiring" would have failed on its own terms.
- **It does beat the cruder rewires.** Both degree rewires, the random graph, shuffled signs and one type
  rewire score below it with intervals that exclude zero. Two draws of one rewire differ by 0.018 (type) and
  0.020 (type-and-column), which is as large as most of those leads.
- **The expectation was wrong on one point.** flyvis's own output was expected to score at or above every
  graph. Every graph, the random one included, scores at least 1.7 times higher. A fixed recurrent network of
  any wiring makes the signal more linearly readable; that is what a reservoir does, and it is not specific to
  the fly.
- **The eye's layout matters little.** The real wiring with its eye columns shuffled scores 0.110.
- **All scores are low.** The best graph explains 13 % of the variance. Nothing here would steer a player.
- **Numerical warnings:** the probe printed divide-by-zero and overflow warnings from numpy's matrix multiply.
  Every score is finite. Not followed up.
- **Cost:** 63 minutes of GPU for the states, 24 minutes of CPU for the probes, 35 minutes of CPU for each eye
  layout (15 estimated).

## F2, F3

F2 is not run on this model (stage P). F3 is not written.

## Stage X: DOOM-x-Fly on E1M1, with the control its author did not run (written 2026-12-03, before any agent is trained or played)

Andrew's decision, 2026-12-03: run Aur1ety/DOOM-x-Fly and write a postmortem. Its README reports 57 of 100
exits on E1M1 for a frozen MaleCNS subgraph with a trained readout, and says the random-wiring control was not
run on this level. This stage reruns the author's pipeline on the real graph and on two rewired graphs.

### Done before this was written (no agent trained or played on any graph)

- **Code:** commit b606cf2, cloned to `ext/doomxfly/repo`. Ported to this Mac with the patch in
  `results/doomxfly/port.patch`: the reference sparse kernel in place of the CUDA one, a dense eye sampler,
  one missing GPU operation replaced, and the graph file and output folder taken from the environment.
- **Data:** the author's importer passes its own ledger on our MaleCNS files (166,700 neurons, 25,582,938
  connections). The subgraph matches the published one exactly: 138,968 neurons (108,062 free, 30,906 driven
  by the eye), 4,639,332 connections. The README's command does not build it; it needs `--name v5` and larger
  caps.
- **WAD:** shareware `DOOM1.WAD`, md5 f0cefca49926d00903cf57551d901abe, as the author states.
- **Rewired graphs,** from the author's own generator: N1 seed 0 (every neuron keeps its in- and out-degree
  and weights; 99.7 % of connections changed; the same swap count as the author reports) and N2a seed 0
  (connection counts between cell types kept; 76 % changed). N2a comes out with 3,917 self-connections
  against 26 in the real graph and fails the generator's own check for that. It is used as it is.
- **Speed test on N1 only:** 66 to 86 decisions a second on the Mac GPU. Gain matching gave N1 a scale of
  0.0123. The real graph has not been loaded into the model.
- **Navigator demonstrations:** being recorded (200 runs, 12 workers where the author used 22). They use no
  fly graph and are shared by every arm.

### What is run, the same for each graph (`flybot/doomxfly/run_graph.sh`)

1. Gain matching by the author's rule (the real graph should come out near the published 0.00828).
2. Round 0: the 256-unit head fitted on the demonstrations, reading 1,312 descending and 9,199 visual
   projection neurons.
3. Three DAgger rounds as in the author's script (48 runs each, navigator share 0.5, 0.3, 0.15).
4. Temperature chosen from 0.75, 1.0, 1.25 and 1.5 on 32 validation runs (seeds 10,000+), by exit rate, then
   progress. The author chose 1.25 this way for the real graph; here each graph gets the same choice.
5. Final: 100 runs on seeds 20,000 to 20,099, and 100 more with the agent's frames scrambled.

**Differences from the author's run:** round 3 is fixed in advance for every graph; 16 game workers; Apple
GPU and the reference kernel; one training run per graph.

### Readings

- **Replication:** the real graph reaches the exit in at least 40 of 100 final runs (the author's interval is
  47 to 66). Below that, the port or the recipe did not reproduce, and the control is read as a comparison
  inside my port only.
- **Wiring matters:** the real graph beats both rewired graphs by at least 20 exits in 100, each difference
  with a 95 % interval that excludes zero.
- **Wiring does not matter:** either rewired graph comes within 10 exits of the real graph, or beats it.
- **Otherwise:** undecided. One training run per graph cannot separate a gap of that size from run-to-run
  spread, and the write-up says so.
- **Scrambled frames:** each agent should fall to about zero, as the author's does. If one does not, its
  score is not driven by what it sees.
- **Expected:** wiring does not matter.

### Limits fixed in advance

- **One training run per graph.** The author's own validation numbers swing from 16 % to 69 % across recipe
  changes, so spread between runs is probably large. A second seed is a separate decision.
- **The eye is the author's hand-built motion model.** Both rewires also rewire the eye's outgoing
  connections, so they scramble where on the retina each downstream cell looks.
- **E1M1 is not on this repo's map list** (`doom/map_split.json` is Freedoom 2). It is used because the
  claim under test is about E1M1.

### Cost

About 3 hours of GPU a graph, 9 hours for three. The game runs too, so jobs start from a shell with a
placeholder in the `flybot` group. Nothing is started until Andrew releases it; order is real, N1, N2a.

### Stage X, as read (2026-12-04)

All three graphs ran the registered recipe once, after the port fix logged in the notebook (2026-12-03).
Files are in `results/doomxfly/`.

| Graph | Gain scale w0 | Held-out agreement, rounds 0 to 3 | Validation exits of 32 at T 0.75, 1.0, 1.25, 1.5 | T chosen | Final exits of 100 (95 %) | Died | Timed out | Scrambled frames, exits |
|---|---|---|---|---|---|---|---|---|
| Real wiring | 0.00827 | 0.877, 0.907, 0.897, 0.915 | 1, 6, 12, 18 | 1.5 | 46 (36 to 56) | 49 | 5 | 0 |
| N1, degree and weight kept | 0.01227 | 0.895, 0.918, 0.909, 0.921 | 3, 5, 18, 14 | 1.25 | 49 (39 to 58) | 40 | 11 | 0 |
| N2a, type block | 0.00836 | 0.881, 0.903, 0.894, 0.913 | 2, 10, 19, 12 | 1.25 | 48 (38 to 58) | 38 | 14 | 0 |

Real minus N1 is -3 exits (95 % interval -16 to 10) and real minus N2a is -2 (-16 to 12), resampling the
100 game seeds, which are the same for every graph.

- **Replication: passes.** 46 exits against the line of 40. The author reports 57; their interval is 47 to
  66 and mine is 36 to 56.
- **Wiring does not matter: this is the reading.** Both rewired graphs beat the real one by 2 or 3 exits,
  well inside the 10-exit line, and both fit the navigator as well as the real graph at every round.
- **Scrambled frames:** every agent falls to 0 exits, so each one's score comes from what it sees.
- **Expected:** wiring does not matter. Held.

**What this does not show:**

- **One training run per graph,** so differences of a few exits mean nothing either way.
- **The real graph chose the highest temperature offered,** and its validation exits were still rising, so
  its best setting may lie above the registered range. The rewired graphs peaked inside it. On the shared
  setting of 1.25 the real graph's validation score was the lowest of the three (12 of 32 against 18 and
  19), so a wider range would more likely close a gap than open one, but it was not tried.
- **N2a has 3,917 self-connections** that its own generator's check rejects. It was used as built.
- **The no-graph arm was not run.** This stage shows that the fly's particular wiring is not needed; it does
  not show whether any recurrent graph is needed, or whether the eye and the trained readout would do alone.

## Stage X2: DOOM-x-Fly with a random graph and with no graph (written 2026-12-04, before either is trained or played)

Stage X showed the fly's particular wiring is not needed. This asks how much less will do.

### Arms, each run once through `flybot/doomxfly/run_graph.sh` exactly as in stage X

- **N4, random graph:** the author's generator. Same neurons, same number of connections and the same set of
  weights, with pairs drawn uniformly at random. Readout as before (10,511 descending and visual projection
  neurons, by their labels in the real graph).
- **Eye, no graph:** the network is not stepped. The readout reads 10,511 of the 30,906 eye cells, a fixed
  random sample (seed 0), averaged over the six substeps of a decision, plus first differences as before.
  Same head, same training, same teacher data.

### Done before this was written

- **N4 built** (`null_N4_0.npz`). It has 30 self-connections and fails the generator's own check, like N2a.
  Used as built.
- **Eye readout checked on 40 navigator frames** (`flybot/doomxfly/smoke_eye.py`): features finite, equal to
  the eye's drive at the sampled cells, 61 % of sampled cells vary. No agent trained or played.

### Readings, against stage X's real graph (46 exits of 100; rewires 49 and 48)

- **N4 within 10 exits of 46, or better:** the fly's connection statistics are not needed either; a random
  graph of the same size does.
- **Eye within 10 exits of 46, or better:** no graph is needed. The eye and the trained head do the task.
- **Either arm at 26 or below, with the paired 95 % interval against the real graph excluding zero:** that
  arm lacks something the graphs supply (for N4, degree or type structure; for the eye, mixing or memory).
- **Between:** undecided, for the same one-run reason as stage X.
- **Scrambled frames:** about zero for both.
- **Expected:** N4 matches. The eye arm I am unsure of: I guess it fits the teacher worse and lands lower,
  between 25 and 45.

### Limits fixed in advance

- **One training run per arm,** same temperature rule and range as stage X.
- **The eye arm reads a third of the eye cells,** to keep the head's input the same size as the other arms.
  If it falls short, a head on all 30,906 might not; that is a further run, not a rereading.
- **Rerun only for a code fault.**

### Cost

About 4.5 hours of GPU for N4 and less for the eye arm (no network to step); 7 to 8 hours together. Started
from a shell with a placeholder in the `flybot` group, when Andrew releases it. Order: N4, eye.

## Stage X3: copying the navigator from the descending neurons alone (written 2026-12-05, before any such fit)

Two outside reviews (notebook, 2026-12-05) pointed out that in stage X seven in eight readout neurons are one
step from the eye. This asks whether the wiring shows once the signal must reach the fly's output neurons.
It plays no game.

### What is run (`flybot/doomxfly/dn_fit.py`)

- **Data:** the cached round-0 features of stage X and X2, on the 200 shared navigator runs (149,223
  decisions, the same for every graph). Only the columns of the 1,312 descending neurons are kept.
- **Graphs:** real, N1, N2a, and N4 once its stage X2 run has finished. All four hold the neurons in the
  same order, so the same 1,312 cells are read in each.
- **Heads:** linear, and the author's 256-unit head. The author's fit settings; a tenth of episodes held out.
- **Seeds:** three per graph and head. The seed sets the held-out episodes and the starting weights.
- **Measure:** share of held-out decisions on which the head picks the navigator's action, mean of three seeds.

### Already known

With all 10,511 readout neurons and the 256-unit head, round-0 agreement was 0.877 (real), 0.895 (N1) and
0.881 (N2a). Always guessing the commonest action scores 0.568.

### Readings, on the linear head

- **Wiring shows:** the real graph's mean exceeds each rewired graph's (N1, N2a) by at least 0.03, and its
  lowest seed is above the other's highest. Then a game run reading descending neurons only is worth its cost.
- **Wiring does not show:** each rewired graph is within 0.01 of the real one, or above it.
- **Otherwise:** undecided.
- **Not readable:** the real graph's linear fit is within 0.02 of the commonest-action score. Then the
  descending neurons carry too little here for any graph to be compared.
- **The 256-unit head and N4 are reported beside these** and do not change the reading.
- **Expected:** wiring does not show.

### Limits

Agreement with the navigator is not exits. One training of nothing: the features are stage X's.

### Cost

Minutes of CPU a graph, through pueue. Real, N1 and N2a now; N4 after stage X2 has finished.

## Stage R: a turning reflex with no trained readout (written 2026-12-05, before any state is computed for it)

Proposed by an outside review (notebook, 2026-12-05). Every earlier stage put a fitted readout on the graph,
and a fitted readout can make up for scrambled wiring. Here nothing is fitted: the reading is the sign of
right minus left activity in steering neurons named in advance. A graph whose sides are scrambled can only
get that sign right by chance.

### What is run (`flybot/r_stage.py`)

- **Stimuli:** stage P's full-field gratings, already computed by flyvis (`ext/runs/p/eye_fx.npz`). No new
  eye run. The two eyes now get different clips:

  | Condition | Right eye | Left eye |
  |---|---|---|
  | Scene turns right | front-to-back | back-to-front |
  | Scene turns left | back-to-front | front-to-back |
  | Expansion (control) | front-to-back | front-to-back |
  | Contraction (control) | back-to-front | back-to-front |

- **Model:** stage P's second run unchanged: deep hand-over (T4 and T5 held), the gain chosen by P's rule on
  each graph, the same time windows.
- **Steering neurons, fixed now from the literature:** DNp15 (also called DNHS1, the descending neuron fed by
  the HS cells), DNa02 and DNa01 (both depolarise before the fly steers to their own side; Rayshubskiy et al.).
  Each has one cell a side in the graph. A fly turns with the scene, so under a right turn of the scene the
  right cell should be the more active.
- **Reading for a cell type:** D = (right − left under a right turn) − (right − left under a left turn), in
  units of rate. Correct if D > 0.001, wrong if D < −0.001, no response between.
- **Check, one step from the eye:** HSN, HSE and HSS must each have D > 0.001.
- **An arm passes** if the HS check holds, at least two of the three steering types are correct and none is
  wrong.
- **Arms:** real, weights shuffled, signs shuffled, degree rewire (2 draws), type rewire (2), type-and-column
  rewire (2), random. Only the type-and-column rewire keeps a cell's side.

### What is already known

Stage P's second run showed HS, H2 and VS prefer the known direction when both eyes see the same motion, on
the real, weight-shuffled and type-preserving graphs. No steering neuron's response has been looked at, and
no state has been computed with the eyes given different clips.

### Readings

- **No reflex:** the real graph does not pass. The model does not carry the turn signal to these neurons,
  and nothing is concluded about wiring.
- **Wiring shows, by side and type:** the real graph passes, and none of the degree, type and random arms
  passes.
- **Finer wiring shows:** as above, and neither type-and-column draw passes.
- **Wiring does not show:** the real graph passes and so does a degree, type or random arm.
- **Reported beside these:** the weight- and sign-shuffled arms, D for expansion against contraction (which
  should be near zero), and how many of all descending types with one cell a side have |D| over 0.001.
- **Expected:** the HS check holds on the real graph. DNp15, two steps from the eye, is correct. I am unsure
  DNa02 and DNa01 respond at all in this model, so my guess is "no reflex" by too few responding types, or a
  narrow pass that the type-and-column rewires share.

### Limits fixed in advance

- **Three cell types, one cell a side.** A scrambled graph gets one sign right half the time, and two of
  three with none wrong about one time in four if all respond. One passing rewire is therefore weak
  evidence; the table of D values is reported whole.
- **Open loop.** No game and no closing of the loop. A closed loop in Doom, with contrast normalised before
  the eye (the recorded frames average 0.11 to 0.19 of full brightness), is a later stage only if this passes.
- **Smoke test on `degree:99` first,** as in stage P. It shows nothing of the real wiring.
- **Rerun only for a code fault.** The stop rule applies.

### Cost

About a minute or two of GPU an arm, perhaps 20 minutes in all. Queued stashed after the smoke test.

### Stage X3, as read (2026-12-05; `results/doomxfly/dn_fit.json`)

Held-out agreement with the navigator from the 1,312 descending neurons, mean of three seeds (lowest to
highest). Always guessing the commonest action scores 0.565.

| Graph | Linear head | 256-unit head |
|---|---|---|
| Real wiring | 0.711 (0.706 to 0.720) | 0.804 (0.800 to 0.810) |
| N1, degree and weight kept | 0.801 (0.793 to 0.809) | 0.881 (0.870 to 0.889) |
| N2a, type block | 0.701 (0.692 to 0.711) | 0.789 (0.783 to 0.797) |

- **Reading: wiring does not show.** N1 is above the real graph by 0.09 and N2a is within 0.01 of it (0.0095,
  only just inside the line). As expected.
- **N1 is clearly better than the real graph here,** on both heads and every seed. Swapping connections
  spreads the eye's signal to the descending neurons more evenly than the fly's own wiring does. For copying
  a navigator, the fly's route from eye to output is a handicap, not a help.
- **Readable:** the real graph's linear fit is 0.15 above the commonest-action score.
- **N4** is added when stage X2 finishes. A game run reading descending neurons only is not worth its cost.

### Stage R, as read (2026-12-05; `results/r_stage.json`)

D in units of rate; positive is the direction recorded in the fly. A size under 0.001 counts as no response.

| Arm | Gain | HSN | HSE | HSS | DNp15 | DNa02 | DNa01 | Passes |
|---|---|---|---|---|---|---|---|---|
| **Real** | 2 | 0.167 | 0.157 | 0.162 | 0.046 | 0.0048 | 0.0001 | **yes** |
| Weights shuffled | 1 | 0.071 | 0.060 | 0.054 | 0.0016 | 0.0011 | −0.0001 | yes |
| Signs shuffled | 4 | 0.072 | 0.052 | 0.049 | 0.018 | 0.0006 | 0.0001 | no |
| Degree rewire 1 | 4 | 0.001 | 0.003 | 0.001 | −0.010 | −0.0011 | −0.0020 | no |
| Degree rewire 2 | 4 | −0.003 | −0.001 | −0.001 | −0.002 | −0.0012 | −0.0005 | no |
| Type rewire 1 | 2 | −0.003 | 0.004 | −0.001 | −0.001 | 0.0001 | −0.0001 | no |
| Type rewire 2 | 4 | 0.015 | 0.002 | 0.003 | 0.004 | 0.0000 | 0.0000 | no |
| Type-and-column rewire 1 | 4 | 0.354 | 0.323 | 0.351 | 0.172 | 0.0029 | 0.0025 | yes |
| Type-and-column rewire 2 | 4 | 0.354 | 0.323 | 0.352 | 0.168 | 0.0031 | 0.0014 | yes |
| Random | 4 | 0.003 | −0.029 | −0.004 | 0.028 | −0.0070 | −0.0179 | no |

- **Reading: wiring shows, by side and type.** The real graph passes; no degree, type or random arm does.
  This is the first stage in which the real wiring does something a scrambled graph does not.
- **Finer wiring does not show.** Both type-and-column rewires pass, with larger responses than the real
  graph (they run at gain 4, the real graph at 2). What carries the reflex is which cell types connect to
  which, on which side and from which eye column, not which individual cells.
- **How much this says.** A rewire that scrambles sides cannot keep a left-right difference, so the failures
  of the degree and type arms are close to guaranteed by construction. The content is on the real graph's
  side: with one gain and nothing fitted, the turn signal reaches DNp15 with the right sign and DNa02 weakly.
- **DNa01 does not respond** on the real graph (0.0001). DNa02's response is small in absolute terms (0.005)
  but the right cell moves from 0.0001 to 0.0029 between the two turns, on a rest of 0.002.
- **The weight-shuffled arm passes narrowly** (0.0016 and 0.0011 against a line of 0.001). The sign-shuffled
  arm keeps HS and DNp15 but loses DNa02.
- **Expansion against contraction** is near zero on the real graph for all six types (at most 0.002), as it
  should be.
- **All descending types with one cell a side (384):** on the real graph 54 have D over 0.001 and 29 under
  −0.001; on the degree and random graphs the two counts are equal (about 150 each); on the
  type-and-column rewires 84 to 87 and 66 to 69.
- **Expectation:** I guessed "no reflex, or a narrow pass shared with the type-and-column rewires". It is the
  second.
- **Cost:** 11 minutes, mostly building the type rewires.

## Stage R2: the turning signal on recorded Doom frames (written 2026-12-05, before any steering cell's state on Doom frames is looked at)

Stage R passed on clean gratings. Before building a closed loop in the game, this asks whether the same
signal, read the same way, follows the scene's sideways motion in real Doom frames. It needs no new states:
F1 saved the readout cells' rates for every arm on 96 segments of recorded play.

### Done before this was written

- **Sign convention checked without any fly graph** (`flybot/r2_shift.py`, `results/r2_shift.json`): a plain
  image-shift estimate ("the picture moved right by d pixels") correlates +0.68 with the recorded turn
  (95 % interval 0.63 to 0.72). So a positive turn means the scene moves right, and that estimate is the
  yardstick for how well sideways motion can be read from these frames with nothing fitted.
- **From F1:** kernel probes on all 10,511 readout cells read the turn with R² about 0.10 on the real graph.
  No single cell's state on these frames has been looked at.

### What is run (`flybot/r2_frames.py`)

- **Signal:** for a cell type, the right cell's rate minus the left cell's. No weights, no offset.
- **Measure:** its correlation with the turn two frames earlier (57 ms, fixed now; lags 0 to 6 are reported).
  Positive is the fly's direction: the cell on the side the scene moves toward is the more active. Intervals
  resample the 96 segments.
- **Cell types:** HSN, HSE, HSS as the check; DNp15, DNa02, DNa01 as in stage R.
- **Arms:** every arm F1 saved: real, weights, signs, degree (2), type (2), type-and-column (2), random, and
  the real wiring with its eye columns shuffled.
- **An arm passes** if all three HS types and DNp15 have intervals wholly above zero, and no steering type
  has an interval wholly below zero.

### Readings

- **The signal survives on Doom frames:** the real graph passes. Then a closed loop in the game is worth
  building, and the size of DNp15's correlation against the yardstick (0.68) says how strong a reflex to hope for.
- **It does not:** the real graph fails. The reflex of stage R does not carry over to these frames as they
  were fed in F1 (dark, a 45-degree field an eye, fast turns). One further run is allowed, with contrast
  normalised before the eye, and it would need new eye and state runs.
- **Wiring shows:** the real graph passes and no degree, type or random arm does. As in stage R, those arms
  scramble sides, so this is expected if the real graph passes at all.
- **Expected:** HS passes on the real graph with a small correlation (under 0.2). DNp15 is a coin toss. The
  type-and-column rewires do whatever the real graph does.

### Limits

- **The frames are as F1 fed them:** not contrast-normalised, mean brightness 0.11 to 0.19.
- **Turning in these recordings is fast** (2.4 degrees a frame on average, about one eye column a frame in
  this layout), which may alias the motion detectors.
- **Sideways steps move the scene too.** The correlation is with turning only.

### Cost

Minutes of CPU.

### Stage R2, as read (2026-12-05; `results/r2_frames.json`)

Correlation of right-minus-left rate with the scene's sideways motion two frames earlier (95 % interval over
segments). The image-shift yardstick is 0.68.

| Arm | HSN | HSE | HSS | DNp15 | DNa02 | DNa01 | Passes |
|---|---|---|---|---|---|---|---|
| **Real** | 0.31 | 0.32 | 0.31 | 0.30 (0.24 to 0.35) | 0.20 (0.14 to 0.26) | 0.09 (0.01 to 0.16) | **yes** |
| Weights shuffled | 0.24 | 0.26 | 0.25 | 0.27 | 0.22 | 0.04 | yes |
| Signs shuffled | 0.22 | 0.20 | 0.17 | 0.11 | 0.12 | −0.04 | yes |
| Type-and-column rewire 1 | 0.31 | 0.32 | 0.31 | 0.29 | 0.16 | 0.01 | yes |
| Type-and-column rewire 2 | 0.31 | 0.32 | 0.31 | 0.27 | 0.15 | 0.00 | yes |
| Real wiring, eye columns shuffled | 0.31 | 0.31 | 0.32 | 0.26 | 0.16 | 0.00 | yes |
| Type rewire 1 | −0.01 | 0.11 | −0.06 | −0.05 | 0.05 | −0.04 | no |
| Type rewire 2 | 0.09 | −0.05 | 0.02 | 0.02 | 0.00 | −0.03 | no |
| Degree rewire 1 | 0.00 | 0.02 | 0.04 | 0.05 | 0.01 | −0.03 | no |
| Degree rewire 2 | −0.07 | 0.00 | 0.03 | 0.00 | −0.02 | −0.01 | no |
| Random | −0.02 | −0.11 | 0.01 | 0.09 | 0.02 | −0.06 | no |

- **Reading: the signal survives on Doom frames.** On the real graph all three HS types, DNp15, DNa02 and
  DNa01 follow the scene's motion with the fly's sign, with nothing fitted and on dark, un-normalised frames.
- **Wiring shows, by side and type, as in stage R.** No degree, type or random arm passes. The
  type-and-column rewires, the weight-shuffled and the sign-shuffled graphs pass.
- **The real graph is the only arm in which DNa01's interval is above zero,** and it has the highest DNp15.
  Its leads over the type-and-column rewires are small (DNp15 0.30 against 0.29 and 0.27; DNa02 0.20 against
  0.16 and 0.15) and no interval on the differences was registered, so this is noted, not claimed.
- **Shuffling the eye's columns does not matter** (the real wiring still passes). The signal is whole-field
  motion by side; where on the eye it falls is not used. This is expected with T4 and T5 held at flyvis's
  values, which already carry direction.
- **Strength:** DNp15 reaches 0.30 against a yardstick of 0.68, so it carries under a fifth of the variance
  a plain image-shift estimate does (0.09 against 0.46). The correlation peaks at lags of 3 to 5 frames
  (0.34), not at the registered 2.
- **A resting bias:** DNp15's right cell is far more active than its left on these frames (mean difference
  0.104, against a spread of 0.018). A closed loop must cancel that or it will turn one way all the time.
- **Expectation:** I guessed HS under 0.2 and DNp15 a coin toss. Both came out stronger.

## Stage R3: the turning reflex closed around the game (written 2026-12-05, before the loop is run on any graph but `degree:99`)

Stages R and R2 read the steering signal with the loop open. Here it turns the player. The question is
whether the real graph, with nothing fitted, slows an imposed turning of the view, and whether graphs that
scramble sides do not.

### What is run (`flybot/r3_loop.py`)

- **Game:** Freedoom 2, MAP01, MAP02 and MAP03 (development maps), no monsters. The player stands at the
  start and only turns. Three starting headings a map, 120 degrees apart: nine views.
- **Eye and graph:** as F1 fed them (flyvis, `stretch` layout, deep hand-over, two steps a tic, F1's scale,
  gain by P's rule). Frames are not contrast-normalised, because R2 passed on frames fed this way.
- **Signal:** the right DNp15 cell's rate minus the left's. DNp15 alone, as the strongest steering type in R
  and R2.
- **Standing-still map:** first, for every map and every 2 degrees of heading, the value the signal settles
  to on a still view. During the trial this value at the current heading is subtracted, so only the part of
  the signal due to motion drives the turn.
- **Trial:** 35 tics still, then 175 tics (5 s) in which the view is turned at 2 degrees a tic, once each
  way. Each tic the player's angle changes by: drift − k × (signal − still value) / spread, limited to
  10 degrees. The sign is the fly's: the scene moving right turns the player right. The spread is the
  signal's standard deviation on recorded play (`results/r2_frames.json`), so k means the same on each graph.
- **Gains:** k = 2, 6 and 20 degrees a tic per unit of spread, every graph.
- **Measure:** compensation C for a view = 1 − (turn under drift one way − turn under drift the other way) /
  (the same with no fly). 0 is no effect, 1 is a held heading, below 0 makes it worse. Mean over the nine
  views, with a 95 % interval resampling views.
- **An arm passes** if, at its best k, the mean C is at least 0.2 and the interval is above zero.
- **Arms:** real; type-and-column rewire 1; weights shuffled; type rewires 1 and 2; degree rewires 1 and 2;
  random. And `shift`, the yardstick: the same loop driven by a plain image-shift estimate at unit gain,
  which in theory holds half the drift (C = 0.5).

### Done before this was written, all on `degree:99` or with no fly graph

- **A design fault found and fixed.** In the first version only one resting value was subtracted. The
  scrambled graph `degree:99` then "passed" (C = 0.41 at k = 20): any left-right signal that depends on what
  the scene looks like will lock the heading at some angle if the gain is high, whatever the wiring. With the
  standing-still map subtracted the same graph gives C = −0.04, −0.09 and 0.00 at the three gains, and fails.
- **The game turns to the commanded angle within 0.006 degrees,** after a fault in which it ignored turning
  for its first few tics was fixed.
- **The yardstick gave C = 0.51** on one view.
- **Not seen:** the loop on the real graph or on any arm of this stage.

### Readings

- **The reflex works in the game:** the real graph passes.
- **It does not:** the real graph fails. Then the open-loop signal of R2 is too weak or too slow to turn the
  player, and this stage says nothing about wiring.
- **Wiring shows, by side and type:** the real graph passes and none of the five side-scrambling arms does.
- **Wiring does not show:** the real graph passes and so does a side-scrambling arm. With one cell type, a
  scrambled graph has the right sign half the time, so this is possible by chance; the five C values are
  reported whole.
- **Yardstick:** `shift` must reach at least 0.3, or the harness is at fault and nothing is read.
- **Expected:** the real graph's C at its best gain is between 0.1 and 0.4; I put a pass at about even. The
  type-and-column rewire does what the real graph does. Scrambled arms stay near zero.

### Limits fixed in advance

- **One cell type, three maps, one position a map.**
- **Choosing the best of three gains** favours every arm alike, and lifts a scrambled arm's score a little.
- **The standing-still map is measured, not fitted to the task,** but it is 540 numbers an arm. It removes
  what the scene looks like; it cannot add a response to motion.
- **Rerun only for a code fault.** The stop rule applies.

### Cost

About 22 minutes an arm on a loaded machine (most of it the standing-still map), 3 hours for eight arms.
It plays the game, so it starts from a shell with a placeholder in the `flybot` group, when Andrew releases it.

### Stage R3, as read (2026-12-05; `results/r3_loop.json`, `results/r3_posthoc.json`)

Yardstick 0.52, so the harness is read. C is the registered compensation (mean over nine views, 95 %
interval at the best gain). "Held" was not registered: 1 − (mean size of the net turn) / (the drift's 350
degrees), so 1 is a held heading, 0 is turning as far as the drift alone, and below 0 is turning further.

| Arm | C at k = 2 | C at k = 6 | C at k = 20 (95 %) | Passes | Held at k = 2, 6, 20 | Share of tics at the turn limit, k = 20 |
|---|---|---|---|---|---|---|
| `shift` yardstick (unit gain) | | | 0.52 | yes | 0.52 | 0.00 |
| **Real** | 0.41 | 0.50 | 0.69 (0.57 to 0.81) | yes | 0.41, 0.44, −0.09 | 0.37 |
| Type-and-column rewire 1 | 0.24 | −0.06 | 0.80 (0.70 to 0.87) | yes | 0.20, −1.02, −2.69 | 0.76 |
| Weights shuffled | 0.41 | 0.60 | 0.70 (0.61 to 0.80) | yes | 0.41, 0.59, 0.50 | 0.38 |
| Type rewire 1 | −0.01 | 0.52 | 0.59 (0.56 to 0.62) | yes | −0.42, −2.02, −2.34 | 0.63 |
| Type rewire 2 | 0.37 | 0.97 | 1.00 (1.00 to 1.00) | yes | −3.07, −3.93, −4.00 | 1.00 |
| Degree rewire 1 | 0.15 | 0.41 | 0.68 (0.54 to 0.83) | yes | 0.15, 0.41, 0.62 | 0.43 |
| Degree rewire 2 | 0.08 | 0.14 | 0.40 (0.21 to 0.61) | yes | 0.08, 0.11, 0.21 | 0.40 |
| Random | 0.33 | 0.43 | 0.61 (0.38 to 0.83) | yes | 0.33, 0.43, 0.57 | 0.30 |

- **By the registered lines: the real graph passes, and wiring does not show.** All five side-scrambling arms
  pass too. I expected them near zero and was wrong.
- **The measure was badly drawn, a third design fault, found only after the run.** C asks whether the net turn
  differs between the two drift directions. A player spinning at the 10-degree limit turns the same either
  way and scores C = 1: type rewire 2 does exactly that. So C does not show a heading being held.
- **Held headings tell the same story about wiring.** At the lowest gain, where no arm hits the limit except
  type rewire 2, the real graph holds 41 % of the drift; so does the weights shuffle, and the random graph
  holds 33 %. At the highest gain degree rewire 1, the random graph and the weights shuffle hold 50 to 62 %
  and the real graph holds nothing.
- **Why scrambled graphs can resist a drift at all** is not established. The standing-still map removes only
  the settled value at each heading. Any signal that depends on what the scene looks like while it moves can
  still pull the heading toward particular views, whatever the wiring.
- **So this stage does not show a motion reflex turning the player,** on the real graph or any other. The
  open-loop results of R and R2 stand as they were.
- **No rerun.** The fault is in the design, not the code, and the registration allows a rerun only for a code
  fault. Stage R4 measures the signal against a known turn with the loop open, which this fault does not touch.

### Stage X2, as read (2026-12-05)

| Arm | Held-out agreement, rounds 0 to 3 | Validation exits of 32 at T 0.75, 1.0, 1.25, 1.5 | T chosen | Final exits of 100 (95 %) | Died | Timed out | Scrambled frames, exits | Real minus this (95 %) |
|---|---|---|---|---|---|---|---|---|
| Real wiring (stage X) | 0.877, 0.907, 0.897, 0.915 | 1, 6, 12, 18 | 1.5 | 46 (36 to 56) | 49 | 5 | 0 | |
| N4, random graph | 0.889, 0.912, 0.905, 0.926 | 2, 8, 15, 12 | 1.25 | 44 (34 to 54) | 39 | 17 | 0 | 2 (−12 to 16) |
| Eye, no graph | 0.878, 0.910, 0.906, 0.917 | 2, 11, 14, 14 | 1.5 | 37 (28 to 47) | 60 | 3 | 0 | 9 (−5 to 22) |

- **N4: a random graph does.** 44 exits, within 10 of the real graph's 46. The fly's connection statistics
  are not needed. As expected.
- **Eye: by the registered line, no graph is needed.** 37 exits is 9 below 46, inside the 10-exit line by
  one. It is the lowest of the five arms, and the interval on the difference runs from −5 to 22, so a real
  shortfall of ten or so exits is not ruled out.
- **The eye arm copies the navigator as well as any graph** (0.917 at round 3, against 0.913 to 0.926). Where
  it differs is in play: it dies more (60 of 100, against 38 to 49).
- **The eye arm's temperature was a tie** on validation exits (14 at both 1.25 and 1.5), broken by progress,
  as the script's rule says.
- **Scrambled frames:** zero for both.
- **Expectation:** N4 as expected. For the eye arm I guessed 25 to 45; it is 37.
- **X3 with N4** (descending neurons only): 0.805 linear, 0.873 with the 256-unit head, the same as N1.
- **What stages X and X2 say together:** in DOOM-x-Fly the trained head and the hand-built eye do the work.
  A graph between them, of any wiring, is worth at most a few exits in a hundred.

## Stage R4: a better-lit or wider view for the turning signal (written 2026-12-05, before it is run on any graph but `degree:99`)

The eye has been fed dark frames (mean brightness about 0.16) from a 90-degree window. A fly's turning
reflex uses wide-field motion in a lit scene. This asks whether brightening the frames or widening the view
makes the steering signal follow the turn more closely, and whether it does so more on the real graph than on
rewired ones.

### What is run (`flybot/r4_track.py`)

- **Game:** as stage R3 (Freedoom 2, MAP01 to MAP03, no monsters, the player at the start, turning only).
  Six headings a map, 60 degrees apart: 18 instances.
- **Open loop:** after 35 tics still, each instance is turned for 150 tics by a fixed, smooth random sequence
  of turn rates (standard deviation 2 degrees a tic, limited to 6), the same for every arm and input.
- **Signal:** stage R3's, the right DNp15 cell's rate minus the left's. Eye, hand-over and gain as stage R3.
- **Measure:** its correlation with the turn rate two tics earlier (stage R2's lag), each instance's own mean
  removed, pooled over instances. Intervals resample the 18 instances. Lags 0 to 6 are reported.
- **Inputs:** `plain` (as before); `norm` (each frame set to mean 0.5 and standard deviation 0.2 before the
  eye); `wide` (the game's field of view at 120 degrees, so each eye gets 60); `wide_norm` (both).
- **Arms:** real; type-and-column rewire 1; weights shuffled; type rewire 1; degree rewire 1; random. And
  `shift`, the yardstick, a plain image-shift estimate at lag 0.

### Done before this was written

- **Yardstick, 40 tics:** correlation 0.99 at 90 degrees and 0.97 at 120. The wider view is taken by the game
  (its shift per degree falls from 2.5 to 1.6 pixels) and the angle error is 0.005 degrees.
- **`degree:99`, 20 tics:** 0.10, 0.09, −0.15, −0.16 on the four inputs, every interval on a difference
  spanning zero. Too short to mean anything; it shows the path runs.
- **Stage R3 is still running and unread.** Its log so far shows the real, type-and-column and weights arms
  passing at the highest gain. Nothing of this stage has been seen on any of its arms.

### Readings

- **The stage is valid** if the yardstick is at least 0.5 at both fields of view.
- **An arm follows the turn** under an input if its correlation's interval is wholly above zero.
- **An input helps the real graph** if the real graph's correlation under it, less the same under `plain`, is
  at least 0.10 with the interval on that difference (instances resampled together) above zero.
- **The eye's input was a limit:** some input helps the real graph.
- **It was not:** none does. Then the weakness of the signal lies in the model after the eye, or in the eye
  model itself, and more input changes are not worth trying.
- **Wiring:** reported as in R3. With one cell type a scrambled graph has the right sign half the time, so
  the three scrambled arms are given whole and no "wiring shows" reading is drawn from this stage alone.
- **Expected:** `norm` helps a little or not at all, since the eye model's cells respond to contrast changes
  more than to level. `wide` is a coin toss: more of the eye is used, but the flat picture is stretched at
  its edges.

### Limits

- **The player does not move,** so there is no forward motion in the scene, unlike recorded play.
- **A per-frame normalisation removes real changes in brightness** between frames.
- **One sequence of turns, 18 instances.**
- **A second run is not allowed for a different normalisation or field of view** chosen after seeing this one.

### Cost

About 2 hours, mostly GPU. It plays the game for the first minute, so it is started from a shell.

## Stage R5: the haltere reflex (written 2026-12-05, before it is run on any graph but `degree:99`)

Halteres are the fly's gyroscopes. Their sensory neurons are known to excite the wing's b1 steering motor
neuron on the same side, directly (Fayyazuddin and Dickinson 1996). The graph holds the nerve cord, so the
same kind of test as stage R can be made for a second sense, with nothing fitted.

### What is run (`flybot/r5_halt.py`, cells from `flybot/r5_cells.py`)

- **Cells:** the 205 sensory neurons annotated as haltere (101 right, 104 left by entry nerve). The b1 motor
  neuron, one cell a side. Other wing steering motor neurons (b2, b3, i1, hg1) for description.
- **Drive:** the eye is held at stage R's grey screen; gain by stage P's rule. The haltere neurons are
  clamped: one side at 0.5 and the other at 0. Levels 0.2 and 1.0 are reported too.
- **Reading:** D = (right − left b1 with the right haltere driven) − (the same with the left driven).
  Positive means the b1 cell on the driven side is the more active.
- **Arms:** real; weights; signs; type-and-column rewires 1 and 2; and 25 scrambled graphs: degree rewires
  1 to 10, type rewires 1 to 10, random 1 to 5.
- **The real graph passes** if D at 0.5 is above 0.001 and larger than D in at least 24 of the 25 scrambled
  graphs.

### Done before this was written

- **`degree:99` gave D = +0.020,** and D was positive in all five wing motor types. Over all 118 motor types
  with one cell a side, 47 were positive and 43 negative. So on a scrambled graph one cell's sign is a coin
  toss and its size is not small, which is why the pass line compares against 25 scrambled graphs.
- **Seen in the real graph's wiring while finding the cells:** haltere sensory neurons make 581 synapses on
  b1 motor neurons in total (not looked at by side). So a response is expected; its side and sign are not known.

### Readings

- **The reflex is carried, with the recorded sign:** the real graph passes.
- **Side-specific but opposite:** D on the real graph is below −0.001 and below D in at least 24 of the 25
  scrambled graphs. A motor neuron's side here is its cell body's, and I could not confirm that b1's cell
  body lies on the side of its muscle. This outcome would most likely mean it does not.
- **Not carried:** anything else.
- **Wiring shows:** the real graph passes. The type-and-column rewires are expected to do as the real graph
  does, as in stage R; that would again mean type-level wiring is what matters.

### Limits

- **The drive is invented.** Real halteres signal rotation by the timing of spikes within each wingbeat, and
  both sides are active in flight. A steady rate on one side is a stand-in, and this is not a test of
  rotation sensing.
- **The path is one synapse long,** so this is close to a look-up of the wiring. What the run adds is whether
  the effect survives the rest of the network at one gain.
- **57 of the haltere neurons have no side in the graph's own labels,** so the type-and-column rewire treats
  them as one group.

### Cost

About 30 minutes of GPU. No game.

## Stage R4, as read (2026-12-06)

Run once, 2026-12-06, exit 0. `results/r4_track.json`. Correlation of the steering signal with the turn rate two
tics earlier, 18 instances, 95% interval over instances.

| Arm | plain | norm | wide | wide_norm | norm minus plain |
|---|---|---|---|---|---|
| Image-shift yardstick (lag 0) | 0.99 | 0.99 | 0.97 | 0.97 | |
| Real | 0.39 (0.32 to 0.47) | 0.60 (0.55 to 0.64) | 0.38 (0.34 to 0.45) | 0.56 (0.52 to 0.60) | +0.21 (0.14 to 0.26) |
| Type-and-column rewire 1 | 0.39 (0.31 to 0.48) | 0.61 (0.56 to 0.65) | 0.38 (0.34 to 0.46) | 0.56 (0.52 to 0.61) | +0.22 (0.15 to 0.27) |
| Weights shuffled | 0.39 (0.31 to 0.47) | 0.60 (0.56 to 0.63) | 0.41 (0.36 to 0.47) | 0.57 (0.54 to 0.61) | +0.21 (0.15 to 0.27) |
| Type rewire 1 | −0.02 (−0.12 to 0.08) | −0.02 (−0.12 to 0.08) | −0.02 (−0.12 to 0.08) | −0.02 (−0.12 to 0.08) | 0.00 (−0.01 to 0.00) |
| Degree rewire 1 | −0.05 (−0.15 to 0.07) | −0.07 (−0.13 to −0.01) | −0.01 (−0.14 to 0.12) | 0.01 (−0.09 to 0.10) | −0.02 (−0.12 to 0.06) |
| Random 1 | 0.11 (0.06 to 0.17) | 0.19 (0.13 to 0.24) | 0.06 (0.00 to 0.12) | 0.10 (0.04 to 0.16) | +0.07 (0.04 to 0.12) |

- **The stage is valid:** the yardstick is 0.99 and 0.97.
- **`norm` helps the real graph:** +0.21, interval above zero. So does `wide_norm` (+0.17, 0.09 to 0.23).
  `wide` alone does not (−0.01, −0.05 to 0.08).
- **The eye's input was a limit.** My expectation that `norm` would help little was wrong.
- **Wiring:** the real graph, the type-and-column rewire and the weights shuffle are indistinguishable under
  every input. The type and degree rewires do not follow the turn. The random graph follows it weakly. This is
  stage R's and R2's pattern again; no "wiring shows" reading is drawn, as registered.
- **Not registered, seen in the reported lags:** the signal lags the turn by more than two tics. On the real
  graph under `norm` the correlation is 0.60 at lag 2, 0.77 at lag 3 and 0.85 at lag 4. Lag 2 was fixed
  beforehand from stage R2 and the readings above use it.
- **The yardstick still does better** (0.99 against 0.60, or 0.85 at the best lag).

## Stage R5, as read (2026-12-06)

Run once, 2026-12-06, exit 0. `results/r5_halt.json`. D on the b1 motor neuron with the haltere neurons at 0.5.

| Arm | D |
|---|---|
| Real | +0.043 |
| Weights shuffled | +0.042 |
| Signs shuffled | +0.017 |
| Type-and-column rewires 1, 2 | +0.086, +0.071 |
| Degree rewires 1 to 10 | −0.013 to +0.007 (6 positive) |
| Type rewires 1 to 10 | −0.061 to +0.044 (5 positive) |
| Random 1 to 5 | −0.006 to +0.012 (4 positive) |

- **The real graph passes, on the line:** D is above 0.001 and larger than D in 24 of the 25 scrambled graphs.
  Type rewire 9 gave +0.044, just above it. One more such graph and it would have failed.
- **The reflex is carried, with the recorded sign.** So b1's cell body side is its muscle's side as far as
  this test can say.
- **Wiring shows, by the registered line,** and as expected the type-and-column rewires do as the real graph
  does or more (twice its D). The weights shuffle matches it. So what matters is which type connects to which
  on which side, as in stage R.
- **Not registered:** by size without sign, two scrambled graphs exceed the real one (type rewires 3 and 9).
  On the real graph D is positive for all four other wing motor types (b2 +0.024, b3 +0.043, i1 +0.014,
  hg1 +0.016); over all 118 motor types with one cell a side, 37 are above +0.001 and 12 below −0.001.
- **The limits registered stand:** the drive is invented and the path is one synapse long.

## Stage R6: the closed loop again, with a measure a spinning player cannot pass (written 2026-12-06, before it is run on any graph but `degree:99`)

Stage R3's measure was badly drawn and its frames were dark. Stage R4 showed brightened frames lift the
signal. This is a new stage with a new measure, not a rerun of R3.

### What is run (`flybot/r6_loop.py`)

- **As stage R3:** the game, maps, nine views, eye, hand-over, gain rule, DNp15 signal, standing-still map,
  35 tics still, then a drift of 2 degrees a tic for 175 tics each way, turn limit 10 degrees a tic.
- **Frames brightened** as stage R4's `norm` (mean 0.5, standard deviation 0.2), in the standing-still map too.
- **Scale:** the signal is divided by its spread in stage R4's run under `norm`, so k means the same on each graph.
- **Gains:** k = 1, 2 and 4. **k = 2 is the registered one;** there is no choosing the best.
- **Each trial is run with the fly's sign and with the sign reversed.**
- **Measure:** held = 1 − |net turn over the drift| / 350 degrees, the mean over a view's two drift
  directions, then over the nine views; 95 % interval resampling views.
- **Arms:** real; type-and-column rewire 1; weights shuffled; type rewire 1; degree rewire 1; random 1 (the
  six with a spread from R4). And `shift`, the yardstick, at unit gain.

### Done before this was written

- **Yardstick, full size:** held 0.52 with its sign and −3.80 reversed.
- **`degree:99`, one view, 60 tics:** held −0.01, −0.01, 0.08 at the three gains and 0.01, 0.05, 0.04
  reversed. It fails.
- **Seen:** all of R3 and R4. From R4 the real graph's signal is about 0.3 of its spread for each degree a tic
  of turning, so k = 2 should give a loop gain near 0.6 and a held share near 0.4. The signal lags by about
  four tics, so a loop gain much over 1 will oscillate, which is why the gains are lower than R3's.

### Readings, all at k = 2

- **Valid:** the yardstick holds at least 0.3 and its reversed value is below zero.
- **An arm holds the heading** if held is at least 0.2 with its interval above zero.
- **It holds it by responding to motion** if it holds the heading, held reversed is below zero, and the
  interval on held minus held reversed is above zero.
- **The reflex works in the game:** the real graph holds the heading by responding to motion.
- **Holding with either sign** (held reversed above zero) is the pull toward particular views that R3
  suspected, not a motion reflex.
- **A motion reflex of the wrong sign:** the reversed loop meets the lines and the fly's sign does not. On a
  scrambled graph that is a coin toss.
- **Wiring:** reported whole for the three side-scrambling arms. "Wiring shows, by side and type" only if the
  real graph passes and none of the three holds by motion with the fly's sign.
- **Expected:** the real graph, type-and-column rewire and weights shuffle hold 0.3 to 0.45 by motion. The
  type and degree rewires hold nothing. The random graph, which followed the turn weakly in R4, holds about 0.1.

### Limits

- **One cell type, three maps, one position a map, the player only turns.**
- **Rerun only for a code fault.** The stop rule applies to this stage on its own.

### Cost

About 2 to 2.5 hours for seven arms. It plays the game, so it starts from a shell with a placeholder task.

## Stage R7: smell and wind on one antenna (written 2026-12-06, before it is run on any graph but `degree:99`)

Flies turn toward the antenna that smells an attractive odour more strongly (Borst and Heisenberg 1982;
Gaudry and others 2013). DNa02 is a descending neuron that turns the fly to its own side. As in stage R5,
this drives one side's sensory neurons and reads a known output, with nothing fitted.

### What is run (`flybot/r7_sense.py`, cells from `flybot/r7_cells.py`)

- **Cells, side by entry nerve:** `smell`, the 2,228 olfactory receptor neurons with a side (1,344 right, 884
  left; 411 more have none and are left out); `co2`, the 55 of type ORN_V among them; `wind`, 335 neurons of
  Johnston's organ types C and E (132 right).
- **Drive and reading:** as R5. One group on one side clamped at 0.5, everything else in the three groups at
  0; eye at grey. D = (right − left DNa02 with the right side driven) − (the same with the left driven).
  Positive means DNa02 on the driven side is the more active: a turn toward the smell.
- **Arms:** as R5: real; weights; signs; type-and-column rewires 1 and 2; 25 scrambled graphs.
- **The real graph passes for `smell`** if D at 0.5 is above 0.001 and larger than D in at least 24 of the 25
  scrambled graphs.

### Done before this was written

- **`degree:99`:** D on DNa02 was −0.017 for smell, −0.0005 for CO2 and +0.015 for wind. Over 384 descending
  types with one cell a side, smell gave 187 positive and 185 negative. A coin toss, as in R5.
- **Not looked at:** the real graph's wiring from these cells, or any arm of this stage.

### Readings

- **Turning toward a smell is carried:** the real graph passes for `smell`.
- **Side-specific but away:** D below −0.001 and below D in at least 24 of 25 scrambled graphs.
- **Not carried:** anything else.
- **`co2` and `wind` are description only.** Flies avoid CO2, and turn upwind, but I know no recorded result
  that says which way driving one antenna's neurons of these kinds should turn the fly. Their D and rank among
  the scrambled graphs are reported with no pass line.
- **Expected:** not carried. Most smell neurons send branches to both sides of the brain, the known
  difference between sides is in how strongly synapses release and not in their number, and the path to DNa02
  is several synapses long. I put a pass at one in four.

### Limits

- **The drive is invented:** every smell neuron of one side at once is no real odour. More right cells than
  left have a known side, which changes the size of each half of D but not what its sign means.
- **A fail does not show the wiring lacks it,** only that this model at one gain does not carry it.
- **If it passes,** a later stage could put a smell at the exit of a map and let it steer. Not before.

### Cost

About 15 minutes of GPU. No game.

## Stage R7, as read (2026-12-06)

Run once, exit 0. `results/r7_sense.json`. D on DNa02 at 0.5.

| Group | Real | Weights | Signs | Type-and-column 1, 2 | 25 scrambled graphs | Real is larger than |
|---|---|---|---|---|---|---|
| Smell | +0.0016 | 0.0000 | −0.0006 | 0.0000, 0.0000 | −0.055 to +0.074 (15 positive) | 17 of 25 |
| CO2 | +0.00005 | 0.00001 | 0.00001 | 0.0000, 0.0000 | −0.002 to +0.003 | 17 of 25 |
| Wind | +0.0023 | +0.0005 | +0.0004 | +0.0016, +0.0005 | −0.015 to +0.008 | 20 of 25 |

- **Turning toward a smell is not carried.** D is above the 0.001 floor, with the recorded sign, but it is
  larger than only 17 of the 25 scrambled graphs; the line was 24. As expected.
- **The effect is tiny on every graph that keeps types and sides** (real, weights shuffle, type-and-column
  rewires: 0.002 or less), and up to forty times larger, of either sign, on scrambled graphs. So the real
  wiring is close to balanced between the two sides for this drive, which fits smell neurons branching to both.
- **CO2 and wind,** description only: the same picture.
- **So a smell at a map's exit would steer nothing in this model,** and that later stage is not built.
- **The limits registered stand.** This does not show the fly's wiring lacks the reflex.

## Stage R6, as read (2026-12-10)

Finished 2026-12-08 at 10:01, exit 0, on its third start (see the notebook: the first two died without an
error, during the system trouble around the reboot, before any graph arm was written). `results/r6_loop.json`.
Held at k = 2 (95 % interval over the nine views); held reversed is the same with the sign flipped.

| Arm | Held | Held reversed | Held at k = 1, 4 | Holds by motion |
|---|---|---|---|---|
| `shift` yardstick (unit gain) | 0.52 | −3.80 | | yes |
| **Real** | 0.57 (0.55 to 0.59) | −1.67 | 0.44, 0.62 | yes |
| Type-and-column rewire 1 | 0.52 (0.51 to 0.53) | −1.65 | 0.42, 0.19 | yes |
| Weights shuffled | 0.59 (0.59 to 0.60) | −1.54 | 0.46, 0.68 | yes |
| Type rewire 1 | −0.29 | −0.26 | −0.01, −1.49 | no |
| Degree rewire 1 | −0.01 | +0.04 | −0.01, 0.01 | no |
| Random 1 | 0.33 (0.25 to 0.41) | −0.31 | 0.13, 0.47 | yes |

- **Valid:** the yardstick holds 0.52 and spins with the sign reversed.
- **The reflex works in the game.** The real graph holds 57 % of an imposed drift by responding to motion,
  with nothing fitted, and speeds the drift when its sign is reversed.
- **By the registered line, wiring does not show:** the random graph also holds the heading by motion. The
  type and degree rewires do not.
- **Expectations:** real, type-and-column and weights shuffle held more than the 0.3 to 0.45 I expected. The
  random graph held 0.33 against my 0.1. The type and degree rewires held nothing, as expected.
- **Not registered, computed after reading:** real minus random at k = 2 is +0.24 (0.16 to 0.32, views
  resampled in pairs), higher on all nine views. Real minus type-and-column rewire is +0.05 (0.02 to 0.07);
  real minus weights shuffle −0.03 (−0.04 to −0.01). The random graph's hold varies by view (0.13 to 0.49);
  the real graph's does not (0.51 to 0.61).
- **Not registered:** the type-and-column rewire falls to 0.19 at k = 4 and hits the turn limit on 66 % of
  reversed tics; the real graph and weights shuffle do not fall. Likely oscillation from the signal's lag.
- **Added 2026-12-31, after an outside review:** "nothing fitted" means no trained readout. The signal's settled value is
  looked up at the player's true heading each tic, and the signal is divided by its own spread. The yardstick's 0.52 is
  set by its gain of 1: smoothed and at gain 8 it holds 0.86 (`results/r6_yardstick.json`, not registered), so real
  against yardstick is not a fair comparison. No registered line used it.

## Stage R8: the real graph against five random graphs in the game (written 2026-12-10, before random graphs 2 to 5 are run on anything)

Stage R6 found the real graph holding the heading by 0.24 more than one random graph, but that comparison
was made after the reading. This asks it beforehand, against five random graphs.

### What is run (`flybot/r8_run.sh`)

- **Spread:** random graphs 2 to 5 have no spread yet. Each is first run in stage R4's open-loop harness
  (`flybot/r4_track.py`), unchanged, and its spread under `norm` taken from there, as R6 took the others'.
- **Loop:** stage R6's script, unchanged but for reading the extra spreads: `shift`, real, random 1 to 5.
  Real and random 1 are run again so all arms share one run.
- **Measure:** held at k = 2, per view, as R6.
- **The real graph beats the random network** if, for each of the five random graphs, real minus that graph
  (nine views resampled in pairs, 2,000 draws, 95 %) has its interval above zero.
- **It does not** otherwise. If one or more random graphs match or beat it, the count is reported.
- **Valid** if the yardstick holds at least 0.3 with its reversed value below zero, as R6.
- **Check:** real and random 1 should repeat R6's 0.57 and 0.33 within 0.02. If not, the run is not read and
  the cause is found first.

### Already seen

- **R6 in full,** including random 1 (0.33 at k = 2, varying by view from 0.13 to 0.49) and the unregistered
  real minus random 1 (+0.24, 0.16 to 0.32).
- **Random graphs 2 to 5:** nothing, in any stage. In R4, random 1 followed the turn at 0.19 under `norm`
  against the real graph's 0.60.

### Expected

Random graphs hold between 0 and 0.45, varying by view. A random graph keeps neither side nor type, so it
has the right sign about half the time; those with the wrong sign will hold nothing or less than nothing.
I put a pass at about 60 %: the real graph beat random 1 on every view, but one random graph in five may
well do as well on its own views.

### Limits

- **This compares with random graphs only.** Graphs that keep each cell's type and side are already known to
  match the real one (R6), so a pass says the real wiring beats random wiring, not that its detail matters.
- **One cell type, three maps, one position a map, the player only turns.**
- **Rerun only for a code fault.** The stop rule applies.

### Cost

About 25 minutes for the spreads and 2.5 hours for the loop, if it runs at R6's speed. Queued in the shared
`gpu` group on Andrew's instruction (2026-12-10), not started from a shell; the smoke test measures whether
pueue slows the game, as a sibling project found.

## Stage L: looming again, with a fairer hand-over and a finer gain search (written 2026-12-10, before it is run on any graph but `degree:99`)

Stage P ended under the stop rule with looming failed (LPLC2 responded to darkening, not growth). An outside
review (notebook, 2026-12-10) found two faults in the model that stage P could not see: L1 and L2 were held
at 0 throughout, and one scale for all eye types squeezed some types (T4d's range a third of T4a's). It also
found the power-of-two gain grid gives graphs different gains near the edge. This is a new stage with a
changed model, not a third run of P. Andrew asked to keep going (2026-12-10).

### What is run (`flybot/l_stage.py`)

- **Stimuli, cells, readings and the deep hand-over:** stage P's (`ext/runs/p/eye_fx.npz`, `p_stage.run_arm`).
- **Hand-over, new:** rate = clip(0.25 + 0.25 × (v − grey) / sd, 0, 1), with grey and sd each type's own
  (grey the mean over the 10 steps before each stimulus, sd over the stimulus period). Every type sits at 0.25
  under grey. Set before any run, not tuned.
- **Gain, new grid:** stage P's rule (largest gain at which the graph settles under grey) on 2^(i/8) from 0.25
  to 64, not powers of two.
- **Arms:** real; type-and-column rewires 1 and 2; weights; signs; type rewires 1 and 2; degree rewires 1 and
  2; random 1. The type-and-column rewire does move LPLC2's inputs (185 cells), so it is a real control here.

### Readings

- **L3, looming:** LPLC2, growing disc against a disc that only darkens, over the 5 spots. Passes if the
  median index is above 0.1 and over 60 % of responding cells prefer growth (stage P's second-run line).
- **L4:** both DNp01 cells prefer growth to darkening. Reported, nothing gated.
- **L2:** at least 5 of the 6 HS cells prefer back to front. Reported.
- **Wiring shows for looming** if the real graph passes L3 and its index is above every other arm's.
- **If L3 passes on the real graph,** a later stage reruns R6's loop with this hand-over and gain rule, to be
  registered then. **If it fails,** looming is closed in this model and the write-up says so.
- **Expected:** a fail. In stage P the type rewires and weights shuffle did no worse than the real graph, which
  suggests the rate model, not the eye's scaling, is what loses looming. I put a pass at one in five.

### Already seen

- **All of stage P.** On `degree:99`: gain 5.66 (it settled at 5.19 and 5.66, not at 6.17), L1 and L2 now 7 %
  of steps at 0 instead of 100 %, every type under 15 % at 0 and under 3 % at 1; LPLC2 index −0.02 with 38 %
  preferring growth; DNp01 not responding. 93 s.

### Limits

- **The 0.25 baseline and 0.25 span are choices,** fixed here once.
- **The finer grid puts every graph closer to its edge of stability,** where it is slowest to settle. That
  is the same for every arm.
- **Rerun only for a code fault.** The stop rule applies.

### Cost

About 93 s to 10 minutes a graph, 10 graphs: up to an hour of GPU. To start after R8, when released.

## Stage R8, as read (2026-12-13)

Run 2026-12-13 from 10:31 to 22:09. Python died without an error twice (see the notebook); graphs already
written were kept and the rest were run again with the code unchanged. Results: `results/r8_spread.json`,
`results/r8_loop.json`; the reading `results/r8_reading.json`. Held at k = 2 (95 % interval over the nine views).

| Arm | Held | Held reversed | Held at k = 1, 4 | Real minus this graph | Real higher on |
|---|---|---|---|---|---|
| `shift` yardstick (unit gain) | 0.52 | −3.80 | | | |
| **Real** | 0.57 (0.55 to 0.59) | −1.67 | 0.44, 0.62 | | |
| Random 1 | 0.33 (0.25 to 0.42) | −0.30 | 0.13, 0.45 | +0.24 (0.15 to 0.31) | 9 of 9 views |
| Random 2 | −0.39 (−0.55 to −0.24) | +0.07 | −0.16, −0.67 | +0.96 (0.81 to 1.12) | 9 of 9 |
| Random 3 | 0.16 (0.11 to 0.24) | −0.07 | 0.07, 0.30 | +0.41 (0.34 to 0.46) | 9 of 9 |
| Random 4 | −0.48 (−0.57 to −0.39) | −0.79 | −0.11, −1.40 | +1.05 (0.96 to 1.13) | 9 of 9 |
| Random 5 | 0.17 (0.15 to 0.18) | −0.14 | 0.10, 0.28 | +0.40 (0.39 to 0.42) | 9 of 9 |

- **Valid:** the yardstick holds 0.52 and spins with the sign reversed (−3.80).
- **Check passed:** real 0.569 (R6 0.569) and random 1 0.333 (R6 0.329), within 0.02.
- **Pass: the real graph beats the random network.** Real minus each of the five random graphs has its
  interval above zero, and the real graph holds more on all nine views against every one.
- **Expectations:** I put a pass at about 60 %. Random graphs held −0.48 to 0.33, below my 0 to 0.45; two
  held less than nothing (they turn the player the wrong way). Only random 1, the one already seen in R6,
  holds by motion.
- **What it says:** the real wiring carries a usable motion reflex that random wiring of the same size
  mostly does not. Per the limits above, it does not say the detail of the wiring matters: graphs keeping
  each cell's type and side matched the real one in R6.
- **Not registered:** the start scenes animate (6 % of MAP01's pixels, 11 % of MAP03's, MAP02's almost
  none), and the game runs on through every arm, so each arm saw them at a different moment. Real and
  random 1 repeated R6 to within 0.004 all the same.
- **Added 2026-12-31, after an outside review:** the intervals cover views, not random graphs. Coming first of six happens
  one time in six by luck. The pass stands as registered, but it is thin evidence about random graphs in general.

## Stage L, as read (2026-12-15)

Run 2026-12-15 from 02:39 to 02:54 (task 1658, `gpu` group, one graph per process), exit 0, on the code with the
speed-ups merged (checked identical on the real graph beforehand; notebook, 2026-12-14). `results/l_stage.json`.
LPLC2: growing disc against a disc that only darkens, over the 5 spots.

| Arm | Gain | LPLC2 index (growth vs dim) | Share preferring growth | LPLC2 growth / dim / recede (mean) | DNp01 preferring growth | HS preferring back |
|---|---|---|---|---|---|---|
| **Real** | 4.36 | 0.00 | 37 % | 0.0055 / 0.0090 / 0.0011 | 1 of 2 | 6 of 6 |
| Type-and-column rewire 1 | 4.76 | −0.21 | 20 % | 0.0073 / 0.0116 / 0.0029 | 0 of 2 | 6 of 6 |
| Type-and-column rewire 2 | 4.76 | −0.22 | 14 % | 0.0070 / 0.0114 / 0.0031 | 0 of 2 | 6 of 6 |
| Weights shuffled | 1.41 | 0.00 | 68 % | 0.0014 / 0.0004 / 0.0025 | 0 of 2 | 6 of 6 |
| Signs shuffled | 4.36 | 0.00 | 51 % | 0.0053 / 0.0055 / −0.0033 | 1 of 2 | 6 of 6 |
| Type rewire 1 | 4.00 | −0.20 | 19 % | 0.0057 / 0.0092 / 0.0037 | 0 of 2 | 6 of 6 |
| Type rewire 2 | 4.76 | −0.27 | 13 % | 0.0065 / 0.0116 / 0.0037 | 0 of 2 | 6 of 6 |
| Degree rewire 1 | 5.66 | −0.01 | 45 % | 0.0101 / 0.0121 / −0.0115 | 0 of 2 | 6 of 6 |
| Degree rewire 2 | 5.66 | −0.10 | 36 % | 0.0092 / 0.0124 / −0.0130 | 0 of 2 | 4 of 6 |
| Random 1 | 5.19 | 0.00 | 53 % | 0.0004 / 0.0017 / 0.0028 | 1 of 1 responding | 3 of 6 |

- **L3 fails on the real graph:** median index 0.00 (line: above 0.1) and 37 % of responding cells preferring
  growth (line: over 60 %). As in stage P, LPLC2 responds more to a darkening disc than to a growing one.
- **Wiring does not show for looming:** the real graph fails L3; no arm passes it. The weights shuffle has the
  largest share (68 %) on responses a fifth the size of the real graph's.
- **L4 (reported):** one of the two DNp01 cells prefers growth on the real graph. **L2 (reported):** all 6 HS
  cells prefer back on the real graph, and on every arm that keeps types; degree rewire 2 and random 1 do not.
- **Per the registration, looming is closed in this model.** Fixing L1 and L2 and the eye's scaling did not
  bring it back, which points at the rate model or the readout, not the hand-over.
- **Expectations:** a fail, as expected (I put a pass at one in five).
- **Not registered:** the real graph is the only type-keeping arm whose LPLC2 does not lean towards dimming
  (index 0.00 against −0.20 to −0.27 for the four type-keeping rewires). Not tested and not claimed.

## Stage S: a screen for readouts where wiring detail could show (written 2026-12-15, before it is run on any graph but `degree:99`)

Andrew asked for a game test that graphs keeping each cell's type and side ought to fail. Why they have matched
the real graph so far (measured 2026-12-15, not a result): the type-and-column rewire moves 56 % of all
connections, but none of those into DNp15 and 22 % of those into its inputs. 63 % of DNp15's 415 input cells
are the only cell of their type on their side, so no type-and-side rewire can move their inputs. The reflex runs
from the handed-over motion cells through such one-a-side cells (the HS cells) to DNp15, so DNp15 cannot show
wiring detail. Two steps up, the median type has 43 cells a side and about half of their inputs are moved. A
readout carried through such types could show it. Which readouts those are is not known, so this stage screens
for them, and a later stage (S2) tests the ones picked on maps the screen never sees.

### What is run (`flybot/s_screen.py`)

- **Harness:** stage R4's open loop, `norm` input only, on **MAP01 only**, 12 headings 30° apart, R4's random
  turn rates (redrawn for 12 instances), 35 still tics, 150 turning tics.
- **Readouts:** every descending-neuron type with exactly one cell a side (384). Signal: right rate minus left.
- **Measure:** correlation with the turn rate, R4's measure, at lags 0 to 6; spread of the signal.
- **Arms:** real; type-and-column rewires 1 and 2; random 1.

### Selection rule (`flybot/s_select.py`, fixed here)

At lag 2 (R2's lag). s is the sign of the real graph's correlation, c its size; other arms are taken in the real
graph's direction. A readout is a candidate if c ≥ 0.3, c minus each type-and-column rewire ≥ 0.15, and c minus
the random graph ≥ 0.15. Up to three candidates are picked, largest gap over the better rewire first.

### What follows

- **If any are picked,** stage S2 is registered with them before it runs: R6's closed loop, the picked readouts
  in place of DNp15 (sign s, each graph's own spread from this screen), on **MAP02 and MAP03 only**, against
  fresh seeds (type-and-column rewires 3 to 5, and random graphs). Nothing about S2 is fixed here beyond that.
- **If none are picked,** the answer for now is that no descending neuron in this model carries the turn
  through wiring that a type-and-side rewire breaks, under this harness. Written up as such.
- **This stage passes or fails nothing.** It is a screen; its picks are hypotheses.

### Expected

Smoke test on `degree:99` with 20 tics: the best of 384 readouts reached |0.40| by chance. With 150 tics chance
values will be smaller but, over 384 readouts, a few may clear the rule by luck; S2 on unseen maps is the guard.
I put at least one pick at about 50 %, and an S2 pass, if it comes to that, at about 25 %.

### Limits

- **One map, one input, open loop.** A readout that tracks the turn here may not steer in a closed loop.
- **Only one-a-side descending neurons:** types with several cells a side are left out.
- **The thresholds (0.3, 0.15, three picks) are choices,** fixed here once.

### Cost

About 30 s a graph for 20 tics on the smoke test; a few minutes a graph at 150 tics; 4 graphs. Under 20
minutes. Queued in the `gpu` group.

## Stage S, as read (2026-12-16)

- **Ran:** task 1673, 14:27 to 14:31 on 2026-12-16; real, type-and-column rewires 1 and 2, random 1; MAP01, 12
  headings. About 65 s a graph.
- **No readout picked.** 45 of the 384 descending-neuron pairs track the turn on the real graph at |c| >= 0.3; none
  beats both type-and-column rewires by 0.15. The largest margin over the better rewire among real's top 10 is
  DNge006's 0.06. The strongest readouts are matched or beaten by the rewires: DNp15 0.606 against 0.605 and 0.605,
  DNg41 0.591 against 0.601, DNa07 0.536 against 0.615. Random 1 is far below on all of them (0.21, 0.21, −0.38).
- **Reading, as registered:** no descending neuron in this model carries the turn through wiring that a
  type-and-side rewire breaks, under this harness. S2 is not run.

## Stage R7b: single smell channels, food and pheromone (written 2026-12-17, before it is run on any graph but `degree:99`)

Reopened at Andrew's request after the project closed, for this stage only. R7 drove every smell neuron on one
antenna at once, which mixes attractive and aversive channels. Flies are attracted to vinegar through a few
glomeruli, DM1 and VA2 among them (Semmelhack and Wang 2009), and to food marked with the pheromone cVA, sensed
through Or67d and glomerulus DA1, more than to either alone (Bartelt and others 1985; Das and others 2017). This
stage drives those channels alone and together, and reads the same output as R7.

### What is run (`flybot/r7_sense.py --cells r7b_cells.npz`, cells from `flybot/r7b_cells.py`)

- **Cells, side by entry nerve, as R7:** `food`, the 148 ORNs of DM1 and VA2 with a side (80 right); `cva`, the
  156 of DA1 (105 right); `both`, the two together (304, 185 right); `fly`, the 88 of VA1v (73 right), another
  fly-odour channel, description only.
- **Drive and reading:** as R7. One group on one side clamped at 0.5 (also 0.2 and 1.0), the other groups' cells at
  0, eye at grey. D on DNa02 = (right − left with the right side driven) − (the same with the left driven);
  positive is a turn toward the driven side. The gain is chosen by the same rule as R7.
- **Arms:** as R7: real; weights; signs; type-and-column rewires 1 and 2; 25 scrambled graphs (degree 1 to 10,
  type 1 to 10, random 1 to 5).
- **The real graph passes for a group** if D at 0.5 is above 0.001 and larger than D in at least 24 of the 25
  scrambled graphs. Registered for `food` and `both`.

### Done before this was written

- **`degree:99`, a smoke test:** D on DNa02 was −0.010 for food, −0.015 for cVA, −0.024 for both and −0.001 for
  VA1v. Over 384 descending types with one cell a side, food gave 146 above the floor and 132 below. A coin toss.
- **Not looked at:** the real graph's connectivity from these cells, or any arm of this stage. R7's result is
  known: every arm keeping types and sides was near 0 (0.002 or less), and scrambled graphs reached ±0.07.

### Readings

- **Food attraction is carried:** the real graph passes for `food`.
- **The combination is carried:** the real graph passes for `both`. Two lines are tested, so one pass by chance
  has a chance of about 2 in 25.
- **Side-specific but away:** D below −0.001 and below D in at least 24 of 25 scrambled graphs.
- **Not carried:** anything else.
- **`cva` and `fly` are description only.** cVA alone attracts or repels by sex and context, so no sign is
  registered.
- **Expected:** not carried, at about one in five for either. Two things the fly is known to use are not in this
  model. The side is read from stronger transmitter release on the near side (Gaudry and others 2013), not
  from more synapses, and this model weights by synapse count. And the boost from food and pheromone together runs
  partly through electrical synapses in the antennal lobe, which the connectome does not include. R7 also showed
  the real graph near balanced between sides.

### Limits

- **The drive is invented,** as in R7: one channel clamped at a level on one side, no odour plume and no
  receptor dynamics.
- **Unequal sides:** DA1 and VA1v have far more right cells with a known side than left. This changes the size
  of each half of D, not what its sign means.
- **A fail does not show the connectome lacks it,** only that this model at one gain does not carry it.

## Stage R7b, as read (2026-12-17)

Task 1707, 18:29 to 19:21, wrote 25 of 30 arms and then died with exit 133 and no message while on the random
graphs. Task 1708 wrote random 1 and 2 and stopped again with no message; task 1709 ran random 3 to 5 one
process each, exit 0. These are crashes, not results, so the stop rule does not count them. Every arm written is
kept as written. `results/r7b_sense.json`. D on DNa02 at 0.5.

| Group | Real | Weights | Signs | Type-and-column 1, 2 | 25 scrambled graphs | Real is larger than |
|---|---|---|---|---|---|---|
| Food (DM1, VA2) | +0.0001 | 0.0000 | −0.0002 | +0.0002, 0.0000 | −0.031 to +0.007 (11 positive) | 18 of 25 |
| Both (food and cVA) | +0.0003 | 0.0000 | −0.0001 | +0.0014, 0.0000 | −0.040 to +0.006 (10 positive) | 16 of 25 |
| cVA (DA1) | +0.0002 | 0.0000 | +0.0001 | +0.0004, 0.0000 | −0.009 to +0.006 | 19 of 25 |
| VA1v | −0.0001 | 0.0000 | +0.0004 | 0.0000, 0.0000 | −0.006 to +0.002 | 9 of 25 |

- **Food attraction is not carried. The combination is not carried.** Real D is below the 0.001 floor for both
  (it stays below at drive 1.0: 0.0002 and 0.0006), and larger than only 18 and 16 of the 25 scrambled graphs;
  the line was 24. As expected.
- **Not side-specific away** either: no group is below −0.001.
- **Description:** the sign on the real graph is toward the driven side at every level for food, cVA and both,
  and the combination is about three times food alone. Over the 384 one-a-side descending types, `both` gives 66
  above the floor and 20 below. Against the ten type rewires, which keep path lengths (R7's caveat), real is
  larger than 9 of 10 for food and 7 of 10 for both. Type-and-column rewire 1 gives more than the real graph for
  both (0.0014). All of it is far too small to steer anything.
- **As in R7, every graph that keeps types and sides is near balanced between the two sides;** scrambled graphs
  make asymmetries up to a hundred times larger, of either sign.
- **The limits registered stand.** The model has neither the near-side release difference nor electrical
  synapses, so this does not show the fly's connectome lacks the behaviour.
- **Closed again,** with this stage read. The smell-at-the-exit stage stays unbuilt.

## Stage R7c: near-side release, and odour-gated wind steering (written 2026-12-17, before it is run on any graph but `degree:99`)

Reopened again at Andrew's request, for this stage only, after an outside note on R7b. Two things flies use for
smell, and that R7 and R7b left out, are added, each by one rule applied to every graph alike.

- **Near-side release.** An ORN releases about 40 % more transmitter from its branch on its own side of the
  brain than from its crossing branch, and flies use that difference to turn toward an odour (Gaudry and others
  2013). A connectome has synapse counts, not release, so R7 and R7b had no way to see it.
- **Odour-gated upwind turning.** Flies mostly track odour by turning upwind when they smell it, and by casting
  when they lose it, not by comparing the two antennas (for example Álvarez-Salvado and others 2018).

### What is run (`flybot/r7c_sense.py`)

- **Test A, release:** every connection from an ORN (R7's 2,228 `smell` cells, side by entry nerve) onto a
  receiver on the ORN's own side has its value multiplied by 1.4, on every graph (on `degree:99` that is about
  105,000 connections). The gain is then picked by stage R's rule. Drive and reading as R7b: one group on one
  side, D on DNa02 at 0.5. Groups `food` (DM1, VA2) and `both` (with DA1) are registered; `cva` and `smell` (every
  ORN) are description.
- **Test B, gating:** release rule off. Wind neurons (Johnston's organ C and E, R7's `wind`) on one side at 0.5,
  with and without the food ORNs on both sides at 0.5. D_wind as R7's D, for wind; gating
  G = |D_wind with odour| − |D_wind without|, on DNa02. No sign is registered for the wind turn itself (R7).
- **Arms:** as R7: real; weights; signs; type-and-column rewires 1 and 2; 25 scrambled graphs (degree 1 to 10, type
  1 to 10, random 1 to 5). Each arm in its own process, after R7b's crashes.

### Pass lines

- **A, food:** real D above 0.001 and larger than D in at least 24 of the 25 scrambled graphs, each with the
  release rule.
- **A, both:** the same, for `both`.
- **B:** real G above 0.001 and larger than G in at least 24 of the 25 scrambled graphs.
- Three lines are tested, so one pass by chance has a chance of about 3 in 25.

### Done before this was written

- **`degree:99`, a smoke test:** test A gave D on DNa02 of −0.013 (food), −0.027 (both), −0.015 (cVA), −0.015 (every
  ORN); over 384 descending pairs food was 156 above the floor and 136 below. Test B gave D_wind 0.0148 without
  odour and 0.0143 with, G −0.0004; over 384 pairs, 19 above the floor and 18 below.
- **Known:** R7b on the real graph, with no release rule: food +0.0001, both +0.0003, sign toward the smell.
- **Not looked at:** any other arm of this stage, or the real graph's paths from these cells.

### Readings

- **Release carries attraction:** A passes for food or both. Then the connectome, past the first synapse, keeps a
  side difference better than scrambled graphs that get the same rule.
- **Odour gates wind steering:** B passes.
- **Side-specific but away** (A) or **odour suppresses wind steering** (B): the mirror lines, below −0.001 and
  below at least 24 of 25.
- **Not carried:** anything else.
- **Description:** D with the rule against R7b's D without it, on each type-keeping arm; DNa01; counts over all
  384 descending pairs.
- **Expected:** A, a pass at about one in four. The rule puts the side difference in at the first synapse, and
  the real graph keeps the antennal lobe's same-side projection neurons, but the path to DNa02 is several
  synapses long and R7 found every type-keeping graph near balanced. B, a pass at about one in eight: gating
  in the fly is thought to run through the lateral horn and the central complex, and a rate model with one gain
  may not combine two inputs that way.

### Limits

- **1.4 is taken from one study's measurement,** on PNs, and applied to every ORN target on the near side.
  It is not tuned; no other value is run.
- **No plume, no time:** both drives are steady clamps. Casting and surging need an odour that comes and goes,
  which this stage does not test.
- **One male fly** (README limits).
- **A fail does not show the connectome lacks it,** only that this model at one gain does not carry it.

## Stage R7c, as read (2026-12-18)

Task 1710 (2026-12-17, 19:50 to 20:03) wrote 13 arms; the other 17 failed to start because Homebrew's Python 3.13,
which the venv points at, was removed from the machine at 20:03:43 (not by this project). After it was restored,
task 1720 (2026-12-18, 09:53 to 10:13, in the shared `gpu` group) ran the 17, all exit 0. `results/r7c_sense.json`.

**Test A, near-side release.** D on DNa02 at 0.5, every graph with the release rule (117,480 connections on the
real graph).

| Group | Real | R7b real, no rule | Weights | Signs | Type-and-column 1, 2 | 25 scrambled graphs | Real is larger than |
|---|---|---|---|---|---|---|---|
| Food | +0.00003 | +0.00011 | +0.00002 | −0.00027 | +0.00003, 0.00000 | −0.031 to +0.007 | 15 of 25 |
| Both | +0.00007 | +0.00034 | +0.00010 | −0.00013 | +0.00007, 0.00000 | −0.039 to +0.009 | 17 of 25 |
| cVA | +0.00005 | +0.00019 | +0.00008 | +0.00015 | +0.00004, 0.00000 | −0.008 to +0.009 | 18 of 25 |
| Every ORN | +0.00031 | | +0.00033 | −0.00130 | +0.00031, +0.00614 | −0.058 to +0.137 | 15 of 25 |

**Test B, odour gating,** no release rule. Real: D_wind 0.00229 without odour, 0.00225 with; G −0.00004. Weights
and signs 0.00000; type-and-column −0.00155 and −0.00049; scrambled −0.003 to +0.002; real larger than 18 of 25.

- **A, food: not carried. A, both: not carried. B: not carried.** Every registered value is below the 0.001
  floor and far from the 24-of-25 line. As expected for B; A was put at one in four.
- **The release rule made the real graph's turn smaller, not larger.** With more drive from the ORNs, the
  gain rule (the largest gain at which the network settles under grey) picked 1 on the real graph against 2
  without the rule, and at the lower gain every D shrank about fourfold. The sign is still toward the smell at
  every level. That is the gain rule working as written; no other gain was run.
- **Description:** against the ten type rewires only, real is larger than 8 of 10 in every group. Over the 384
  descending pairs, `both` gives 33 above the floor and 3 below. Odour alone, on both sides, barely moves DNa02
  (−0.00017). In the type-and-column rewires, odour removes the wind turn rather than adding to it.
- **The limits registered stand.** Steady clamps, one gain rule, one male fly. A fail does not show the
  connectome lacks either behaviour.

## Stage SP: the same tests in a spiking model (written 2026-12-18, before it is run on any graph but `degree:99`)

Added at Andrew's request ("we did only test one model so far"). Every stage so far used one rate model. This
stage repeats stage R's turn test and R7b's two smell tests in a leaky integrate-and-fire model, the kind used on
the whole fly connectome by Shiu and others (2024), with their published constants. Nothing is tuned.

### What is run (`flybot/sp_stage.py`, simulator `flybot/spike.py`)

- **Model:** V_rest = V_reset = −52 mV, threshold −45 mV, membrane 20 ms, synapse 5 ms, refractory 2.2 ms,
  delay 1.8 ms, 0.275 mV per synapse times the consensus transmitter's sign (stage R's signs), step 0.1 ms. Raw
  synapse counts, no division by input count, and no gain: the constants replace the gain rule, the same on
  every graph.
- **Drive:** stage R's eye hand-over cells and R7b's ORNs fire as Poisson processes at their clamp value times
  200 Hz. 0.5 s of grey with nothing driven first, then stage R's 2.5 s clips. Conditions: grey; stage R's
  turn right and turn left; R7b's `food` and `both` ORNs on one side at 0.5. 8 trials each; every condition in a
  trial shares its random numbers.
- **Reading:** a cell's response is its rate from 0.1 s after onset to the end, minus the 0.1 s before onset, in
  Hz. D as stage R and R7b, the mean over the 8 trials, with its standard error. A D counts as having a sign
  when it is beyond 1 Hz and beyond twice its standard error.
- **Arms:** real; weights; signs; type-and-column rewires 1 and 2; 25 scrambled graphs (degree 1 to 10, type 1
  to 10, random 1 to 5). One process each, about 4 minutes each, in the shared `gpu` group.

### Pass lines

- **Activity check, before anything is read:** on the real graph, grey activity must lie between 0.1 and 30 Hz
  averaged over free cells, with under 1 % of them above 100 Hz. If not, the run is void (the model, not the
  wiring, has failed) and counts as a failed run.
- **Turn (stage R again):** an arm turns if all three HS cells (HSN, HSE, HSS) have the right sign, at least two
  of DNp15, DNa02 and DNa01 have the right sign, and none has the wrong sign. Real must turn. Readings below.
- **Food, both (R7b again):** D on DNa02 has the sign toward the smell and is larger than D in at least 24 of the
  25 scrambled graphs.
- Three lines, so one pass by chance has a chance of about 3 in 25 for the smell lines; the turn line's chance
  on a scrambled graph is in the smoke test below.

### Done before this was written

- **`degree:99`, two smoke tests.** The first (4 trials, no warm-up) showed activity still rising at onset. With
  the warm-up and 8 trials: grey 2.97 Hz, 0.19 % of free cells above 100 Hz, settled within about 0.25 s;
  standard errors 0.7 to 4 Hz. HS D −1.8, −18.2, −6.8 (wrong sign); turn D on DNp15, DNa02, DNa01 −2.3, −12.7,
  +5.9; does not turn. Food D on DNa02 +7.2 Hz, both −36.1 Hz. Over 384 descending pairs about a third are past
  ±1 Hz for each test: a scrambled graph moves single cells by tens of Hz, so the 24-of-25 comparison, not the
  standard error, decides the smell lines.
- **Known:** the rate model's stage R (real turns; so do the type-keeping rewires; scrambled graphs do not) and
  R7b (real D toward the smell, larger than 18 and 16 of 25).
- **Not looked at:** any other arm in this model.

### Readings

- **Turn, carried by the wiring:** real turns and at most 1 of the 25 scrambled graphs does. **Type-level** if
  the type-and-column rewires turn too, as in the rate model. **Not carried:** real does not turn.
- **Smell, carried:** food or both passes. **Away:** the mirror line. **Not carried:** anything else.
- **Description:** HS and steering D on every arm; all 384 descending pairs; grey activity per arm.
- **Expected:** the turn carried and type-level, at about two in three (the HS-to-DNp15 path is short and
  excitatory, but spiking thresholds can silence a weak path the rate model keeps). Smell, not carried at about
  four in five: in the rate model it sat in the middle of the scrambled graphs.

### Limits

- **The constants were set on the female FlyWire connectome** (Shiu and others 2024) and are used on a male one
  unchanged. Synapse counts differ between the two releases.
- **No game stages.** Only the reflex and smell tests are repeated; nothing is played.
- **One male fly** (README limits). Steady clamps; Poisson input stands in for the eye's graded signals.
- **A fail does not show the connectome lacks it,** only that this model with these constants does not carry it.

## Stage SP, as read (2026-12-18)

Task 1733 (2026-12-18, 15:02 to 17:12, shared `gpu` group), 30 arms, all exit 0, 242 to 285 s each.
`results/sp_stage.json`.

**Activity check: passes.** Real grey 3.12 Hz, 0.84 % of free cells above 100 Hz (line: 0.1 to 30 Hz, under 1 %).
Type-and-column rewires 3.0 and 3.1 Hz. Weights 33 Hz and signs 138 Hz run away (description; the line is on real
only). Scrambled graphs 0.6 to 17.6 Hz.

**Turn: carried, type-level.** D in Hz (standard error):

| Arm | HSN, HSE, HSS | DNp15 | DNa02 | DNa01 | Turns |
|---|---|---|---|---|---|
| Real | 471 (3), 467 (4), 485 (4) | +383 (7) | +18 (8) | +3.2 (1.1) | yes, 3 of 3 |
| Weights | 211, 277, 242 | +28 | +31 | 0 | yes, 2 of 3 |
| Signs | 164, 66, 25 | −15 | 0 | 0 | no (DNp15 wrong) |
| Type-and-column 1 | 469, 465, 481 | +296 | +95 | +5.4 | yes, 3 of 3 |
| Type-and-column 2 | 472, 468, 483 | +330 | +69 | +1.3 | yes, 2 of 3 |
| 25 scrambled | HS of mixed sign, up to ±81 | | | | 0 of 25 |

Real turns and none of the 25 scrambled graphs does: carried by the wiring. Both type-and-column rewires turn
too: type-level, as in the rate model (stages R and S).

**Smell: not carried.** D on DNa02: food +0.07 Hz (SE 1.96), both −1.18 Hz (SE 0.96). Neither is past 1 Hz and
twice its standard error, so neither has a sign; the "away" line fails as well. (By rank alone food is larger than
23 of 25 and both than 8 of 25; many scrambled graphs give exactly 0 on DNa02.) Weights, signs and type-and-column
are all within ±1.5 Hz.

**Description, not registered.** DNp15, not DNa02, moves with smell on the real graph: food +16.3 Hz (SE 2.8),
larger than 22 of 25 scrambled; food with cVA +265.7 Hz (SE 5.3), larger than all 25 (the largest scrambled is
+80). Both type-and-column rewires give the same (+230, +300); weights and signs give 0. So in this model a
side-specific smell signal reaches the optomotor neuron DNp15, and it needs only type-level wiring, like the turn.
This cell was not registered for smell; a test of it would need its own pre-registration. Over all 384 descending
pairs: turn 80 above the floor and 80 below; food 34 and 31; both 67 and 48.

- **Against the expectations:** the turn as expected; smell on DNa02 not carried, as expected.
- **The limits registered stand.** Constants set on a female connectome; Poisson input for graded signals; one male
  fly; steady clamps.

## Stage SP2: smell on DNp15 in the spiking model (written 2026-12-18, before it is run)

Requested by Andrew after SP. SP found, unregistered, that smell on one side moves DNp15 toward it on the real
graph (food +16.3 Hz, food with cVA +265.7 Hz) and on both type-and-column rewires. That was found by looking, so
it is tested here on new data.

### What is run (`flybot/sp_stage.py --seed 1`, `flybot/sp2_run.sh`)

- Exactly SP's model, drive, conditions, reading and 30 arms, unchanged code, with a fresh random seed (1, against
  SP's 0) for every Poisson input and trial. Output `results/sp2_stage.json`; SP's file is not reused.

### Pass lines (DNp15 only)

- **Food:** real D on DNp15 is above 1 Hz and above twice its standard error, and larger than D in at least 24 of
  the 25 scrambled graphs.
- **Both:** the same, for food with cVA.
- Activity check as SP; a void run counts as a failed run.

### Readings

- **Carried:** a line passes. **Type-level:** it passes and both type-and-column rewires also clear 1 Hz and
  twice their standard error, as SP suggests. **Wiring-specific:** it passes and neither rewire does.
- **Not carried:** anything else. A replication failure here means SP's DNp15 signal was noise or chance.
- **Description:** DNa02 and DNa01 again; SP's and SP2's numbers side by side.
- **Expected:** both passes and is type-level (about four in five: SP's value was over three times the largest
  scrambled graph, with SE 5). Food passes at about one in two (SP: larger than 22 of 25 only).

### Limits

- As SP. Also: DNp15 is the optomotor steering neuron, and a smell signal on it shows the wiring routes odour side
  to it in this model, not that a fly uses it to steer toward odour.

## Stage SP2, as read (2026-12-18)

Task 1734 (2026-12-18, 17:53 to 21:27, shared `gpu` group; slowed by other projects' load), 30 arms, all exit 0.
`results/sp2_stage.json`, seed 1.

- **Activity check: passes.** Real grey 3.06 Hz, 0.82 % above 100 Hz.
- **Both (food with cVA) on DNp15: carried, type-level.** Real +272.0 Hz (SE 3.6), larger than all 25 scrambled
  graphs (largest +63.6). Type-and-column rewires +232.6 (SE 4.2) and +304.3 (SE 2.1), both past 1 Hz and twice
  their SE. Weights 0.0, signs +0.3. SP gave +265.7.
- **Food on DNp15: not carried.** Real +10.1 Hz (SE 1.9) has a sign, but is larger than only 21 of 25 scrambled
  graphs (largest +25.1). Type-and-column −3.0 and −0.9. SP gave +16.3, larger than 22.
- **As expected** for both (put at four in five); food was put at one in two.
- **Description:** DNa02 again near zero (food −6.1, SE 2.7; both −0.5); DNa01 0. The turn repeats SP: real turns,
  no scrambled graph does, type-and-column rewires do.
- **Reading.** In the spiking model, a one-sided food-and-cVA drive reaches DNp15 on the same side, and that needs
  only type-level wiring, like the optomotor reflex that runs through the same cell. Food alone does not carry it,
  so the drive is mostly the cVA (DA1) channel, which this stage did not test alone. DNp15 is a steering neuron
  for visual course control; this shows the model routes the smell's side to it, not that a fly steers to odour
  that way. One male fly.
- **Added 2026-12-31, after an outside review:** SP2 used SP's 30 graphs with new noise, and the two correlate at 0.998
  across graphs. It rules out noise, not chance in the graphs, and is not an independent test.

## Stage R9a: PS321 and DNp15 while turning and moving forward (written 2026-12-29, before it is run on any graph but `degree:99`)

Reopened at Andrew's request after an outside review. A 2025 paper (Nature Neuroscience, PMC12148931) describes a
circuit that keeps a fly's course steady at different forward speeds: HS and H2 cells, an inhibitory cell called bIPS
(PS321 in MaleCNS) and DNp15. This asks whether the rate model shows the paper's effects on this connectome. Open
loop: gratings, no game, nothing trained.

### What is run (`flybot/r9a_stage.py`, stimuli from `flybot/r9a_eye.py`, `flybot/r9a_run.sh`)

- **Model, hand-over, gain rule:** stage R's, unchanged. The gain is picked once per graph with nothing silenced,
  then kept for every silencing.
- **Stimuli:** a scene rotating right or left at stage R's speed, with forward translation at T = 0, 0.71, 1.42 and
  2.14 times that (the paper's ratios); translation alone; grey.
- **Silencing (a cell held at 0):** left, right and both PS321 on every graph. On `real`, `ps321swap` and the
  type-and-column rewires also left and right DNp15 (a check of the readout only) and left, right and both of a
  matched control, PVLP030, picked by the rule in the code: a GABA cell, one a side, that reaches descending neurons
  but not DNp15, HS or H2, closest to PS321 in total output.
- **Arms (31):** real; `ps321swap` (the real graph with PS321's synapses onto DNp15 moved to the other side);
  type-and-column rewires 1 and 2; weights; signs; degree 1 to 10, type 1 to 10, random 1 to 5.

### Quantities

- **Bias:** DNp15 right minus left, averaged over grey and the two pure rotations. **Bias contrast:** bias with left
  PS321 silenced minus bias with right PS321 silenced. In walking flies, silencing left bIPS gives drift to the right
  and right bIPS to the left (the paper's Fig. 7e), so the fly's sign is positive.
- **Translation preference:** PS321's response to translation alone minus its mean response to the pure rotations.
- **Turn signal D(T):** DNp15 right minus left, rotation right minus rotation left. **Retention:** D(2.14) / D(0).
  **Retention loss:** retention intact minus retention with both PS321 silenced; the same for the control cells.

### Which graphs each line is scored against

Counted from the wiring alone, before any run: the 15 degree and random graphs have no PS321-to-DNp15 synapse. The
ten type rewires keep them, on sides drawn by chance, because each type has one cell a side. Five keep the fly's
crossed pattern whole (type 2, 4, 8, 9, 10), two have it reversed (1, 7) and three are mixed (3, 5, 6). The usual
"larger than 24 of 25" line would therefore fail even if the circuit worked. The 15 are the null graphs here; the
type rewires get a line of their own. Both type-and-column rewires keep these connections exactly.

### Pass lines

1. **Bias:** on real, the bias contrast is above 0.001, above the size of the contrast in every one of the 15 null
   graphs, and above the size of the control cells' contrast.
2. **Bias follows the wiring:** the contrast is below -0.001 on `ps321swap`, and at least 6 of the 7 unmixed type
   rewires have the sign their wiring gives (2, 4, 8, 9, 10 above 0.001; 1, 7 below -0.001).
3. **Preference:** on real, PS321's translation preference is above 0.001 and above every one of the 15.
4. **Speed:** on real, D(0) is above 0.001 both intact and with both PS321 silenced, the retention loss is at least
   0.10, and it is above the control cells' loss.

By chance: line 1 and line 3 about 1 in 16 each; the seven signs in line 2 about 1 in 16. The 0.10 in line 4 is my
choice, not the paper's.

### Done before this was written

- **Stimuli:** the rotation-only clip is identical to stage P's (largest difference 0.0).
- **`degree:99`, one smoke test (115 s, gain 4):** silenced cells are at exactly 0. Bias contrast -0.000005,
  preference +0.0002, retention loss 0.003 on a D(0) of -0.003, all near nothing, as a graph without the circuit
  should be.
- **Wiring counts on real:** PS321 left to DNp15 right 158 synapses, right to left 127, same side 1 each.
- **Known from stage R:** the real graph turns, with D on DNp15 +0.046 at gain 2. D(0) here is the same measurement,
  so its sign is not a prediction. DNp15 rests at 0.006 and 0.005, just above zero.
- **Not looked at:** any silencing, PS321's activity or any compound stimulus on any arm but `degree:99`.

### Readings

- **Bias, reproduced:** lines 1 and 2 pass. **Line 1 only:** the contrast is there, but not shown to come from the
  crossed synapses.
- **Speed, reproduced:** lines 3 and 4 pass. This is the paper's claim about forward motion, tested there by imaging
  and a model, not in walking flies.
- **Level:** type-level if both type-and-column rewires pass the same lines. They keep the direct connections, so
  this is expected and cannot show that finer wiring matters.
- **All four pass:** a closed-loop stage in the game (R9b) is worth proposing to Andrew. It is not started otherwise.
- **Description:** the paper's asymmetry index for DNp15 and each HS cell at each T; DNa02 and DNa01; both PS321
  silenced against intact, where flies showed no bias; the DNp15 silencings; weights and signs.
- **Expected:** lines 1 and 2 pass at about three in four. They follow from the wiring's signs provided PS321 is
  active at rest and DNp15 stays above zero, which is the main risk. Line 3 at about two in three. Line 4 at about
  one in three: the rate model has no reason to share the fly's speed tuning. All four at about one in four.

### Limits

- **Lines 1 and 2 are close to the wiring diagram.** They show the model passes the sign through, not a discovery.
- **Silencing in the model is instant and total;** in the flies it was genetic.
- **No behaviour:** a bias on DNp15 is not a drift. Gratings, one rotation speed, one gain rule, one male fly.

### Cost

About 70 minutes of GPU, one process an arm, in the shared `gpu` group. Over an hour, so it waits for Andrew.

## Stage R9a, as read (2026-12-30)

Task 1839 (2026-12-30, 13:55 to 15:03, shared `gpu` group), 31 arms, all exit 0. `results/r9a_stage.json`. Scored as
registered; no line was changed after the run.

| Arm | Gain | Bias contrast | Translation preference | D(0) | Retention, intact | Retention, both PS321 silenced | Loss |
|---|---|---|---|---|---|---|---|
| Real | 2 | +0.0025 | +0.0061 | +0.0459 | 0.326 | 0.326 | 0.000 |
| `ps321swap` | 2 | −0.0025 | +0.0061 | +0.0422 | 0.326 | 0.326 | +0.001 |
| Type-and-column 1, 2 | 4, 4 | +0.0075, +0.0071 | +0.0272, +0.0285 | +0.172, +0.168 | 0.372, 0.363 | 0.350, 0.342 | +0.022, +0.020 |
| Weights | 1 | 0.0000 | +0.0015 | +0.0016 | 0.296 | 0.296 | −0.001 |
| Signs | 4 | −0.0285 | −0.0007 | +0.0174 | 0.164 | 0.186 | −0.022 |
| 15 null graphs (degree, random) | 4 | −0.0001 to +0.0018 | −0.0051 to +0.0182 | −0.012 to +0.030 | | | |

1. **Bias: passes.** +0.0025, above 0.001, above all 15 null graphs and above the control cells' contrast (0.0000).
   The margin is thin against one graph: degree 2 gives +0.0018 with no direct PS321-to-DNp15 synapse. The other 14
   are within 0.0001 of zero.
2. **Bias follows the wiring: passes.** `ps321swap` gives −0.0025, and all 7 unmixed type rewires have the sign their
   wiring gives (types 2, 4, 8, 9, 10: +0.0083 to +0.0130; types 1, 7: −0.0026, −0.0107).
3. **Preference: fails.** +0.0061 is above the floor but above only 13 of the 15 null graphs (random 1 +0.0182,
   random 4 +0.0167).
4. **Speed: fails.** D(0) is positive in both cases (+0.0459, +0.0441), but silencing both PS321 changes retention by
   0.000, against the 0.10 asked for. The control cells' loss is also 0.000.

- **Reading.** Bias: reproduced. Speed: not reproduced. Not all four pass, so R9b is not proposed.
- **Level:** type-level. Both type-and-column rewires pass line 1 (and line 3) and fail line 4. They keep the direct
  connections, so this cannot show that finer wiring matters.
- **As expected** for lines 1 and 2 (three in four) and line 4 (one in three); line 3 was put at two in three.

### Description

- **Size:** the bias contrast is about 5 % of the turn signal D(0) (0.0025 against 0.0459). Silencing one DNp15
  instead of the other gives 0.038.
- **Both silenced:** bias moves by +0.0003 on real, against +0.0014 (left) and −0.0011 (right) for one side. Flies
  also showed no bias with both silenced.
- **Asymmetry index at T = 0, 0.71, 1.42, 2.14, on real:** DNp15 0.58, 0.49, 0.26, 0.16, and 0.53, 0.45, 0.24, 0.15
  with both PS321 silenced. HSE 0.65, 0.57, 0.27, 0.13; HSN and HSS are alike. The turn signal already fades with
  forward speed in the HS cells, and DNp15 follows it with or without PS321.
- **Other steering neurons:** silencing PS321 on real leaves D on DNa02 (+0.0048 at T = 0) and DNa01 (+0.0001)
  unchanged to about 0.0001.

### Checked after the result, not registered

- **The control cells are a weak control.** On real, PVLP030 rests at 0.0007 against PS321's 0.0094, and reaches
  0.003 against 0.026 to 0.029 while turning (one CPU run of the same model, 32 s; PS321 and DNp15 match the stage's
  rates). It was matched on output synapses, not on activity, so its zero says little. The evidence that the bias comes
  from PS321's crossed synapses is line 2, not this control.
- **Gain differs between arms in line 3.** Real settles at gain 2 and all 15 null graphs at 4, where rates are higher.
  Type 1, the only type rewire at gain 2, gives the same preference as real (+0.0061). This may be why line 3 failed.
  The gain rule was registered and the line stays failed.
- **Added 2026-12-31, after an outside review.** All 11 graphs that keep cell types and ran at gain 4 are above all 15 null
  graphs on line 3 (lowest +0.0272, largest null +0.0182), which supports the gain explanation. And bIPS's projection to
  the opposite HSN and HSE cells hardly acts here: 0.1 to 0.2 % of their input synapses, and silencing PS321 moves them
  by at most 0.0001 out of 0.17. Lines 3 and 4 stay failed.
