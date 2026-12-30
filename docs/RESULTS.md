# doomFlybot: results stage by stage

The answer and the stage table are in the [README](../README.md). This page has how the eye feeds the graph, how
far that is from a real fly, a short account of each stage, and the caveats. Pass lines and full readings are in
[PREREG.md](PREREG.md).

## What the connectome gets from the eye

In the [README's clip](../README.md#what-the-model-fly-is-shown), neither the game frame nor the grey discs. The connectome gets the kind of thing in the coloured panels: the
activity of cell types in the eye model, written onto the matching neurons of the fly graph.

1. **Game frame:** goes only to the eye model.
2. **Grey discs:** the light reaching the eye model's 721 columns per eye. The connectome never sees this.
3. **Eye model (flyvis):** computes a voltage for every cell of every type in every column.
4. **Hand-over:** for 20 cell types, each model cell's value is clamped onto the matching MaleCNS neuron,
   matched by type, side and eye column. The types are L1, L2, L5, C3, Mi1, Mi4, Mi9, T1, Tm1, Tm2, Tm9, Tm20,
   T4a to T4d and T5a to T5d; the seven panels are seven of them. **In practice only 18 carry anything:**
   flyvis's L1 and L2 voltages are negative throughout, so after negatives are set to zero those cells are
   clamped at 0 in every stage (found in an outside review, 2026-12-10).
5. **The rest of the graph:** all other neurons run free from the clamped cells, two steps per game frame.
   The steering neurons and other readouts are further downstream.

The panels show voltage minus its grey-screen value so that red and blue are visible. The clamp uses the raw
voltage with negatives set to zero, scaled to between 0 and 1, so a cell drawn blue may still be handed over
as a positive value. Every graph, real or rewired, gets the same values on the same cells; only the
"shuffled eye" arm permutes the columns. This hand-over is used in stage F1 and in stages R to R8 and S. Stage P
compared it with a shallower one. Stage L gave each type its own scale (its grey level and spread), so L1 and L2
carry something there. Stage X used DOOM-x-Fly's own hand-built eye.

## Is that what a fly really sees?

Only partly. The picture is what this model's eye is given, at a fly's resolution; it is not a fly's
experience of Doom.

Close to the real fly:

- **Grain:** about 720 columns per eye on a hexagonal grid. A real fruit fly has 750 to 800 facets per eye,
  each covering about 5°, and steers, avoids collisions and heads for landmarks with that.
- **The eye's cells and wiring:** L1, Mi1, Tm9, T4 and the rest are real cell types, connected as in the fly's
  optic lobe. flyvis (Lappalainen et al. 2024) was fitted to estimate motion, and its motion cells come out
  tuned to direction as recorded in flies.

Not like the real fly:

- **Field of view:** a fly sees almost all the way around. Here a 90° game window is cut in two and each half
  stretched across part of one eye (about 2° a column instead of 5°), with flat grey outside it.
- **Geometry:** the game's flat perspective picture is laid straight onto the eye's grid; a real eye is a dome.
- **Colour:** the fly's motion pathway is most sensitive to green, blue and ultraviolet and nearly blind to
  red. Here red, green and blue are averaged equally.
- **Time:** a fly resolves flicker well above 100 times a second; the game gives 35 frames a second.
- **Brightness:** real photoreceptors adapt over a huge range of light. Up to stage R3 the model took the
  screen's values as they are, so dark frames stayed dark. From R4 on (R4, R6, R8, S) each frame is set to mean
  brightness 0.5 and spread 0.2 before the eye, a crude stand-in for adaptation.
- **The cell panels are model voltages:** one fitted model's estimate of each cell's activity, not recordings.
- **Past the eye:** the match is weaker still. In stages P and L the looming cells did not tell an approaching
  disc from one that only darkens.

Apart from brightness (from R4) and a 120° view tried once in R4, none of these was changed. Within a stage the
same eye feeds every graph, real and rewired.

## Stage P: the model does not see like a fly

The eye is flyvis (Lappalainen et al. 2024), handed over to the matching MaleCNS cells. The looming cells
(LPLC2) respond the same to a growing disc as to one that only darkens: index −0.03 against a pass line of
0.1. No rewired graph passes on a pattern that favours the real wiring. Files: `results/p_stage.json`,
`results/p_stage_deep.json`.

## Stage F1: any recurrent graph helps a linear probe, the real one no more than others

Linear probes for turn, forward and sideways movement on 96 segments of recorded Doom frames (MAP01–03).

| Arm | Mean R² |
|---|---|
| Weights shuffled | 0.135 |
| **Real** | **0.130** |
| Type-and-column rewire (two draws) | 0.128, 0.108 |
| Type rewire (two draws) | 0.117, 0.099 |
| Real wiring, shuffled eye | 0.110 |
| Signs shuffled | 0.109 |
| Random | 0.101 |
| Degree rewire (two draws) | 0.077, 0.075 |
| flyvis's output, no fly graph | 0.045 |
| 16 × 12 pixels, no fly graph | 0.004 |

By the registered validity line the stage was "not readable"; the line was badly drawn and the table is
description only. All scores are low. Files: `results/f1_probe_*.json`.

## Stage X: DOOM-x-Fly reproduces, and the wiring is not what does it

DOOM-x-Fly (Aur1ety, commit b606cf2) reports an agent on the fly connectome finishing Doom's E1M1 in 57 of
100 runs. Its author built rewired control graphs but never trained an agent on one. Ported to this Mac and
run once per graph:

| Graph | Final exits of 100 (95 % interval) | With scrambled frames |
|---|---|---|
| Real fly wiring | 46 (36 to 56) | 0 |
| N1: degrees and weights kept, connections swapped | 49 (39 to 58) | 0 |
| N2a: shuffled inside cell-type blocks | 48 (38 to 58) | 0 |
| N4: random graph (stage X2) | 44 (34 to 54) | 0 |
| No graph: the head reads the eye cells (stage X2) | 37 (28 to 47) | 0 |

The agent is a trained readout on a fixed network, fed by a hand-built eye, copying a scripted navigator that
reads the game map. One training run per graph, so a gap under about 15 exits would not have been seen. The
full account is `docs/DOOMXFLY_POSTMORTEM.md`; files are in `results/doomxfly/`.

## Stage R: a turning reflex with nothing fitted

The two eyes get opposite gratings, as when the scene turns. D is right-minus-left activity under a right
turn minus the same under a left turn; positive is the direction recorded in the fly.

| Arm | HS cells (three types) | DNp15 | DNa02 | DNa01 | Passes |
|---|---|---|---|---|---|
| **Real** | 0.16 to 0.17 | 0.046 | 0.0048 | 0.0001 | yes |
| Weights shuffled | 0.05 to 0.07 | 0.0016 | 0.0011 | −0.0001 | yes, narrowly |
| Signs shuffled | 0.05 to 0.07 | 0.018 | 0.0006 | 0.0001 | no |
| Degree rewire (two draws) | −0.003 to 0.003 | −0.010, −0.002 | −0.001, −0.001 | −0.002, −0.001 | no |
| Type rewire (two draws) | −0.003 to 0.015 | −0.001, 0.004 | 0.000, 0.000 | 0.000, 0.000 | no |
| Type-and-column rewire (two draws) | 0.32 to 0.35 | 0.172, 0.168 | 0.003, 0.003 | 0.002, 0.001 | yes |
| Random | −0.029 to 0.003 | 0.028 | −0.007 | −0.018 | no |

The rewires that fail are the ones that scramble a cell's side, which cannot keep a left-right difference, so
their failure is close to guaranteed. The finding is that the real graph, with one gain and nothing fitted,
passes at all. File: `results/r_stage.json`.

## Stage R3: closing the loop did not separate the graphs

The DNp15 signal was fed back to turn the player against a steady drift of the view. By the registered
measure every graph passed: real 0.69, weights shuffle 0.70, random 0.61, degree rewires 0.68 and 0.40, type
rewires 0.59 and 1.00. The measure was at fault: a player spinning at the turn limit scores 1. Counting how
far the heading was actually held, the real graph held 41 % of the drift at the lowest gain, the same as the
weights shuffle and little more than the random graph (33 %). So the open-loop turning signal of stages R and
R2 is real, but this test does not show it steering. Files: `results/r3_loop.json`, `results/r3_posthoc.json`.

## Stage R4: the dark frames were holding the signal back

The player is turned by a known random sequence and the steering signal is compared with the turn two tics
earlier. Correlations over 18 starts, 95% interval in brackets (`results/r4_track.json`).

| Graph | Frames as before | Frames brightened | 120-degree view | Both |
|---|---|---|---|---|
| Image-shift yardstick | 0.99 | 0.99 | 0.97 | 0.97 |
| **Real** | 0.39 (0.32–0.47) | 0.60 (0.55–0.64) | 0.38 (0.34–0.45) | 0.56 (0.52–0.60) |
| Type-and-column rewire | 0.39 | 0.61 | 0.38 | 0.56 |
| Weights shuffled | 0.39 | 0.60 | 0.41 | 0.57 |
| Type rewire | −0.02 | −0.02 | −0.02 | −0.02 |
| Degree rewire | −0.05 | −0.07 | −0.01 | 0.01 |
| Random | 0.11 | 0.19 | 0.06 | 0.10 |

- **Brightening helps:** setting each frame to mid-grey with a fixed contrast raises the real graph by 0.21
  (0.14 to 0.26). I had expected little.
- **A wider view does not.**
- **Wiring:** the same pattern as stages R and R2. Graphs that keep each cell's type and side follow the
  turn equally well; graphs that scramble side do not.
- **Not registered:** the signal lags the turn by about four tics, where the correlation reaches 0.85.

## Stage R5: a second sense, the halteres

Halteres are the fly's gyroscopes, and their sensory neurons are known to excite the wing's b1 steering motor
neuron on the same side. With the haltere neurons of one side driven and nothing fitted, the b1 cell on that
side is the more active in the real graph (`results/r5_halt.json`).

| Graph | Same-side advantage of b1 |
|---|---|
| **Real** | +0.043 |
| Weights shuffled | +0.042 |
| Type-and-column rewires (2) | +0.086, +0.071 |
| Degree rewires (10) | −0.013 to +0.007 |
| Type rewires (10) | −0.061 to +0.044 |
| Random (5) | −0.006 to +0.012 |

- **The real graph passes on the line:** it beats 24 of the 25 scrambled graphs, and 24 was the line. One
  type rewire came out just above it.
- **What carries it** is which type connects to which on which side, again.
- **Limits:** the drive is a stand-in (real halteres signal by spike timing within a wingbeat), and the path
  is one synapse long, so this is close to a look-up of the wiring.

## Stage R6: the fly's reflex steers the player

The player is turned by a steady drift, and the right-minus-left DNp15 signal turns it back, with no trained
readout. Two things are measured for each graph beforehand: the value the signal settles to on a still view, every 2
degrees round the circle, which is looked up at the player's true heading on every tic and subtracted; and the signal's
spread, which it is divided by. Each trial is also run with the sign reversed: a real motion reflex then speeds the drift, while a
signal that only depends on what the view looks like would hold the heading either way. Share of the drift
cancelled at the registered gain, over nine views (`results/r6_loop.json`).

| Graph | Held | Held, sign reversed |
|---|---|---|
| Image-shift yardstick | 0.52 | −3.80 |
| **Real** | 0.57 (0.55–0.59) | −1.67 |
| Type-and-column rewire | 0.52 | −1.65 |
| Weights shuffled | 0.59 | −1.54 |
| Type rewire | −0.29 | −0.26 |
| Degree rewire | −0.01 | +0.04 |
| Random | 0.33 (0.25–0.41) | −0.31 |

- **The reflex works in Doom:** the real graph cancels over half the drift by responding to motion.
- **It does not beat the yardstick** (corrected 2026-12-31 after an outside review; an earlier version said it did). The
  yardstick's 0.52 is what a gain of 1 gives: turning back as much as is seen leaves about half. With the shift smoothed
  and the gain raised it holds far more and turns far less. Run in the same game and views, not registered, and picked
  from 20 settings after seeing them (`flybot/r6_yardstick.py`, `results/r6_yardstick.json`):

  | Controller | Held | Total turn (degrees) | Net turn |
  |---|---|---|---|
  | Real graph, gain 2 (registered) | 0.57 | 206 | 151 |
  | Image shift, gain 1 (as registered) | 0.52 | 168 | 168 |
  | Image shift, smoothed (0.1 a tic), gain 8 | 0.86 | 48 | 48 |
  | Image shift, unsmoothed, gain 2 | 0.97 | 1721 | 9 |

  The last row shows again that "held" alone does not show steadiness: it holds the heading by swinging at the turn limit.
- **Against a random graph:** the real graph holds 0.24 more (0.16 to 0.32), and more on all nine views. This
  comparison was not registered; the registered line asked that no side-scrambling graph hold by motion, and
  the random one does, weakly and unevenly.
- **The same pattern again:** graphs that keep each cell's type and side do as well as the real one.
- **Found afterwards (2026-12-18, not registered): the measure hides oscillation.** "Held" uses only the net
  turn over the drift. Summing the absolute turn tic by tic over the same trials (`ext/runs/r6/*.npz`, fly's
  sign) shows how much the player swung on the way. Mean over the nine views, in degrees:

  | Graph, gain | Total turn | Net turn |
  |---|---|---|
  | Image-shift yardstick, 1 | 168 | 168 |
  | Real, 1 | 197 | 197 |
  | **Real, 2 (registered)** | **206** | **151** |
  | Real, 4 | 504 | 133 |
  | Type-and-column rewire, 4 | 499 | 285 |
  | Weights shuffled, 4 | 564 | 113 |
  | Random, 4 | 508 | 186 |

  At the registered gain the real graph overshoots mildly (206 against 151); at gain 4 every graph that holds
  does so by swinging back and forth, turning through three to five times its net turn. The signal's lag of about
  four tics (stage R4) is a likely cause. R6's and R8's "held" figures stand as registered, but they measure where the
  heading ended, not how steadily it got there. Pointed out in an outside review.

## Stage R7b: single food and pheromone channels, not carried either

R7 drove every smell neuron on one antenna at once. R7b drove single channels: the vinegar glomeruli DM1 and VA2
(148 receptor neurons), the cVA pheromone glomerulus DA1 (156), and both together. D on DNa02 (positive is a
turn toward the driven side) on the real graph was +0.0001 for food and +0.0003 for both, below the 0.001 floor
and larger than only 18 and 16 of the 25 scrambled graphs (the line was 24). The sign is toward the smell, and
the combination is about three times food alone, but the type-and-column rewire gives more (0.0014), and
scrambled graphs make asymmetries up to a hundred times larger of either sign. As in R7, every graph keeping
types and sides is near balanced between the sides. The fly reads side from stronger release on the near side
and combines food and pheromone partly through electrical synapses; neither is in this model
(`results/r7b_sense.json`).

## Stage R7c: release asymmetry and odour gating, not carried

Two things flies use for smell were added, each by one rule on every graph. With every ORN connection onto its own
side made 1.4 times stronger (near-side release, Gaudry and others 2013), the real graph's turn toward food was
+0.00003 and toward food with cVA +0.00007, smaller than without the rule: the stronger drive made the gain rule
pick a lower gain. Food odour on both antennas did not strengthen the turn driven by wind on one side (G −0.00004).
All three registered lines fail, well below the 0.001 floor (`results/r7c_sense.json`).

## Stage SP: a spiking model, the turn again type-level, smell not carried on DNa02

Stage R's turn test and R7b's smell test were run again in a leaky integrate-and-fire model with the published
constants of Shiu and others (2024), raw synapse counts, no gain to pick. The real graph settles at 3.1 Hz under
grey. The turn reaches every HS cell (about +470 Hz) and all three steering neurons with the right sign (DNp15
+383 Hz); no scrambled graph turns, and both type-and-column rewires do. Food and food with cVA leave DNa02 within
noise (+0.07 and −1.18 Hz), so the registered smell lines fail. Unregistered, DNp15 moves toward the smell, strongly
for food with cVA (+266 Hz, larger than every scrambled graph), and the type-and-column rewires give the same
(`results/sp_stage.json`).

## Stage SP2: the DNp15 smell signal on new random numbers

Registered after SP from what SP showed, and run again with a fresh seed. Food with cVA on one side drives DNp15 on
that side by +272 Hz (SE 3.6), beyond all 25 scrambled graphs (largest +64): carried. Both type-and-column rewires
do the same (+233, +304), so it is type-level. Food alone gives +10 Hz, beyond only 21 of 25: not carried. So in
the spiking model the side of a cVA-containing odour reaches the optomotor neuron DNp15; the steering neuron
registered for smell, DNa02, stays near zero (`results/sp2_stage.json`).

**This repeats SP rather than testing it independently** (pointed out in an outside review, 2026-12-31). The 30 graphs are
the same and only the noise is new, so SP and SP2 correlate at 0.998 across graphs. It shows SP's signal was not noise. It
does not show the signal is special to this smell: that would need cVA alone, and another one-sided smell driving a
similar number of cells. Neither has been run.

## Stage R9a: one side of the course-control circuit reproduced, its speed effect not

A 2025 paper (Nature Neuroscience, PMC12148931) describes an inhibitory cell, bIPS (PS321 here), that crosses to DNp15
and helps flies hold course at different forward speeds. The rate model was shown rotation with forward motion added,
open loop, with PS321 silenced on one side or both.

| Registered line | Real | Compared with | Passes |
|---|---|---|---|
| Bias: left PS321 silenced minus right | +0.0025 | 15 null graphs −0.0001 to +0.0018; control cells 0.0000 | yes |
| Bias follows the wiring | | sides swapped −0.0025; 7 of 7 type rewires have their wiring's sign | yes |
| PS321 prefers forward motion to rotation | +0.0061 | above 13 of 15 null graphs (largest +0.0182) | no |
| Silencing PS321 costs turn signal at speed (line: 0.10) | 0.000 | control cells 0.000 | no |

- **Reproduced:** silencing one PS321 biases DNp15 toward the side flies drift to. The effect is small, about 5 % of
  the turn signal, and follows almost directly from the wiring's signs. It is type-level: both type-and-column rewires
  give it (+0.0075, +0.0071).
- **Not reproduced:** the turn signal fades with forward speed in the HS cells already, and PS321 makes no difference.
- **Part of the circuit hardly acts in this model.** In the paper bIPS also projects to the HSN and HSE cells on the other
  side. Those synapses are in the graph, but are only 0.1 to 0.2 % of those cells' input, and weights here follow synapse
  counts: silencing PS321 changes HSN and HSE by at most 0.0001 out of 0.17. So the speed line tests the circuit
  without that loop doing anything, which may be a fault of the model and not of the wiring.
- **The preference line may have failed on gain.** The real graph ran at gain 2 and the 15 null graphs at 4. All 11 graphs
  that keep cell types and ran at 4 are above all 15 (lowest +0.0272, against +0.0182). The line stays failed.
- **Weak control:** the matched control cells (PVLP030) turned out to be about 13 times quieter than PS321 at rest, so
  their zero says little. The swapped graph and the type rewires carry the result.

A closed-loop stage in the game needed all four lines, so it is not proposed (`results/r9a_stage.json`).

## Stage R8: the real graph against five random graphs

Stage R6's loop again, with four more random graphs. Share of the drift held at the registered gain, over the
same nine views (`results/r8_loop.json`, reading `results/r8_reading.json`).

| Graph | Held (95 % interval) | Real minus this graph | Real higher on |
|---|---|---|---|
| Image-shift yardstick | 0.52 | | |
| **Real** | 0.57 (0.55 to 0.59) | | |
| Random 1 | 0.33 (0.25 to 0.42) | +0.24 (0.15 to 0.31) | 9 of 9 views |
| Random 2 | −0.39 (−0.55 to −0.24) | +0.96 (0.81 to 1.12) | 9 of 9 |
| Random 3 | 0.16 (0.11 to 0.24) | +0.41 (0.34 to 0.46) | 9 of 9 |
| Random 4 | −0.48 (−0.57 to −0.39) | +1.05 (0.96 to 1.13) | 9 of 9 |
| Random 5 | 0.17 (0.15 to 0.18) | +0.40 (0.39 to 0.42) | 9 of 9 |

- **Pass:** every interval is above zero, and the real graph holds more on every view against every random graph.
- **Two random graphs hold less than nothing:** they turn the player the wrong way.
- **Five random graphs are few.** The intervals cover the nine views, not the spread between random graphs. If the real
  graph were just another draw, it would still come first of six one time in six. Nineteen random graphs would bring that
  to one in twenty; the other 14 have not been run (noted 2026-12-31, after an outside review).
- **It does not say the detail matters:** graphs keeping each cell's type and side matched the real one in R6.

## Stage L: looming again, closed

Stage P's looming test with a fairer hand-over (each eye type on its own scale, L1 and L2 no longer at zero) and a
finer gain grid. The real graph's LPLC2 cells still respond more to a disc that darkens than to one that grows:
median index 0.00 (pass line above 0.1), 37 % of responding cells preferring growth (line: over 60 %). No arm
passes. The weights shuffle reaches 68 % on responses a fifth the size. HS cells keep their direction preference
on every type-keeping arm. Fixing the hand-over did not bring looming back, which points at the rate model, not
the eye's scaling. Looming is closed in this model (`results/l_stage.json`).

## Stage S: no readout where finer wiring shows

A screen for any descending neuron whose turn signal the type-and-side rewire breaks. R4's open-loop harness on
MAP01, the 384 descending-neuron types with one cell a side, read as right minus left. A readout was to be picked
if the real graph follows the turn (|c| at least 0.3) and beats both type-and-column rewires and a random graph
by 0.15 (`results/s_screen.json`, `results/s_select.json`).

| Readout | Real | Type-and-column rewires 1, 2 | Random |
|---|---|---|---|
| DNp15 | 0.61 | 0.61, 0.60 | 0.21 |
| DNg41 | 0.59 | 0.60, 0.60 | 0.21 |
| DNa07 | 0.54 | 0.61, 0.61 | −0.38 |
| DNbe001 | 0.52 | 0.55, 0.56 | 0.04 |
| DNge006 (largest margin) | 0.47 | 0.41, 0.38 | 0.00 |

45 readouts follow the turn on the real graph; none beats the rewires by 0.15 (the largest margin is 0.06), so
no follow-up test was run. Random graphs are far below on all of them.

## Why the reflex survived and the others did not

The early visual system is not run from the connectome: a separate connectome-constrained model of the optic
lobe (flyvis) computes it, and some of its cell types are handed over to the graph. The share of each cell type's input that comes from those
handed-over cells, directly and within two steps:

| Cell type | Role | Direct | Within two steps |
|---|---|---|---|
| HSE, HSS (lobula plate tangential cells) | motion-stabilising reflex (works) | 0.80 to 0.85 | 0.91 to 0.94 |
| LPLC2 (lobula plate–lobula columnar, looming) | looming (fails) | 0.36 | 0.53 |
| LC10a/b/d, LC9, LC11 (lobula columnar) | small objects (not tested: the eye barely reaches them) | 0.00 to 0.01 | 0.03 to 0.22 |
| DNa02 (steering descending neuron) | steering, via AOTU | 0.00 | 0.01 |

The reflex starts one step from the eye: the HS cells take most of their input from handed-over cells, and pass
it on to DNp15, a descending neuron. DNp15 itself gets almost none of its input from the eye (0.00 direct, 0.11
within two steps), so input share alone does not predict which readouts work; a strong first step does. LPLC2
had a weaker first step and failed. This is a description of a handful of cell types after the fact, not a tested law. A small-object
stage would need all 53 flyvis types handed over, and even then DNa02 gets about 5 % of its input from them
within three steps. The project closed there on 2026-12-17.

## A faster network step, not used

[flybot/bench_spmm.py](../flybot/bench_spmm.py) has a short Metal kernel that
sums each neuron's inputs row by row (sparse CSR) instead of gathering every connection into a temporary and
adding it back. On the real graph it takes 2.9 ms a step for 18 instances against 95 to 193 ms for the step
used in every stage, with the same error against float64 (about 1e-6), and needs no multi-gigabyte temporary
([results/f0_bench_spmm.json](../results/f0_bench_spmm.json)). It was validated after the last stage and is not
wired into `flybot/core.py`.

## Methodological caveats

An outside review of the code and results (2026-12-10) found these. Each was checked against the data; none
changes a registered reading, but some change how the readings should be taken. Later stages tested two of them,
as noted.

- **The type-and-column rewire leaves the reflex circuit untouched.** It moves a connection only among
  receivers of the same type, side and column. Cells with one member a side (DNp15, DNa02, the HS cells, b1)
  have nobody to swap with, so every input to them is exactly as in the real graph. "Graphs that keep type
  and side do as well as the real one" is therefore true by construction for the last steps of these
  reflexes, and is weaker evidence than it reads. Stage S looked further up: the rewire moves 22 % of the
  connections into DNp15's input cells, and across all 384 one-a-side descending neurons it still matched the
  real graph. In stage L, where it moves LPLC2's inputs (185 cells), it scored below the real graph (index −0.21
  against 0.00), but both failed.
- **L1 and L2 hand nothing over** (above), except in stage L.
- **The gain rule's grid is coarse.** It picks the largest power of two at which the graph settles. The real
  graph sits on the edge and gets 2 where most rewired graphs get 4, in stages R, R5 and R7 (in R6 it got 4).
  Sizes are not comparable across graphs at different gains. In R5 the one scrambled graph that beat the real
  one ran at twice its gain. In R6 and R8 the real graph, the type-and-column rewire and every random graph
  ran at the same gain (4), so the headline comparisons are not affected.
- **One scale for all eye-model types** compresses types with small voltages; T4d's range is about a third of
  T4a's. Stage L gave each type its own scale and fixed L1 and L2; looming still failed.
- **R7's comparison mixes two things.** Degree and random rewires create short paths from the smell neurons to
  DNa02. Against the ten type rewires, which keep path lengths, the real graph's turn toward the smell is larger
  than all ten. It is still far too small to steer anything.
- **R6 divides each graph's signal by its own spread.** The weights shuffle's raw signal is 120 times smaller
  than the real graph's, and is scaled up to match. The standing-still map removes a resting bias that is eight
  times larger in the random graph than in the real one. Both are measured, not fitted, but they are settings
  per graph that "nothing fitted" should mention. The map is also read at the player's true heading, which nothing in the
  model computes.
