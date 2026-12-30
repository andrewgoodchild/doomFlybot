# doomFlybot

Does the fruit fly connectome (MaleCNS v1.0, Janelia and Google) carry anything useful for playing Doom that
degree-matched, type-matched or random null connectomes of the same size do not?

![A run through MAP01: the game frame, the two eyes' input and seven cell types](results/fly_view.gif)

*What the model fly sees on one run through the first map. Details [below](#what-the-model-fly-is-shown).*

## Background

- **The connectome.** MaleCNS v1.0 is a synapse-level electron-microscopy reconstruction of the whole central
  nervous system of one male *Drosophila melanogaster*, brain and ventral nerve cord: 165,122 traced neurons,
  each with an annotated cell type and a predicted neurotransmitter.
- **The claim being tested.** A public project, DOOM-x-Fly, ran that connectome as a fixed recurrent network
  inside a Doom agent; by the author's figure the agent finishes the first level in 57 of 100 runs.
- **The test.** Run the real connectome as a connectome-constrained rate model, beside a ladder of null models
  (degree-preserving shuffles, shuffles within cell type, side and visual column, random graphs of the same
  size) and a no-network arm, all under the same rules. If the nulls do as well, the connectivity is not what
  does the work. Every result here is reported that way.

**What DOOM-x-Fly's agent actually does.** It walks to the exit of Doom's first level (E1M1), which needs no
key. Frames go through a hand-built motion detector, not part of the connectome, into the connectome run as a
fixed network with nothing trained. A trained 256-unit network then reads about 10,500 of its neurons, seven in
eight of them one synapse from the eye input, and picks the moves. That readout is trained to copy a scripted
navigator that reads the map and its own position, which the player cannot see. Actions are sampled with added
randomness; with little randomness the agent gets stuck and almost never finishes (1 to 3 exits in 32). In our
rerun of 100 games it reached the exit in 46, was killed by monsters on the way in 49 and ran out of time in 5,
killing 1.4 monsters a game on average. Graphs with the fly's wiring shuffled reached the exit in 49 and 48, a
random graph in 44 and no graph at all in 37 ([postmortem](docs/DOOMXFLY_POSTMORTEM.md)). It copies a map-reading
bot well enough to finish the level about half the time, and the fly connectome in the middle can be swapped for
a random network of the same size.

**What doomFlybot does differently.** It does not try to build a Doom agent. It asks whether the connectome's
own wiring computes anything a fly is known to compute, and whether that carries into the game.

- **Controls on everything.** DOOM-x-Fly trained no agent on a shuffled graph. Here every number for the real
  connectome sits beside the same number for a ladder of null models (up to 25 scrambled graphs, rewires that keep
  cell type, side and visual column, random graphs, and no network), each set up by the same written rule.
  DOOM-x-Fly itself was rerun with those controls (stages X to X3).
- **No trained readout where it matters.** Instead of training a network on 10,500 neurons to copy a bot, the
  main stages read named neurons the fly uses: HS cells and DNp15 for the turning reflex, LPLC2 for looming,
  DNa02 for smell, the b1 motor neuron for the haltere. The question is whether the wiring alone makes them
  respond correctly. The turning reflex was then run in closed loop in the game, nothing fitted, to see whether it
  holds the player's heading against an imposed drift.
- **A fitted eye.** A published model of the fly eye (flyvis), not a hand-built motion detector, feeds the
  connectome's own visual cells.
- **Pre-registered.** Pass lines were written in [docs/PREREG.md](docs/PREREG.md) before each run, and two failed
  runs end a stage, so negative results are reported as they came out.
- **A second model.** The turn and smell tests were repeated in a spiking model with published constants (stage
  SP), to check that the answers are not an artefact of the rate model.

## Answer

**Not for playing Doom.** Wherever a readout is trained, to play or to decode the player's self-motion, the
degree-preserving and type-preserving nulls, a random graph, or no network at all do as well as the real
connectome. The DOOM-x-Fly result reproduces, and survives shuffling the connectome just as well.

**One visuomotor reflex does survive: the optomotor response.** With no trained readout, wide-field motion
from the eye model drives the horizontal-system (HS) lobula plate tangential cells and, through them, the
descending neuron DNp15, with the correct sign for a compensatory turn. In closed loop in the game it holds the
player's heading against an imposed yaw drift better than each of five random graphs. But null connectomes that
keep each neuron's cell type, side and retinotopic column do just as well, so in this model the reflex needs
only type-level connectivity, not the individual synaptic wiring. Looming detection by LPLC2 and olfactory
steering from one antenna, whether from every olfactory receptor neuron at once or from single food (vinegar)
and pheromone (cVA) channels, and with a near-side release boost or wind steering gated by odour added, do not
work in the rate model. In a spiking model (stages SP and SP2) food with cVA on one antenna does drive DNp15, the
optomotor descending neuron, strongly toward that side, beyond every scrambled graph; but, like the reflex, the
type-level nulls match it, and the main steering neuron for smell (DNa02) does not respond.

**A piece of the circuit around that reflex is half reproduced** (stage R9a). In flies, silencing the inhibitory
neuron bIPS (PS321 in MaleCNS) on one side makes the fly drift. In the rate model the same silencing biases DNp15
toward the side flies drift to, weakly (about 5 % of the turn signal), and the bias reverses when its synapses are
moved to the other side. The neuron's proposed role at higher forward speed does not appear: silencing it makes no
difference there.

Four limits:

- **It is about this model.** Every neuron follows the same rate equation with one global gain; synapse counts
  set the weights and predicted transmitters the sign. The result says what the connectome does in that model,
  not what the circuit does in a fly.
- **The type-level conclusion is weaker than it sounds.** Cell types with one neuron a side, such as the HS
  cells and DNp15 that the reflex runs through, have no partners to swap with, so the type-preserving nulls leave
  the last steps of the reflex exactly as they are. Stage S checked further up the pathway, but did not remove
  this limit ([caveats](docs/RESULTS.md#methodological-caveats)).
- **One male fly.** MaleCNS is a single male. Responses to the pheromone cVA, and the DA1 pathway that carries
  it, differ between the sexes, so the smell stages (R7, R7b) say nothing about a female connectome such as
  FlyWire.
- **The reflex is not shown to help play.** It holds 57 % of the drift, about what a plain image-shift
  (optic-flow) estimate with no neurons holds (52 %). It is interesting as biology, not as a Doom agent.

The stage-by-stage evidence is in [Results](#results) below.

**Status:** closed on 2026-12-17, with a few stages added since; the last, R9a, was read on 2026-12-30 and nothing
is running. Stages F0, P, F1, X, X2, X3, R, R2 to R8, L and S are read; R7b, R7c, SP and SP2 (a spiking model) and
R9a were added at Andrew's request and are read. F2 and F3 were not run. R9b, R9a's circuit in closed loop in the
game, needed all four of R9a's pass lines; two passed, so it is not planned.

## What the model fly is shown

A recorded run through MAP01's corridors, 120 frames (3.4 seconds of play) shown at about half speed; a still is
`results/fly_view.png`. The screen is split down the middle: the right half goes to the right eye and the
left half, mirrored, to the left eye. Each eye is 721 columns, about 31 across, and the screen half fills the
inner two thirds of it. The lower panels are cell types in the eye model (flyvis), drawn as voltage minus its
value under a grey screen. The frames are dark (about 0.16 brightness). The motion cells T4a to T4d respond
where a bright edge sweeps across the eye. Description only; made by `flybot/fly_view.py`.

## Does this emulate a fly brain?

No. It is the fly's connectome run with invented physiology, and the project's own tests show how far
that is from a working brain.

What is real:

- **The connectivity:** which neuron synapses onto which, with how many synapses, and each neuron's predicted
  neurotransmitter (acetylcholine excitatory; GABA, glutamate and histamine inhibitory), for 165,122 traced
  neurons of one male fly.

What is not:

- **The neurons:** every cell follows the same simple rate equation, with one gain for the whole graph (stage SP
  repeats two tests with a standard spiking model instead, with the same answers). Real
  cell types differ in time constants, thresholds, receptor types and intrinsic dynamics, and none of that is in
  a connectome.
- **Everything outside the chemical-synapse connectome:** no neuromodulation, no gap junctions, no plasticity,
  no body or proprioceptive feedback, no internal state such as hunger.
- **The eye:** a separate fitted model, handed over to the graph ([how](docs/RESULTS.md#what-the-connectome-gets-from-the-eye)).

What the tests say:

- **Known fly computations fail:** the LPLC2 looming detectors do not prefer looming (stages P and L), and odour on one
  antenna barely drives the steering descending neurons, from all channels at once (R7) from single food and
  pheromone channels (R7b), or with near-side release added (R7c); odour does not gate wind steering (R7c). The
  exception is in the spiking model: food with cVA on one side drives DNp15 toward it (SP2), at type level.
- **Null connectomes do as well** wherever a readout is trained (stages F1, X, X2, X3).
- **One thing survives:** an optomotor turning signal reaches the right steering neurons with the right sign (R, R2, R4)
  and holds the player's heading in the game (R6), better than each of five random graphs (R8). It needs only
  type-level connectivity: nulls that keep cell type and side match it on every descending neuron (S).
- **One circuit is half right:** silencing PS321 (bIPS) on one side biases DNp15 toward the side flies drift to, but
  its effect at forward speed is missing (R9a).

So "a fly brain plays Doom" is not a fair description of this model or of DOOM-x-Fly. A fair one is: a fixed
connectome-constrained network, between a hand-built or fitted eye model and a trained readout.

## Results

| Stage | Question | Result |
|---|---|---|
| F0 | Can the graph be built and stepped fast enough on one Mac? | Yes. 165,122 traced neurons, stepped on the Apple GPU. |
| P | Does the model compute direction of motion or looming in the fly graph? | No. Looming failed on the real wiring in both allowed runs, so the stage ended. |
| F1 | Is the player's own motion easier to read from the real wiring than from rewired graphs? | No. Real scores 0.130 (mean R²); rewired graphs range from 0.075 to 0.135. |
| X | Does the public "fly connectome plays Doom" result depend on the wiring? | No. It reproduces, and two rewired graphs score the same. |
| X2 | Does a fully random graph, or no graph, do as well? | Yes. Random graph 44 exits, no graph 37, against 46. |
| X3 | Does the wiring show if only the descending neurons are read? | No. Linear agreement with the navigator: real 0.71, N1 0.80, N2a 0.70, random 0.80. |
| R | With no trained readout, does a turning scene drive the steering neurons with the right sign? | Yes on the real graph and on type-and-column rewires; no on degree, type and random graphs. |
| R2 | Does that signal follow the scene's motion in recorded Doom frames? | Yes, same pattern. DNp15 correlates 0.30 on the real graph; a plain image-shift estimate scores 0.68. |
| R3 | Does it turn the player against an imposed drift in the game? | Not shown. Every graph, scrambled ones included, resisted the drift by the registered measure, which turned out to be badly drawn. |
| R4 | Does a brighter or wider view make the signal follow the turn more closely? | Brighter, yes: the correlation rises from 0.39 to 0.60. Wider, no. The type-and-column rewire and the weights shuffle gain exactly as much. |
| R5 | Do the haltere's sensory neurons drive the wing's b1 motor neuron on their own side? | Yes, and more than in 24 of 25 scrambled graphs, which is exactly the pass line. Rewiring within type and side keeps it. |
| R6 | With brighter frames and a measure a spinning player cannot pass, does the reflex hold the heading in the game? | Yes. The real graph holds 57 % of an imposed drift by its motion reflex, nothing fitted. A random graph holds 33 %, so by the registered line wiring does not show; the real graph is higher on every view. |
| R7 | Does smell on one antenna turn the steering neurons toward it? | No. The real graph gives a tiny turn toward the smell, smaller than in 8 of 25 scrambled graphs. |
| R7b | Do single smell channels on one antenna (vinegar DM1 and VA2, the pheromone cVA via DA1, and both) turn the steering neurons toward them? | No. Turns toward the smell 0.0001 for food and 0.0003 for both, below the 0.001 floor and larger than only 18 and 16 of 25 scrambled graphs. The model has no near-side release difference and no electrical synapses, both used by the fly. |
| R7c | With near-side release added to every graph, do the food channels turn the steering neurons toward the smell? Does food odour strengthen wind-driven steering? | No to both. The turn is 0.00003 for food and 0.00007 for both, smaller than without the rule because the gain rule then picks a lower gain; the gating is −0.00004. All below the 0.001 floor. |
| SP | In a spiking model (Shiu and others 2024 constants), do the turn and smell results hold? | Turn, yes and again type-level: real and both type-and-column rewires turn, no scrambled graph does. Smell on DNa02, no (+0.07 and −1.18 Hz). Unregistered: DNp15 moves toward food with cVA, +266 Hz, beyond every scrambled graph but matched by the type-level rewires. |
| SP2 | Registered after SP: on new random numbers, does smell on one side move DNp15 toward it? | Food with cVA, yes: +272 Hz, beyond all 25 scrambled graphs, and both type-and-column rewires do the same (type-level). Food alone, no: +10 Hz, beyond only 21 of 25. |
| R8 | Does the real graph hold the heading better than each of five random graphs? | Yes. It holds 57 % against −48 % to 33 % for the random graphs, and is higher than every one on all nine views. Graphs keeping each cell's type and side still match it (R6). |
| R9a | Does silencing PS321 (bIPS), an inhibitory cell of the course-control circuit, do in the model what it does in flies? | Half. Silencing one side biases DNp15 toward the side flies drift to, and the bias reverses when the synapses are swapped (small, type-level). PS321 makes no difference to how the turn signal holds up at forward speed. |
| L | With a fairer hand-over and a finer gain search, do the looming cells respond to growth? | No. LPLC2 still responds more to a darkening disc than a growing one (37 % prefer growth; the line was 60 %). Looming is closed in this model. |
| S | Is there any descending neuron whose turn signal a rewire keeping each cell's type and side breaks? | No. Of 384, 45 follow the turn on the real graph; none beats both type-and-side rewires by the 0.15 margin (best 0.06). Random graphs are far below. So the test S2 is not run. |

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
within three steps (notebook, 2026-12-17). The project closed there on 2026-12-17.

## More

- **[docs/RESULTS.md](docs/RESULTS.md):** how the eye feeds the graph, how far that is from a real fly, a section
  on each stage with its table, and the methodological caveats.
- **[docs/DOOMXFLY_POSTMORTEM.md](docs/DOOMXFLY_POSTMORTEM.md):** the DOOM-x-Fly reproduction and what it shows.

## Terms

- **Null model / null connectome:** a copy of the connectome with synapses reassigned under a stated rule.
  Degree-preserving (N1) keeps each neuron's in- and out-degree and weights; type-preserving nulls shuffle only
  between neurons of the same cell type (and side, and visual column where stated); a random graph keeps only the
  size.
- **Readout:** the decoder from neuron activity to game actions or to self-motion. Trained readouts are fitted;
  the reflex stages (R onwards) use none.
- **Descending neuron (DN):** a neuron projecting from the brain to the ventral nerve cord; the steering DNs
  (DNa02, DNp15 and others) drive turning.
- **Optomotor response:** the turn a fly makes to follow wide-field motion, stabilising its heading; in the fly
  it runs through the lobula plate tangential cells, including HS.
- **Hand-over:** the flyvis optic-lobe cell types whose activity is fed into the connectome.
- **Stage codes** (F0, P, R6, S and so on): see the Results table.

## Where things are

| Path | Holds |
|---|---|
| [docs/PROPOSAL.md](docs/PROPOSAL.md) | the plan |
| [docs/PREREG.md](docs/PREREG.md) | pass lines and readings written before each run, and each stage as read |
| [docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md) | what was done, mistakes included |
| [docs/RESULTS.md](docs/RESULTS.md) | each stage in short, the eye hand-over, and the caveats |
| [docs/DOOMXFLY_POSTMORTEM.md](docs/DOOMXFLY_POSTMORTEM.md) | postmortem of DOOM-x-Fly |
| [docs/DOOMXFLY_PORT.md](docs/DOOMXFLY_PORT.md) | the changes made to run DOOM-x-Fly on the Mac, described in words |
| [flybot/core.py](flybot/core.py) | the graph, the rate network and the rewired arms |
| [flybot/fetch.sh](flybot/fetch.sh), [flybot/build_graph.py](flybot/build_graph.py), [flybot/inspect_data.py](flybot/inspect_data.py) | stage F0: download, build and inspect the graph |
| [flybot/eye_flyvis.py](flybot/eye_flyvis.py), [flybot/p_stage.py](flybot/p_stage.py) | stage P |
| [flybot/f1_eye.py](flybot/f1_eye.py), [flybot/f1_states.py](flybot/f1_states.py), [flybot/f1_probe.py](flybot/f1_probe.py) | stage F1 |
| [flybot/fly_view.py](flybot/fly_view.py) | the picture and clip above ([png](results/fly_view.png), [gif](results/fly_view.gif)) |
| [flybot/r_stage.py](flybot/r_stage.py), [flybot/r2_frames.py](flybot/r2_frames.py), [flybot/r2_shift.py](flybot/r2_shift.py) | stages R and R2 |
| [flybot/r3_loop.py](flybot/r3_loop.py), [flybot/r4_track.py](flybot/r4_track.py), [flybot/r6_loop.py](flybot/r6_loop.py) | the game loop (R3, R6, R8) and the open-loop turning harness (R4, S) |
| [flybot/r5_cells.py](flybot/r5_cells.py), [flybot/r5_halt.py](flybot/r5_halt.py), [flybot/r7_cells.py](flybot/r7_cells.py), [flybot/r7b_cells.py](flybot/r7b_cells.py), [flybot/r7_sense.py](flybot/r7_sense.py), [flybot/r7c_sense.py](flybot/r7c_sense.py) | stages R5 and R7: the cells chosen, then the run |
| [flybot/spike.py](flybot/spike.py), [flybot/sp_stage.py](flybot/sp_stage.py) | stages SP and SP2: the spiking (LIF) simulator, then the run |
| `flybot/r3_run.sh` to [flybot/r8_run.sh](flybot/r8_run.sh) | the commands each game stage was run with |
| [flybot/r9a_eye.py](flybot/r9a_eye.py), [flybot/r9a_stage.py](flybot/r9a_stage.py), [flybot/r9a_run.sh](flybot/r9a_run.sh) | stage R9a: the eye's response to turning plus forward motion, the silencing run, and its commands |
| [flybot/l_stage.py](flybot/l_stage.py) | stage L |
| [flybot/s_screen.py](flybot/s_screen.py), [flybot/s_select.py](flybot/s_select.py) | stage S: the screen and its fixed selection rule |
| [flybot/bench_spmm.py](flybot/bench_spmm.py) | a benchmark of the network step (below) |
| [flybot/bench_eye.py](flybot/bench_eye.py) | an attempt to run flyvis on the Apple GPU; it does not work yet |
| [flybot/doomxfly/](flybot/doomxfly/) | scripts that run the ported DOOM-x-Fly; the port is described in [docs/DOOMXFLY_PORT.md](docs/DOOMXFLY_PORT.md) |
| [results/](results/) | small result files, committed |
| `ext/` | data, runs, environments and caches; never committed (on the lab machine, symlinks to another drive) |

**A faster network step, not used.** [flybot/bench_spmm.py](flybot/bench_spmm.py) has a short Metal kernel that
sums each neuron's inputs row by row (sparse CSR) instead of gathering every connection into a temporary and
adding it back. On the real graph it takes 2.9 ms a step for 18 instances against 95 to 193 ms for the step
used in every stage, with the same error against float64 (about 1e-6), and needs no multi-gigabyte temporary
([results/f0_bench_spmm.json](results/f0_bench_spmm.json)). It was validated after the last stage and is not
wired into `flybot/core.py`.

## How the work is run

- **Controls with every result:** no number for the real wiring without the same number for the rewired
  graphs and the no-graph arms.
- **Same rule for every graph:** the gain and every other setting is chosen by one written rule.
- **Registered first:** readings are fixed in [docs/PREREG.md](docs/PREREG.md) before a run; two failed runs end
  a stage.
- **One machine:** a Mac Studio (M5 Max, 64 GB), shared with other projects. [CLAUDE.md](CLAUDE.md) is the set of
  rules the work ran under on that machine (job queue, storage, the experiments' rules), kept for the record; it
  is not a setup guide.

## Setup

```bash
python3.13 -m venv ext/venv && ext/venv/bin/pip install -r requirements.txt
python3.12 -m venv ext/venv_flyvis        # flyvis needs Python below 3.13; versions in results/pip_freeze_flyvis.txt
bash flybot/fetch.sh                      # MaleCNS v1.0 flat files into ext/data/malecns_v1
```

`ext/` can be a folder or a symlink to a larger drive; the data and runs take tens of gigabytes. flyvis's
pretrained models go in `ext/cache/flyvis` (set `FLYVIS_ROOT_DIR=ext/cache/flyvis`). Scripts that read the
downloaded data are run as `ext/venv/bin/python -I flybot/<script>.py`; the stages are run as
modules, `python -m flybot.<stage>`, with the environment named at the top of each script or in its `_run.sh`. That
also clears the empty temp folders Metal leaves behind on a Mac.

**What you can reproduce:**

- **With MaleCNS and flyvis installed:** stages P, L, R, R3 to R8, R9a, S, SP and SP2. The game stages use Freedoom 2, which
  ships with ViZDoom.
- **Needs data not in this repository:** F1 and R2 used recorded Freedoom 2 runs with position labels
  (`ext/frames`, from a sibling project). X, X2 and X3 need the shareware `DOOM1.WAD` and DOOM-x-Fly at commit
  b606cf2 with the changes in [docs/DOOMXFLY_PORT.md](docs/DOOMXFLY_PORT.md) made; the scripts look for it in
  `ext/doomxfly` or `$DOOMXFLY_DIR`.
- **Hardware:** the scripts use the Apple GPU (`mps`) if present, else the CPU. CUDA is not wired in. flyvis runs
  on the CPU.

## References

- **MaleCNS v1.0:** FlyEM team, HHMI Janelia and Google Research. https://male-cns.janelia.org/ (CC BY 4.0)
- **flyvis:** Lappalainen et al., "Connectome-constrained networks predict neural activity across the fly visual
  system", Nature (2024). https://doi.org/10.1038/s41586-024-07939-3 ; code https://github.com/TuragaLab/flyvis
- **bIPS circuit (stage R9a):** Erginkaya et al., "A competitive disinhibitory network for robust optic flow
  processing in Drosophila", Nature Neuroscience (2025). https://doi.org/10.1038/s41593-025-01948-9
- **DOOM-x-Fly:** Aur1ety. https://github.com/Aur1ety/DOOM-x-Fly (commit b606cf2)
- **doom-fly-control:** gabrycina. https://github.com/gabrycina/doom-fly-control
- **ViZDoom:** https://github.com/Farama-Foundation/ViZDoom
- **Freedoom:** https://freedoom.github.io/

Licences and attributions are in [NOTICE](NOTICE); the code is under the Apache License 2.0 ([LICENSE](LICENSE)).
