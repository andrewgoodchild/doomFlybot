# doomFlybot

Does the fruit fly connectome (MaleCNS v1.0, Janelia and Google) carry anything useful for playing Doom that
degree-matched, type-matched or random null connectomes of the same size do not?

![A run through MAP01: the game frame, the two eyes' input and seven cell types](results/fly_view.gif)

*What the model fly sees on one run through the first map. Details [below](#what-the-model-fly-is-shown).*

## Answer

**No, not for playing Doom.** A public project, [DOOM-x-Fly](https://github.com/Aur1ety/DOOM-x-Fly), runs the
connectome as a fixed network inside a Doom agent. Its README says the open question is whether random wiring would do
the same, and that this has not been tested on that level. We tested it:

| Network between the eye and the trained readout | Level exits in 100 games |
|---|---|
| Real fly wiring | 46 |
| Same degrees and weights, connections swapped | 49 |
| Connections shuffled inside each cell-type block | 48 |
| Random graph of the same size | 44 |
| No network: the readout sees the eye directly | 37 |

The author reports 57 exits. With one training run a graph, a gap under about 15 exits would not have been seen. The
agent is a trained readout copying a scripted navigator that reads the map; the connectome in the middle can be swapped
for a random network ([postmortem](docs/DOOMXFLY_POSTMORTEM.md)). A second test, reading the player's own motion from
the network, came out the same way (stage F1).

**One fly reflex does work in the model: the optomotor response.** With no trained readout, motion across the eyes
drives the fly's HS cells and, through them, the descending neuron DNp15, with the right sign for a turn that steadies
the heading. In the game this cancels 57 % of an imposed drift.

- **The detail of the wiring is not needed.** Graphs that keep only each neuron's cell type, side and visual column do
  as well.
- **It beats random graphs, on thin evidence.** The real graph held more than each of five random graphs, on all nine
  views. If it were just another random graph it would still come first of six one time in six, so this is suggestive.
- **It is not a good controller.** A plain image-shift estimate with no neurons holds 52 % at gain 1, and 86 % with
  smoothing and a higher gain while turning far less.
- **It is given the player's true heading.** The signal has a resting value subtracted, looked up by the exact heading
  in a table measured beforehand while standing still, and is divided by its own spread. No readout is trained, but a
  fly has no such table.

**Other fly computations mostly fail.** Looming detection and steering by smell do not work in the rate model. In a
spiking model one smell (food with the pheromone cVA) does push DNp15 toward its side, again at the level of cell types.
Silencing PS321 (bIPS), a cell of the course-control circuit, biases DNp15 weakly toward the side flies drift to; its
effect at forward speed does not appear.

## Limits

- **It is about this model.** Every neuron follows the same rate equation with one global gain; synapse counts set the
  weights and predicted transmitters the sign. There are no gap junctions, neuromodulators, plasticity or body. The eye is
  a separate fitted model (flyvis), handed over to the graph
  ([how](docs/RESULTS.md#what-the-connectome-gets-from-the-eye)). It is not an emulated fly brain.
- **The type-level conclusion is weaker than it sounds.** Cell types with one neuron a side, such as the HS cells and
  DNp15, have no partners to swap with, so the type-preserving nulls leave the last steps of the reflex exactly as they
  are ([caveats](docs/RESULTS.md#methodological-caveats)).
- **One male fly.** Responses to cVA differ between the sexes, so the smell stages say nothing about a female connectome.
- **The reflex is not shown to help play.**

## How it was tested

- **Controls on everything.** Every number for the real connectome sits beside the same number for rewired graphs (up to
  25), each set up by the same written rule.
- **No trained readout where it matters.** From stage R on, named neurons the fly uses are read directly: HS and DNp15
  for turning, LPLC2 for looming, DNa02 for smell, the b1 motor neuron for the haltere.
- **Pre-registered.** Pass lines were written in [docs/PREREG.md](docs/PREREG.md) before each run, and two failed runs
  end a stage. **The public history shows this only for stages SP2 and R9a:** the earlier commits were squashed into one
  before release, so for the other stages the dates in that file are our word.
- **One machine:** a Mac Studio (M5 Max, 64 GB).

## Results

A section on each stage, with its table, is in [docs/RESULTS.md](docs/RESULTS.md).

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
| R6 | With brighter frames and a measure a spinning player cannot pass, does the reflex hold the heading in the game? | Yes. The real graph holds 57 % of an imposed drift by its motion reflex, with no trained readout. A random graph holds 33 %, so by the registered line wiring does not show; the real graph is higher on every view. |
| R7 | Does smell on one antenna turn the steering neurons toward it? | No. The real graph gives a tiny turn toward the smell, smaller than in 8 of 25 scrambled graphs. |
| R7b | Do single smell channels on one antenna (vinegar DM1 and VA2, the pheromone cVA via DA1, and both) turn the steering neurons toward them? | No. Turns toward the smell 0.0001 for food and 0.0003 for both, below the 0.001 floor and larger than only 18 and 16 of 25 scrambled graphs. The model has no near-side release difference and no electrical synapses, both used by the fly. |
| R7c | With near-side release added to every graph, do the food channels turn the steering neurons toward the smell? Does food odour strengthen wind-driven steering? | No to both. The turn is 0.00003 for food and 0.00007 for both, smaller than without the rule because the gain rule then picks a lower gain; the gating is −0.00004. All below the 0.001 floor. |
| SP | In a spiking model (Shiu and others 2024 constants), do the turn and smell results hold? | Turn, yes and again type-level: real and both type-and-column rewires turn, no scrambled graph does. Smell on DNa02, no (+0.07 and −1.18 Hz). Unregistered: DNp15 moves toward food with cVA, +266 Hz, beyond every scrambled graph but matched by the type-level rewires. |
| SP2 | Registered after SP: with new random numbers on the same graphs, does smell on one side move DNp15 toward it? | Food with cVA, yes: +272 Hz, beyond all 25 scrambled graphs, and both type-and-column rewires do the same (type-level). Food alone, no: +10 Hz, beyond only 21 of 25. |
| R8 | Does the real graph hold the heading better than each of five random graphs? | Yes. It holds 57 % against −48 % to 33 % for the random graphs, and is higher than every one on all nine views. Five graphs are few: first of six happens one time in six by luck. Graphs keeping each cell's type and side still match it (R6). |
| R9a | Does silencing PS321 (bIPS), an inhibitory cell of the course-control circuit, do in the model what it does in flies? | Half. Silencing one side biases DNp15 toward the side flies drift to, and the bias reverses when the synapses are swapped (small, type-level). PS321 makes no difference to how the turn signal holds up at forward speed. |
| L | With a fairer hand-over and a finer gain search, do the looming cells respond to growth? | No. LPLC2 still responds more to a darkening disc than a growing one (37 % prefer growth; the line was 60 %). Looming is closed in this model. |
| S | Is there any descending neuron whose turn signal a rewire keeping each cell's type and side breaks? | No. Of 384, 45 follow the turn on the real graph; none beats both type-and-side rewires by the 0.15 margin (best 0.06). Random graphs are far below. So the test S2 is not run. |

**Status:** closed on 2026-12-17, with a few stages added since; the last, R9a, was read on 2026-12-30. F2 and F3 were not
run. R9b, R9a's circuit in closed loop in the game, needed all four of R9a's pass lines; two passed, so it is not planned.

## What the model fly is shown

A recorded run through Freedoom's MAP01, 120 frames (3.4 seconds of play) at about half speed. The right half of the
screen goes to the right eye and the left half, mirrored, to the left. Each eye is 721 columns, and the screen half fills
the inner two thirds of it. The lower panels are cell types in the eye model, drawn as voltage minus its value under a
grey screen; the motion cells T4a to T4d respond where a bright edge sweeps across the eye. Description only; made by
[flybot/fly_view.py](flybot/fly_view.py).

## Where things are

| Path | Holds |
|---|---|
| [docs/PREREG.md](docs/PREREG.md) | pass lines and readings written before each run, and each stage as read |
| [docs/RESULTS.md](docs/RESULTS.md) | each stage in short, the eye hand-over, and the caveats |
| [docs/DOOMXFLY_POSTMORTEM.md](docs/DOOMXFLY_POSTMORTEM.md), [docs/DOOMXFLY_PORT.md](docs/DOOMXFLY_PORT.md) | the DOOM-x-Fly rerun; how it was ported and run, in words |
| [docs/PROPOSAL.md](docs/PROPOSAL.md) | the plan |
| [flybot/core.py](flybot/core.py), [flybot/spike.py](flybot/spike.py) | the graph, the rate network and the rewired arms; the spiking simulator |
| [flybot/](flybot/) | one script a stage, named after it (`r6_loop.py`, `r9a_stage.py`), with the `_run.sh` it was run with. [r4_track.py](flybot/r4_track.py) also serves S, [r6_loop.py](flybot/r6_loop.py) also R8, [r7_sense.py](flybot/r7_sense.py) also R7b, [sp_stage.py](flybot/sp_stage.py) also SP2 |
| [flybot/doomxfly/](flybot/doomxfly/) | checks of the DOOM-x-Fly port |
| [results/](results/) | small result files, committed |
| `ext/` | data, runs, environments and caches; never committed |

## Setup

```bash
python3.13 -m venv ext/venv && ext/venv/bin/pip install -r requirements.txt
python3.12 -m venv ext/venv_flyvis        # flyvis needs Python below 3.13; versions in results/pip_freeze_flyvis.txt
bash flybot/fetch.sh                      # MaleCNS v1.0 flat files into ext/data/malecns_v1
```

`ext/` can be a folder or a symlink to a larger drive; the data and runs take tens of gigabytes. flyvis's pretrained
models go in `ext/cache/flyvis` (set `FLYVIS_ROOT_DIR=ext/cache/flyvis`). Scripts that read the downloaded files are run
as `ext/venv/bin/python -I flybot/<script>.py`; the stages as modules, `python -m flybot.<stage>`, with the environment
named at the top of each script or in its `_run.sh`.

- **With MaleCNS and flyvis installed you can run** stages P, L, R, R3 to R8, R9a, S, SP and SP2. The game stages use
  Freedoom 2, which ships with ViZDoom.
- **Needs data not in this repository:** F1 and R2 used recorded Freedoom 2 runs with position labels. X, X2 and X3 need
  the shareware `DOOM1.WAD` and DOOM-x-Fly at commit b606cf2, changed and run as [docs/DOOMXFLY_PORT.md](docs/DOOMXFLY_PORT.md)
  describes.
- **Hardware:** the scripts use the Apple GPU (`mps`) if present, else the CPU. CUDA is not wired in. flyvis runs on the
  CPU.

## Terms

- **Null model:** a copy of the connectome with synapses reassigned under a stated rule. Degree-preserving (N1) keeps each
  neuron's in- and out-degree and weights; type-preserving nulls shuffle only between neurons of the same cell type (and
  side, and visual column where stated); a random graph keeps only the size.
- **Readout:** the decoder from neuron activity to game actions or to self-motion.
- **Descending neuron:** a neuron running from the brain to the ventral nerve cord; DNa02, DNp15 and others drive turning.
- **Optomotor response:** the turn a fly makes to follow wide-field motion, which steadies its heading.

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
