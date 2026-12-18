# DOOM-x-Fly: a postmortem

Written 2026-12-04, after rerunning the project (Aur1ety's DOOM-x-Fly, commit b606cf2) on this Mac and adding
the control it lacked. The registration and reading are in `docs/PREREG.md`, stage X. The port is
described in [DOOMXFLY_PORT.md](DOOMXFLY_PORT.md).

## What the project claims and what it is

**The claim:** an agent built on the fly connectome finishes Doom's first level in 57 of 100 runs.

**The machine:**

- **Eye:** a hand-built motion detector, not taken from the connectome.
- **Core:** 138,968 MaleCNS neurons and 4.6 million connections run as a fixed rate network. One number, the
  overall gain, is set by rule. No connection is trained.
- **Readout:** a trained 256-unit network reading 10,511 neurons, of which 9,199 are visual projection
  neurons and 1,312 are descending neurons.
- **Teacher:** a scripted navigator that reads the game's map and its own position. The readout is trained
  to copy it, with three rounds of correction.
- **Play:** actions are sampled with added randomness (temperature 1.25 in the author's run).

## What I found

| Graph | Final exits of 100 | With scrambled frames |
|---|---|---|
| Real fly wiring | 46 | 0 |
| N1: same degrees and weights, connections swapped | 49 | 0 |
| N2a: connections shuffled inside each cell-type block | 48 | 0 |

- **The result reproduces.** 46 exits against the author's 57, on different hardware with a ported kernel.
  The data ledger, the subgraph counts and the gain scale all matched the author's figures before training.
- **The wiring is not what does it.** Two graphs with the fly's wiring destroyed score the same, and fit the
  teacher equally well (91 to 92 % of held-out decisions for all three).
- **The agent does use its eye.** Scrambling the frames takes every graph to zero.

So the honest description is: a trained readout, on a fixed recurrent network of fly-like size and
statistics, fed by a hand-built eye, can copy a scripted navigator well enough to finish E1M1 about half the
time. The connectome supplies the network's size and connection statistics, and nothing more that this task
can detect.

## Why the wiring cannot show up here

- **The readout sits one step from the eye.** Seven in eight readout neurons are visual projection neurons,
  which take input directly from the clamped visual cells. A trained network on 10,511 mixed visual signals
  has what it needs whatever lies deeper.
- **The teacher sets the ceiling.** The agent is scored on copying a navigator that cheats with map
  knowledge. Any feature set rich enough to copy it scores alike.
- **Sampling noise does part of the work.** At low temperature every graph times out (1 to 3 exits of 32);
  the exits appear only as randomness is added. Getting unstuck is done by the dice.
- **This matches our own stages.** Stage P found the model computes neither direction nor looming in the fly
  graph, and F1 found the real wiring no better than rewired graphs for reading out self-motion.

## What the author did well

- **Candid write-up:** the README states its limits and reports validation swings from 16 % to 69 %.
- **Reproducible data:** a ledger of inputs with counts that matched exactly here.
- **Controls were built:** generators for N1, N2a, N8 and N4 are in the repository.
- **A scrambled-frames check** was run and reported.

## What was missing or wrong

- **No agent was trained on a rewired graph.** The generators exist; the comparison that decides the claim
  was not run. It costs about as much as the main run.
- **N2a fails its own check:** the generator makes 3,917 self-connections and its test rejects them.
- **Both rewires also scramble the eye's outgoing connections,** so they change where on the retina each
  cell looks, not only the deeper wiring. They are harsher than "same eye, different brain", and still
  score the same.
- **README gaps:** the subgraph and geometry steps need arguments that are not written down, and one test
  file belongs to the author's cluster and fails elsewhere.
- **One training run,** with a temperature picked by the author, and no interval on run-to-run spread.

## Limits of my rerun

- **One training run per graph.** Gaps of 2 or 3 exits are noise; a real gap under about 15 exits would not
  have been seen.
- **Temperature range:** the real graph chose the top of my range (1.5) and might do better above it.
- **A port fault of mine** (two operations that give wrong values on the Apple GPU) wasted the first launch.
  It was caught at round 0, before any agent played, and fixed to match the CPU path to 1e-5.
- **Not run:** a no-graph arm, a random graph, the N8 and N4 controls, a second seed.

## The follow-up: a random graph, and no graph (stage X2, 2026-12-05)

| Arm | Final exits of 100 (95 % interval) | Round-3 agreement with the teacher | With scrambled frames |
|---|---|---|---|
| Real fly wiring | 46 (36 to 56) | 0.915 | 0 |
| N4: random graph, same size and weights | 44 (34 to 54) | 0.926 | 0 |
| No graph: the head reads 10,511 eye cells directly | 37 (28 to 47) | 0.917 | 0 |

- **A random graph does as well.** Not even the connectome's statistics are needed.
- **No graph at all comes within the registered 10-exit line,** by one exit. It copies the teacher as well as
  any graph but dies more often in play (60 of 100). A real shortfall of about ten exits is not ruled out.
- **Read only from the 1,312 descending neurons** (stage X3, no game), the real wiring copies the teacher
  worse than the swapped and random graphs: 0.71 against 0.80 with a linear head.

The agent is the eye and the trained head. A graph between them, of any wiring, adds at most a few exits.
