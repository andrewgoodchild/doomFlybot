# How DOOM-x-Fly was ported to the Mac (stage X)

Stage X ran DOOM-x-Fly ([Aur1ety/DOOM-x-Fly](https://github.com/Aur1ety/DOOM-x-Fly), commit b606cf2) on an
Apple-silicon Mac. That repository has no licence file, so its code is not copied here; this page describes the
changes in words. They touch five files and come to about 60 changed lines. None changes the model, the
training recipe or the scoring; they work around PyTorch operations the Apple GPU (MPS) lacks or gets wrong, and
add three switches the stage needed.

## Workarounds for the Apple GPU

1. **`index_copy` (in `flybrain/model/core.py` and `flybrain/model/gain.py`).** MPS lacks
   `Tensor.index_copy`. A small helper clones the tensor and assigns by index instead. The indices are unique
   at every call site, so the result is the same. Used wherever the clamped cells' values are written into the
   state (the rate, the resting state, the time constants and the bias).
2. **Sparse matrices in the eye's sampler (`flybrain/vision/frontend.py`).** MPS has no sparse CSR tensors. On
   MPS the sampler's sparse matrices are built on the CPU and stored dense on the GPU (they are small), and the
   sparse products become dense products. On other devices the original code runs unchanged.
3. **Writes into slices (`flybrain/vision/frontend.py`).** Two operations that write in place into a slice of a
   larger tensor (an `index_select` with `out=` into one slot, and an in-place multiply-add on a view) gave wrong
   values on MPS. Each is replaced by computing the result and assigning it to the slice.

## Switches added

4. **Graph and output paths (`flybrain/train/level_bc.py`).** The graph file and the output folder, fixed in
   the original, are read from environment variables (`FLYBRAIN_SUBGRAPH`, `FLYBRAIN_LEVEL_OUT`) with the
   original values as defaults, so the same pipeline runs on the real graph and on each rewired one.
5. **Backend and chunk size (`flybrain/model/core.py`, `flybrain/train/bc.py`).** The sparse backend and the
   reference kernel's chunk size can be set from the environment (`FLYBRAIN_BACKEND`, `FLYBRAIN_REF_CHUNK`),
   with the original values as defaults.
6. **A no-graph readout, `eye` (`flybrain/train/bc.py`, `flybrain/train/level_bc.py`; stage X2).** The core is
   not stepped. The readout gets a fixed random sample of the clamped eye cells (seed 0), as many as the
   original `dn_vpn` readout reads (10,511, settable as `FLYBRAIN_EYE_N`). Its features are their drive averaged
   over the substeps, and the change since the last frame, normalised as in the original.

## How each graph was run (stages X and X2)

The scripts that did this followed the author's own closely, so they are not included. They ran the author's training
module (`flybrain.train.level_bc`) once for each graph, with `FLYBRAIN_SUBGRAPH` pointing at the graph file and
`FLYBRAIN_LEVEL_OUT` at a folder of its own:

1. **Demonstrations:** the same 200 runs of the scripted navigator for every graph.
2. **Round 0:** compute the readout features on the demonstrations (batch 64) and fit the 256-unit head.
3. **Rounds 1 to 3:** let the last round's agent play 48 games with the navigator labelling each step, the navigator
   steering 0.5, 0.3 and 0.15 of the time (seeds from 51,000, 52,000 and 53,000, actions sampled); then recompute the
   features and refit on everything so far.
4. **Temperature:** play 32 games (seeds from 10,000) at each of 0.75, 1.0, 1.25 and 1.5; keep the one with the most
   exits, ties broken by mean progress.
5. **Final:** 100 games on seeds 20,000 to 20,099 at that temperature, and 100 more with the frames scrambled.

16 game workers, on the Apple GPU. The graphs were the author's subgraph and three from the author's own generators
(N1, N2a, N4, seed 0); the no-graph arm used the `eye` readout above.

## The descending-neuron fit (stage X3)

This used the cached round-0 features of the real, N1, N2a and N4 graphs and played no game. The columns of the 1,312
descending neurons were kept (rates and first differences), standardised on the training rows, and a head fitted with the
author's settings: a tenth of the episodes held out, 20 epochs of AdamW (learning rate 0.003, weight decay 0.0001,
cosine schedule), batches of 1,024, label smoothing 0.05, best epoch kept. Two heads, linear and 256-unit, three seeds
each; the seed sets the held-out episodes and the starting weights.

## What is here

[`flybot/doomxfly/`](../flybot/doomxfly/) holds three short checks of the port, which call the author's package and need
the checkout. The results are in [`results/doomxfly/`](../results/doomxfly/), and the account is in
[DOOMXFLY_POSTMORTEM.md](DOOMXFLY_POSTMORTEM.md).
