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

## Running it

The scripts in [`flybot/doomxfly/`](../flybot/doomxfly/) run the author's pipeline for any graph file. They look
for the checkout in `ext/doomxfly` or `$DOOMXFLY_DIR`. The results are in [`results/doomxfly/`](../results/doomxfly/),
and the account is in [DOOMXFLY_POSTMORTEM.md](DOOMXFLY_POSTMORTEM.md). Until 2026-12-17 this repository held
the diff itself (`results/doomxfly/port.patch`); it was removed because it quoted unlicensed code.
