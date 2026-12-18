# doomFlybot: proposal

Written 2026-12-02, before any run.

## The question

Several projects have a fruit-fly connectome "playing Doom". In all of them a trained part sits in front of or
behind the wiring. The question that matters is whether the fly's specific wiring adds anything, or whether any
network of the same size would do.

**That question is partly answered already, and the answer so far is no.**

- **doom-fly-control** (gabrycina) trained the same agent through the real wiring, wiring reconnected at random
  and no wiring, 100 seed-matched games each on the five standard ViZDoom scenarios. The scores are the same
  (19.1 / 19.6 / 19.3 kills on defend-the-center). The untrained whole-brain demo is matched by a robot that
  always turns slightly right, walks and shoots.
- **DOOM-x-Fly** (Aur1ety) runs the wiring frozen with a trained readout and finishes E1M1 in 57 of 100 games.
  Its author has not run the random-wiring control on the level, and says an earlier test on a simpler scenario
  suggested random wiring carries at least as much signal.
- **Outside Doom the literature is split.** One study finds the advantage disappears under shared
  initialisation and degree-preserving controls (arXiv 2604.04033). Two report an advantage over
  degree-preserving rewires (arXiv 2602.17997 on a simulated fly body, arXiv 2610.10014 on cognitive tasks).

So this project does not ask "can the fly play Doom". It asks three narrower things that are still open.

## What is still open

1. **Does the frozen wiring pass on more of what a player needs to know than rewired controls do?** Measured
   offline, with linear probes, on recordings that already exist. No agent, no reward.
2. **Do the fly's own reflex circuits respond to Doom's version of their stimulus?** A fireball flying at the
   player is a looming object, and the fly has a known looming-to-escape pathway. This needs no trained readout
   at all, and is the place where the real wiring is most likely to beat a rewired one.
3. **Does the wiring matter on a whole level?** The control DOOM-x-Fly did not run, on a sibling project's MAP01
   exit task, where a plain CNN agent's numbers are already known.

## Stages

Each stage gets its pass lines in `docs/PREREG.md` before it runs. Stages are ordered light to heavy, because
the machine is shared.

| Stage | Question | Cost |
|---|---|---|
| F0 | What is in the data, and how fast can this Mac step the network? | Minutes. A 1.2 GB download, a schema dump, a short benchmark |
| P | Positive control: on flashes, gratings and an expanding disc, do the early visual cells, the motion cells and the looming cells respond as the published physiology says? | Minutes. Gates F1 and F2 |
| F1 | Probes: turn rate, forward speed and distance to the wall ahead, read linearly from the core's state, real wiring against the null ladder | Hours. Sized by F0's benchmark |
| F2 | Reflexes: do the looming-escape cells fire for an approaching fireball and not a receding one, and does that go away under rewiring? | Hours. A few thousand short clips |
| F3 | The whole level: eye, frozen core and a PPO readout on MAP01, real wiring against the ladder | Days. Run only if F1 or F2 shows an effect, or by decision to record the null |

## The network

- **Data:** MaleCNS v1.0 flat files (CC BY 4.0): neuron annotations, neurotransmitter predictions and the
  connection-weight table.
- **Core:** a rate network on the wiring, never trained. A connection's strength is its synapse count; its
  sign comes from the sending neuron's predicted transmitter. One global gain is set by a written rule.
- **Eye:** game pixels drive the first visual cells, laid out by their position in the eye. How this is done
  depends on what F0 finds in the annotations. It is the largest source of doubt in every existing demo, so
  every stage carries an arm with the eye's layout shuffled.
- **Readout:** from the descending and visual projection neurons only, the cells that carry signals out of
  the visual system and the brain. Linear probes in F1, none in F2, a small trained policy in F3.

## The null ladder

Every result for the real wiring is reported beside all of these.

| Arm | What it keeps |
|---|---|
| Real | everything |
| Weights shuffled | the graph; strengths permuted across connections |
| Signs shuffled | the graph and strengths; which neurons excite and inhibit permuted |
| Degree-preserving rewire | each neuron's number of inputs and outputs |
| Type-preserving rewire | how strongly each cell type connects to each other type; not which cell to which |
| Type-and-column rewire | the same, and also each connection's offset between eye columns, so the eye's map survives |
| Random | number of neurons and connections only |
| No core | readout straight from the eye's output |
| Shuffled eye | real wiring, eye layout permuted |

Each graph has its gain set by the same rule. Each rewired arm is drawn several times.

## What would count

- **For the wiring:** the real arm beats every rewired arm, in every draw, by more than the spread between
  draws, on a measure fixed in advance.
- **Against it:** the real arm sits inside the rewired arms' range. Given the prior work this is the expected
  result for F1 and F3, and it will be reported as such.
- **Type-level structure only:** the real arm matches the type-preserving rewire and beats the others. That
  would say the cell types matter and the individual wiring does not.

## Limits known in advance

- **The simple model may not see motion.** One time constant gives the motion cells nothing to compare.
  Stage P tests this before any Doom frame is shown, and `PREREG.md` says what follows if it fails.
- **A wiring map is not a brain.** No membrane dynamics, no neuromodulation, no plasticity, no gap junctions.
- **The eye is built here.** A fly sees nearly all round at low resolution; Doom shows 90 degrees.
- **Doom is not a fly's task.** A null on F1 and F3 says little about the connectome and something about the
  demos. F2 is the stage that tests the wiring on its own ground.
- **One Mac, shared.** Sample sizes follow what F0's benchmark allows.

## References

- MaleCNS v1.0, HHMI Janelia and Google Research: https://male-cns.janelia.org/download/
- Aur1ety/DOOM-x-Fly; gabrycina/doom-fly-control; nonatofabio/doomfly-rl; nftechie/doomfly (GitHub). READMEs only.
- arXiv 2604.04033, 2602.17997, 2610.10014. Abstracts only.
- Shiu et al. 2024, the whole-brain spiking model whose sign convention is the starting point. Not yet read.
