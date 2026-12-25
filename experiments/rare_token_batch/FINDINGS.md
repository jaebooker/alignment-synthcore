# Rare-token batch composition: completed calibration

2026-11-11. **The local feasibility pilot completed, but did not support the proposed BatchTopK benefit.** All four text shards had negative seed-averaged BatchTopK-minus-TopK rare and frequent recovery differences in both compositions. No confirmation study was registered or run.

32 SAE fits: four disjoint eight-article shards × two initialization/planting seeds × two compositions × two methods. Frozen Pythia-70m residual activations, 16,384 tokens total; 256 optimizer steps per fit. This is calibration on one model/layer/corpus and a small dictionary, not a confirmatory rejection of BatchTopK generally.

| Composition | Rare TopK | Rare BatchTopK | Rare difference | Frequent difference |
|---|---:|---:|---:|---:|
| Random | 0.9120 | 0.8714 | −0.0406 | −0.1208 |
| Concentrated | 0.7760 | 0.6480 | −0.1280 | −0.1018 |

Recovery here means mean maximum signed cosine similarity (MMCS) between the planted direction and learned normalized decoder directions. Frequent TopK/BatchTopK means were .9568/.8360 (random) and .9424/.8406 (concentrated). The rare method difference became .0874 more negative under concentration, descriptively. The original candidate asks for a rare advantage lower bound above +.02 and frequent loss no more than .01; even these pilot point estimates point the other way. No confidence bounds or confirmatory pass/fail claim are assigned.

## Validation and feasibility

All 32 unique records are finite. Input, code and protocol hashes verified; all 32 article hashes are unique across shards. The oracle planted dictionary scored one. Every epoch uses every token exactly once. Actual average nonzero activity is exactly 8.0 for both methods in every fit. Initialization, data exposure, learning rate, dictionary size and optimizer-step counts match; elapsed time is logged, not forced equal. The concentration intervention increased batch rare-count dispersion in every seed/shard pair. Baseline rare MMCS has headroom in both conditions, with nontrivial fraction-above-.9 recovery. All prospectively stated feasibility checks passed.

Seed-averaged rare differences by shard: random [−.0795, −.0459, −.0222, −.0148]; concentrated [−.0858, −.2246, −.0747, −.1269]. Their sample SDs are .0291 and .0682. A normal-approximate sensitivity calculation gives 17 and 92 shards to detect a hypothetical +.02 difference against zero at 80% power. These four-shard variance estimates are unstable, the observed effects are negative, and those counts do **not** power a lower bound above +.02, the frequent noninferiority condition, or multiplicity. They are not a registration or recommended sample size.

## Scope and next decision

Do not advance this positive-benefit candidate to confirmation on this evidence. A separately frozen calibration could investigate training duration, dictionary size and injection magnitude, with matched tuning budgets; any chosen variant would need fresh confirmation articles and prospective power/multiplicity rules. No tuning was performed after viewing these results.

These are artificial rare directions, not rare vocabulary or native semantic features. The simplified SAE omits auxiliary losses and other full-paper details. Constant-amplitude planting, no parent-child dependence, 128 latents and 256 steps limit generalization. Article identities are disjoint; topic independence or absence from LM pretraining is not established. Concentration also changes SGD sequence; the study does not separate this from batch allocation. Reconstruction diagnostics are training loss. Decoder checkpoints were not retained, so rerunning training is needed for new decoder-based analyses.

## Artifacts and reproduction

- `PROTOCOL.md`: pre-extraction design.
- `run.py`, `analyze.py`: extraction/training and checked aggregation.
- `outputs/freeze.json`, `outputs/inputs.json`: hashes and source/article provenance.
- `outputs/activations.pt`: exact activations and token IDs.
- `outputs/records.jsonl`, `outputs/summary.json`: per-fit records and shard aggregation.
- `run-http.log`: completed run log (~371 seconds including download; ~10 seconds total SAE fitting).

Initial Xet weight download stalled and was terminated before extraction/training. HTTP fallback completed with the same protocol. No paid compute, API inference, public-site changes, commits or pushes. Historical experiment records and unrelated working-tree edits were preserved.

Method reference: [Bussmann, Leask and Nanda, BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410).
