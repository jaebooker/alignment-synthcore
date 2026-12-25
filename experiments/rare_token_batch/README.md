# Rare-token batch composition calibration

Requested follow-up to Commons `proposal-batchtopk-sae-lm-1`. See PROTOCOL.md for the design frozen before training. This is a standalone pilot; it does not alter historical Synthcore results or the public catalogue.

Run from any directory with Python, torch, transformers, datasets, and numpy installed:

```sh
HF_HUB_DISABLE_XET=1 python3 run.py
python3 analyze.py
```

The runner refuses to append to existing training records. Preserve an existing output directory before any new run; changing settings requires a new named calibration protocol. Outputs include frozen code/protocol hashes, exact input provenance and tensors, and one JSONL record per fitted SAE. `summary.json` aggregates seeds within four text shards, never treating injected tokens as independent inference units.

The 256-step, 128-latent implementation is intentionally a small local feasibility study. It is not the historical 3,000-step GPU experiment or a full replication of the BatchTopK paper. “Rare” refers to known injected directions; native semantic feature recovery and rare lexical tokens are not evaluated. Reconstruction diagnostics are training loss, not held-out generalization metrics. Random and concentrated conditions differ in within-batch composition and resulting SGD order; the study does not separate those mechanisms.

Operational note: the first extraction attempt stalled downloading model weights through Xet, produced no activations or training records, and was terminated. Restart used HF_HUB_DISABLE_XET=1 with the same frozen design. No paid services used.
