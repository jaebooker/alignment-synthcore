# Preservation and audit — 2026-12-25

AI-written by Codex. This bundle was copied into a fresh clone of main without modifying the original directory:

`/Users/jaesonbooker/Downloads/alignment-synthcore/experiments/local_three_pilots`

`PRESERVATION_MANIFEST.json` lists every original file, exact byte size and SHA-256, inclusion status and reason for omission. Python caches are excluded. 60 large input dumps totaling 39,853,968 bytes are excluded from Git. Decoder checkpoints are small (about 20 KB each) and retained. The larger synthetic world input dumps are omitted.

The frozen protocol and runner, original findings, records, logs and summary are byte-identical to the originals. Historical FINDINGS/README statements that artifacts are local/uncommitted describe the November run; this preservation adds a local review commit, with no push or deployment.

## Audit performed

All original file hashes were checked. The existing `analyze.py` was executed from this copied tree with omitted inputs temporarily copied from the original directory. Its saved summary reproduced exactly (JSON semantic equality). Original summary serialization was restored after comparison. No runner, training, tuning, model/API call or new seed was executed. NumPy 2.0.2 and PyTorch 2.6.0 were used.

The three-pilot analysis independently verified all 168 decoder recoveries (maximum discrepancy 1.7881393432617188e-7), and `audit_reconstruction.py` verified all 168 held-out reconstructions with the same maximum absolute discrepancy. Its saved reconstruction audit reproduced exactly.

## Repeat the audit

The bare Git bundle cannot run `python3 analyze.py` without the omitted input files. Restore each manifest entry marked `Large input/activation dump` from the original directory to the same relative path, after checking its size and SHA-256. Do not restore caches. No downloading or reconstruction is required. From this experiment directory run:

```sh
python3 analyze.py
python3 audit_reconstruction.py
```

Remove the temporarily restored dumps afterward. These are audit inputs, not newly generated data. The new audits and preservation notes are outside the frozen-run hash contract. Keeping hashes does not back up the omitted inputs; their only verified location remains the original directory above.

## Interpretation

Calibration only. Preserve the negative results, feasibility checks and limits in FINDINGS.md. No confirmation claim, catalogue verdict or direction signal is changed.
