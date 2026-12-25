# Preservation and audit — 2026-12-25

AI-written by Codex. This bundle was copied into a fresh clone of main without modifying the original directory:

`/Users/jaesonbooker/Downloads/alignment-synthcore/experiments/binary_background`

`PRESERVATION_MANIFEST.json` lists every original file, exact byte size and SHA-256, inclusion status and reason for omission. Python caches are excluded. 6 large input dumps totaling 5,946,864 bytes are excluded from Git. Decoder checkpoints are small (about 20 KB each) and retained. The larger synthetic world input dumps are omitted.

The frozen protocol and runner, original findings, records, logs and summary are byte-identical to the originals. Historical FINDINGS/README statements that artifacts are local/uncommitted describe the November run; this preservation adds a local review commit, with no push or deployment.

## Audit performed

All original file hashes were checked. The existing `analyze.py` was executed from this copied tree with omitted inputs temporarily copied from the original directory. Its saved summary reproduced exactly (JSON semantic equality). Original summary serialization was restored after comparison. No runner, training, tuning, model/API call or new seed was executed. NumPy 2.0.2 and PyTorch 2.6.0 were used.

The existing analysis verified all 108 checkpoint hashes and six world hashes. Added `audit_saved_parameters.py` independently recomputes all 108 NumPy decoder recoveries and held-out reconstructions, extending the original saved three-reconstruction audit without fitting anything. Maximum recovery discrepancy was 1.1920928955078125e-7; maximum absolute reconstruction discrepancy was 3.814697265625e-6. Results are in `outputs/preservation_audit.json`; the original `outputs/audit.json` remains unchanged.

## Repeat the audit

The bare Git bundle cannot run `python3 analyze.py` without the omitted input files. Restore each manifest entry marked `Large input/activation dump` from the original directory to the same relative path, after checking its size and SHA-256. Do not restore caches. No downloading or reconstruction is required. From this experiment directory run:

```sh
python3 analyze.py
python3 audit_saved_parameters.py
```

Remove the temporarily restored dumps afterward. These are audit inputs, not newly generated data. The new audits and preservation notes are outside the frozen-run hash contract. Keeping hashes does not back up the omitted inputs; their only verified location remains the original directory above.

## Interpretation

Calibration only. Preserve the negative results, feasibility checks and limits in FINDINGS.md. No confirmation claim, catalogue verdict or direction signal is changed.
