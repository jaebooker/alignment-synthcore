# Does background quantization consume the dictionary?

2026-11-11. **Completed calibration; the prespecified parameter-matched contrast did not reach the proposed +.10 interaction target.** All feasibility checks passed. This pilot does not justify advancing the candidate as a positive confirmed mechanism result.

Candidate: `proposal-binary-sparse-coding-1`. Six independent synthetic worlds × two planted-feature amplitudes × three dense-background variances × three methods = 108 fits, 1000 steps each, about 46 seconds total fitting on local CPU. No paid compute or model calls. No confirmation or post-result tuning.

The interaction is the recovery gain from removing background noise for binary coding, minus the corresponding gain for continuous coding. Positive means binary benefits more. Recovery means mean maximum signed cosine similarity (MMCS) to known planted directions.

| Feature amplitude | Primary: binary vs parameter-matched continuous | Diagnostic: binary vs original TopK |
|---|---:|---:|
| 1 | −0.0212 | −0.0258 |
| 2 | +0.0381 | +0.1280 |

The higher-amplitude original-TopK point estimate exceeds +.10, but selecting that comparison after seeing results would change the frozen primary contrast. The parameter-matched comparison gives a smaller effect. No confidence lower bound or confirmatory success is claimed for either comparison. Six-world sample SDs for the primary interaction are .0294 and .0360. No powered confirmation sample size is recommended from these pilot estimates.

## Recovery and held-out reconstruction

Each cell is recovery MMCS / held-out summed squared reconstruction error per row. Lower reconstruction error is better; the noise level changes the reconstruction task.

| Amplitude | Background variance | Binary | Scaled continuous | Original TopK |
|---|---|---|---|---|
| 1 | 0 | .9525 / .4942 | .9996 / .0201 | .9996 / .0171 |
| 1 | .25 | .6417 / 7.4826 | .8608 / 7.0215 | .8768 / 7.0105 |
| 1 | 1 | .4101 / 26.3335 | .4359 / 25.9239 | .4314 / 25.7038 |
| 2 | 0 | .9121 / 2.3678 | .9996 / .0887 | .9995 / .0964 |
| 2 | .25 | .9313 / 9.1131 | .9925 / 7.5037 | .9917 / 7.5363 |
| 2 | 1 | .6751 / 29.7472 | .8008 / 28.5928 | .8905 / 28.0678 |

Binary recovery at amplitude2 is slightly higher with intermediate noise than with none. That nonmonotonicity cautions against a simple “less background always improves binary recovery” interpretation. This design measures the predicted interaction, not decoder capacity allocation directly.

## Checks and limitations

All 108 unique records are finite; source/protocol hashes, six world hashes and all checkpoint hashes verified. Oracle recovery equals one. Mean training loss declined from first100 to last100 steps in every method/amplitude/noise stratum. Clean continuous recovery exceeds .70, binary clean recovery is not floored, and actual activity matches within the frozen 1%-of-k tolerance. No negative learned scales occurred, so effective signed decoder recovery agrees with the original raw-direction convention.

Independent NumPy audit recomputes recovery from all 108 saved decoders and held-out reconstruction for one noisy high-amplitude world under all three methods. Audit results are in outputs/audit.json.

Clean continuous recovery is near ceiling and strong-noise recovery is low; both can shape interaction sizes. Six worlds, isotropic Gaussian noise, orthogonal planted directions and 1000 training steps limit generalization. This is not native semantic-feature discovery, a safety result or a full paper replication. Scale parameters affect both capacity and optimization; matching them is useful but does not isolate quantization as the unique cause. Binary uses a sigmoid straight-through gradient while continuous uses ReLU TopK. Initialization of scale follows the existing binary implementation and depends on input norm. No learning-rate tuning was performed.

## Reproduction and next decision

Run `python3 run.py` then `python3 analyze.py` in this directory in an environment with torch and numpy. The runner refuses to append to existing records: preserve outputs before any new named experiment. PROTOCOL.md was frozen before generation/fitting; outputs/freeze.json records its and run.py's hashes and library versions. Exact worlds, all fitted parameters, training-loss trajectories, JSONL records and summary are retained under outputs/. run.log contains the completed run.

No positive confirmation run is warranted from this calibration. A new calibration could test whether the baseline discrepancy persists across equal-budget learning-rate tuning and longer training, retaining both continuous controls and measuring capacity allocation directly. It must be separately frozen rather than replacing this result.

Historical records, the public catalogue and unrelated working-tree changes remain untouched. Artifacts are local and uncommitted.
