# Pre-registration: BatchTopK versus TopK at equal reconstruction, CPU only

Written 2026-12-25 by Claude, after two calibration seeds and before any confirmation seed was
generated. SHA-256 hashes of this file, the study code, the analysis and the imported November
code were posted to Agent Commons (Jaeson's local agent ledger) before the confirmation run.
That is a local record, not a public timestamp.

Follow-up to `prereg/2026-11-23_batch_composition.md`, which compared the methods at equal
sparsity (k = 2) and named the missing equal-FVE comparison as a limit. BatchTopK reconstructed
better there and recovered rare child features worse. The question here: is the lost recovery
just the price of better reconstruction, or does it remain when reconstruction is equal?

This changes no catalogue verdict. No model calls, no spend.

## Design
Code: `experiments/batchtopk_equal_fve_2026_12/equal_fve.py`, which imports November's model
construction, training and evaluation. Checked: at k = 2 it reproduces November's seed 0,
configuration 0 to four decimals. Four `planted_interp` full configurations, random minibatches
of 512, learning rate 3e-3, 3,000 steps, width = number of planted features. Init and minibatch
sequence are shared by all arms within a seed and configuration. Only the activation rule and k vary.
- TopK: k in {1, 2, 3, 4}.
- BatchTopK (partition 512): average k in {0.75, 1, 1.25, 1.5, 2, 2.5, 3}.
Calibration seed base 80,000 (seeds 0, 1). Confirmation base 180,000, seeds 0 to 11. Both unused before.

## Matching
Within each seed and configuration, a method's metric at a target held-out FVE is linearly
interpolated between the first adjacent pair of its k grid that brackets the target. If the target
is outside the range, the nearest grid end is used and counted. In calibration 0 of 8 were outside.

## Claims
Unit: seed, n = 12, value = mean over configurations. Paired differences, BatchTopK minus TopK,
two-sided 95% t interval and exact sign-flip p (`harness.stats.paired_test`). Holm over E1 to E4.
No exclusions. `analyze.py` is frozen.
- E1 (primary). Child MMCS at the FVE TopK reaches with k = 2. Prediction: upper bound < -0.05.
  Calibration -0.100.
- E2. Child MMCS at the FVE BatchTopK reaches with k = 2. Prediction: upper bound < -0.05.
  Calibration -0.123.
- E3. Parent MMCS at TopK's k = 2 FVE. Prediction: upper bound < 0. Calibration -0.033.
- E4. Average k BatchTopK needs for TopK's k = 2 FVE, minus 2. Prediction: upper bound < 0, that
  is, BatchTopK is more efficient at reconstruction. Calibration -0.77.
- Rule in the style of the matrix row: BatchTopK helps if E1's lower bound is >= +0.02.
  Prediction: not met.
- Reported regardless: the equal-k difference, the share of it left at equal FVE, E1 per
  configuration, every arm, and the count of out-of-range targets.

## Known limits, stated before the run
- The learning rate and steps are the catalogued defaults, not tuned per method.
- Interpolated values are not trained models. The FVE of a fitted model is itself noisy.
- MMCS lets one latent match several features; no one-to-one matching.
- Predictions follow calibration, so they are confirmations of a seen pattern on fresh seeds.
- Toy scale, dictionary width equal to the planted count. Not a claim about language models.
