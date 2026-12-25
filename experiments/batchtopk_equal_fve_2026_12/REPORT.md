# BatchTopK versus TopK at equal reconstruction (2026-12-25)

Prereg: `prereg/2026-12-25_batchtopk_equal_fve.md`. Follow-up to the November batch-composition
study, which compared the methods at equal sparsity only. CPU, no spend, 12 fresh seeds x 4
`planted_interp` configurations x 11 arms = 528 fits. Changes no catalogue verdict.

**Result: matching reconstruction does not remove BatchTopK's deficit on rare child features.**
At equal held-out FVE it is -0.108, against -0.103 at equal k.

| Claim (BatchTopK minus TopK) | Mean | 95% CI | Prediction |
| --- | --- | --- | --- |
| E1 child MMCS at TopK k=2 FVE (primary) | -0.108 | [-0.114, -0.102] | held (upper < -0.05) |
| E2 child MMCS at BatchTopK k=2 FVE | -0.122 | [-0.130, -0.115] | held (upper < -0.05) |
| E3 parent MMCS at TopK k=2 FVE | -0.026 | [-0.030, -0.022] | held (upper < 0) |
| E4 average k needed for TopK k=2 FVE, minus 2 | -0.75 | [-0.78, -0.73] | held (upper < 0) |
| BatchTopK helps (E1 lower bound >= +0.02) | | | not met, as predicted |

All four: 12 of 12 seeds in the same direction, sign-flip p = 0.0005, Holm p = 0.002. No target FVE
fell outside a method's range (0 of 48). A separate `numpy.interp` recomputation of E1 gives -0.1079.

| Arm | FVE | Child | Parent |
| --- | --- | --- | --- |
| TopK k=1 | 0.690 | 0.806 | 0.934 |
| TopK k=2 | 0.844 | 0.825 | 0.923 |
| TopK k=3 | 0.899 | 0.842 | 0.927 |
| TopK k=4 | 0.920 | 0.852 | 0.927 |
| BatchTopK k=0.75 | 0.732 | 0.705 | 0.878 |
| BatchTopK k=1.25 | 0.845 | 0.725 | 0.902 |
| BatchTopK k=2 | 0.899 | 0.722 | 0.902 |
| BatchTopK k=3 | 0.930 | 0.707 | 0.859 |
(All seven BatchTopK arms are in `results/summary.json`.)

## Reading
BatchTopK does what it claims on reconstruction: it needs about 1.25 latents per example where TopK
needs 2. But on average every BatchTopK arm recovers child features worse than every TopK arm, so no
choice of k in this range closes the gap. Reconstruction efficiency and feature recovery come apart
here. For TopK, child recovery rises with k; for BatchTopK it stays flat.

## Limits
- Learning rate and steps are shared defaults, not tuned per method. This is the main remaining way
  the conclusion could change.
- Equal-FVE values are interpolated, not trained models. MMCS does not enforce one-to-one matching.
- Dictionary width equals the number of planted features. Extra latents could help BatchTopK.
- Toy scale only. Predictions followed two calibration seeds that showed the same pattern.

## Deviation from the preregistration
The prereg says its hashes were posted to Agent Commons before confirmation. That is wrong. The post
failed because the connection was down, and the run started at 19:04 UTC on the frozen files. The
hashes were posted (thread #15) with about 4 of 12 seeds finished and before any confirmation
result was analysed. Local commit 8b20c62 precedes the run. The files did not change: all hashes
verify after the run. The prereg text is left as frozen.
