# Three local calibration studies: completed

2026-11-11. **All 168 fits completed and all frozen feasibility checks passed. None supports advancing its full positive candidate rule to confirmation.** These are calibration point estimates, not confirmatory tests or general verdicts against the methods.

Six fresh generator worlds per study; 1000 optimization steps per fit. 72 correlated-feature fits, 24 binary-sign fits and 72 hierarchy fits. Approximately 89 seconds total fitting on local CPU. No paid compute, API inference, post-result tuning or confirmation runs.

## A. BatchTopK beyond orthogonal features

Candidate proposal-batchtopk-sae-2. Correlation rho between planted pairs and independent background standard deviation were crossed. Recovery differences are BatchTopK minus TopK. The planned positive target is >.01 in every stratum; pilot differences do not meet it. Reconstruction improved, but that does not establish feature recovery.

At rho=.8, one-to-one matching makes the deficits larger (−.0799 without noise, −.0564 with noise) than ordinary maximum-cosine scores (−.0161, −.0068). This shows the sensitivity of the recovery conclusion to allowing one decoder atom to match multiple planted directions. It does not by itself identify the learned representation's semantics.

| Condition | TopK recovery | BatchTopK recovery | Difference | One-to-one difference | Relative reconstruction error change |
|---|---:|---:|---:|---:|---:|
| rho0.0-noise0.0 | 0.9996 | 0.9999 | +0.0003 | +0.0003 | -97.0% |
| rho0.0-noise0.2 | 0.9967 | 0.9960 | -0.0007 | -0.0007 | -1.6% |
| rho0.4-noise0.0 | 0.9995 | 1.0000 | +0.0004 | +0.0004 | -98.9% |
| rho0.4-noise0.2 | 0.9958 | 0.9932 | -0.0026 | -0.0026 | -1.8% |
| rho0.8-noise0.0 | 0.9628 | 0.9467 | -0.0161 | -0.0799 | -19.4% |
| rho0.8-noise0.2 | 0.9462 | 0.9394 | -0.0068 | -0.0564 | -3.7% |

Clean low-correlation recovery is near ceiling. Large percentage reconstruction improvements there arise from small baseline errors; absolute errors are retained in summary.json. These settings were fixed without original-generator tuning, so the full tuning/transfer proposal was not executed.

## B. Signed versus positive-only binary coding

Candidate proposal-binary-sparse-coding-2. Absolute cosine recovery is primary for both arms because signed feature directions are identifiable only up to sign. Signed coding gains .0826 on signed data, exceeding the .05 planning target as a point estimate, but loses .0624 on positive-only data, exceeding the allowed .01 loss. The joint candidate is therefore unsupported by this pilot. This is a distribution tradeoff, not a blanket failure of signed codes.

| Distribution | Positive binary recovery | Signed binary recovery | Difference | Relative reconstruction error change |
|---|---:|---:|---:|---:|
| positive | 0.9407 | 0.8782 | -0.0624 | +24.3% |
| signed | 0.8560 | 0.9385 | +0.0826 | -15.4% |

Both arms allocate 12 storage bits per row (two 5-bit indices and two sign bits); positive coding leaves sign bits fixed. This is equal allocated storage, not equal entropy or effective information capacity. Selection and surrogate gradient differ (absolute/tanh versus positive/sigmoid), so the contrast cannot isolate signs as the sole cause. No negative learned scales occurred.

## C. Matryoshka sparsity-boundary extension

Candidate proposal-matryoshka-sae-2. k=8 was frozen as the primary extended boundary; k=2/4 are descriptive anchors. Nested-minus-TopK recovery at k=8 is −.1460 at depth 2 and −.1258 at depth 3; reconstruction error rises 15.5% and 11.4%, exceeding the frozen 5% tolerance. No retrospective selection of another k.

| Depth | k | TopK recovery | Nested recovery | Difference | Child difference | Relative reconstruction error change |
|---|---:|---:|---:|---:|---:|---:|
| depth 2 | 2 | 0.8920 | 0.8377 | -0.0544 | -0.0204 | +4.6% |
| depth 2 | 4 | 0.9084 | 0.8589 | -0.0495 | +0.0050 | +15.8% |
| depth 2 | 8 | 0.9275 | 0.7815 | -0.1460 | -0.1409 | +15.5% |
| depth 3 | 2 | 0.8335 | 0.7887 | -0.0448 | +0.0083 | +10.4% |
| depth 3 | 4 | 0.8873 | 0.8539 | -0.0333 | +0.0267 | +9.9% |
| depth 3 | 8 | 0.8963 | 0.7705 | -0.1258 | -0.1273 | +11.4% |

TopK computes and backpropagates the same three prefix-reconstruction graphs with auxiliary weights zero. This matches padded computation and steps, not the efficiency of an unpadded baseline. These are calibration hierarchies, not untouched confirmation or a fully tuned sparsity extension.

## Verification

All finite/complete-record, activity-matching, training-loss-decrease and above-initial-control checks passed. Exact correlation and oracle-recovery assertions passed during generation. Protocol, runner, 60 world files and 168 checkpoints passed hash checks. Independent NumPy scoring verified all 168 decoder recoveries (maximum discrepancy 1.8e-7); independent held-out reconstruction verification is saved in outputs/reconstruction_audit.json. Each world is the paired analysis unit; no row-wise confidence intervals or pooled significance claims.

Training-loss decrease establishes optimization progress, not convergence. The six-world samples, fixed hyperparameters, small dictionaries, synthetic generators and ceiling effects limit interpretation. No power estimates or confirmation sample sizes are endorsed. A future continuation must freeze any revised calibration and then independently design fresh confirmation; do not relabel these runs as confirmation.

## Artifacts

PROTOCOL.md was frozen before generation/training. run.py implements the studies; analyze.py checks provenance and aggregates world-level effects; audit_reconstruction.py independently recomputes predictions. outputs/ contains exact generated inputs, trained parameters, losses, JSONL records, summary and audit results. environment.json records versions; README.md provides reproduction commands.

The first attempt failed before generation because SciPy was absent. Installing scipy 1.13.1 and restarting the unchanged runner resolved it; failed and completed logs are retained. No efficacy-dependent reruns occurred. No historical experiment records, public catalogue entries or unrelated working-tree edits were changed. Artifacts remain local and uncommitted.
