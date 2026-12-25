# Three local calibration pilots

Frozen design: PROTOCOL.md. Results: FINDINGS.md and outputs/summary.json. These are calibration adaptations of three Commons proposals, not completed confirmatory transfer studies.

Reproduce with Python plus torch, numpy and scipy (versions in environment.json):

```sh
python3 run.py
python3 analyze.py
python3 audit_reconstruction.py
```

The runner refuses to mix existing training records. Preserve the outputs directory before a separately named rerun. It retains exact generated datasets, fitted parameters and loss curves. Analysis checks provenance and independently recomputes decoder recovery with NumPy. The reconstruction audit independently recomputes native held-out predictions. No private data or remote inference used.

Initial execution stopped at import because SciPy was missing, before data generation or training. scipy1.13.1 was installed and the frozen runner restarted unchanged. run.log retains the failed import; run-complete.log records the actual experiment. No efficacy-dependent retries or tuning.

Caveats: signed codes match nominal allocated storage, not entropy; Matryoshka's baseline performs padded prefix computations, not natural unpadded efficiency; the correlated study uses fixed hyperparameters without a tuning stage. All results remain calibration-only. Existing studies and the public catalogue were not modified.
