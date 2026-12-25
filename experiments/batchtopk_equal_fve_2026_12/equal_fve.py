"""BatchTopK versus TopK at equal reconstruction, on planted_interp toy activations.

The 2026-11-23 batch-composition study compared the two at equal sparsity (k = 2). BatchTopK
reconstructed better and recovered rare child features worse, so "worse recovery" could partly
reflect where each method sits on its own reconstruction-recovery curve. Here each method is
trained over a grid of k, and recovery is compared at the same held-out FVE.

Everything except k and the activation rule is held fixed within a seed and configuration:
planted model, activations, width, learning rate, steps, init and minibatch sequence. Model
construction, training and evaluation are imported from the November study.

Usage: python equal_fve.py {calib|confirm} first_seed n_seeds out.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "batch_composition_2026_11"))
import study as S  # noqa: E402  the November study

BASE = {"calib": 80_000, "confirm": 180_000}  # unused by the catalogue and by earlier studies
TOPK_K = [1, 2, 3, 4]                         # per-example k must be an integer
BATCH_K = [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]  # average k; k * 512 is an integer

_orig = S.partitioned_topk


def partitioned_topk(pre, k, b, gen):
    """November's rule, with a fractional average k allowed when b > 1 (budget = round(k * rows))."""
    if b == 1:
        return _orig(pre, int(k), 1, gen)
    pre = torch.relu(pre)
    rows, m = pre.shape
    perm = torch.randperm(rows, generator=gen)
    z = torch.zeros_like(pre)
    full = rows // b * b
    for idx in ([perm[:full].view(-1, b)] if full else []) + ([perm[full:].view(1, -1)] if full < rows else []):
        flat = pre[idx].reshape(len(idx), -1)
        top = torch.topk(flat, min(round(k * idx.shape[1]), flat.shape[1]), dim=1)
        z[idx] = torch.zeros_like(flat).scatter(1, top.indices, top.values).view(idx.shape[0], idx.shape[1], m)
    return z


S.partitioned_topk = partitioned_topk


def run_seed(phase, seed):
    torch.set_num_threads(1)
    out = {}
    for i, cfg in enumerate(S.G.CONFIGS["full"]):
        s = BASE[phase] + 97 * seed + i
        m = S.make_model(cfg, s)
        Htr = m["H"][:m["n_train"]]
        seq = S.batches(m, "random", s, S.HP["steps"], S.HP["batch"])
        r = {"n_child": int(m["is_child"].sum()), "n_parent": int(m["is_parent"].sum())}
        for name, b, grid in (("topk", 1, TOPK_K), ("batch", 512, BATCH_K)):
            for k in grid:
                S.HP["k"] = k
                r[f"{name}/k{k}"] = S.evaluate(S.train(Htr, cfg[0], b, seq, s), m, b, s)
        out[str(i)] = r
    return out


def main():
    phase, first, n, path = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    res = json.loads(path.read_text()) if path.exists() else {}
    for seed in range(first, first + n):
        if str(seed) in res:
            continue
        t0 = time.time()
        res[str(seed)] = run_seed(phase, seed)
        path.write_text(json.dumps(res, indent=1))
        print(phase, seed, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
