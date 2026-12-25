"""Apply prereg/2026-12-25_batchtopk_equal_fve.md. Usage: python analyze.py results/confirm.json [out.json]

Unit: seed (mean over the four configurations). Within each seed and configuration a metric is
read off a method's k grid at a target FVE by linear interpolation between adjacent grid points.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.stats import paired_test  # noqa: E402

GRID = {"topk": [1, 2, 3, 4], "batch": [0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]}


def at_fve(cfg, method, target, key):
    """(value, clamped). key 'k' returns the interpolated k. Out of range: the nearest grid end."""
    pts = [(cfg[f"{method}/k{k}"]["fve"], k if key == "k" else cfg[f"{method}/k{k}"][key]) for k in GRID[method]]
    if target < pts[0][0]:
        return pts[0][1], True
    for (f0, v0), (f1, v1) in zip(pts, pts[1:]):  # first bracketing pair in k order
        if f0 <= target <= f1:
            return (v0 if f1 == f0 else v0 + (v1 - v0) * (target - f0) / (f1 - f0)), False
    return pts[-1][1], True


def holm(ps):
    order, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def test(m, b):
    t = paired_test(m, b)
    return {"mean": t["mean_diff"], "ci95": t["ci95"], "p": t["p_value"], "per_seed": t["per_seed_diff"],
            "method_mean": t["method_mean"], "baseline_mean": t["baseline_mean"]}


def main():
    res = json.loads(Path(sys.argv[1]).read_text())
    seeds = [res[k] for k in sorted(res, key=int)]
    clamped = {"at_topk_k2": 0, "at_batch_k2": 0}

    def matched(target_arm, method, key, label):
        out = []
        for s in seeds:
            v = []
            for c in s.values():
                x, cl = at_fve(c, method, c[target_arm]["fve"], key)
                clamped[label] += int(cl and key == "child")
                v.append(x)
            out.append(np.mean(v))
        return np.array(out)

    def arm(name, key):
        return np.array([np.mean([c[name][key] for c in s.values()]) for s in seeds])

    T, B = "topk/k2", "batch/k2.0"
    claims = {
        "E1_child_at_topk_fve": test(matched(T, "batch", "child", "at_topk_k2"), arm(T, "child")),
        "E2_child_at_batch_fve": test(arm(B, "child"), matched(B, "topk", "child", "at_batch_k2")),
        "E3_parent_at_topk_fve": test(matched(T, "batch", "parent", "at_topk_k2"), arm(T, "parent")),
        "E4_k_needed_at_topk_fve": test(matched(T, "batch", "k", "at_topk_k2"), np.full(len(seeds), 2.0)),
    }
    held = {k: claims[k]["ci95"][1] < lim for k, lim in
            (("E1_child_at_topk_fve", -0.05), ("E2_child_at_batch_fve", -0.05),
             ("E3_parent_at_topk_fve", 0.0), ("E4_k_needed_at_topk_fve", 0.0))}
    for k, a in zip(claims, holm([c["p"] for c in claims.values()])):
        claims[k].update(prediction_held=bool(held[k]), p_holm=a)
    e1, eq = claims["E1_child_at_topk_fve"], test(arm(B, "child"), arm(T, "child"))
    out = {"n_seeds": len(seeds), "clamped_configs": clamped, "of_configs": sum(len(s) for s in seeds),
           "matrix_style_rule_met": bool(e1["ci95"][0] >= 0.02), "claims": claims,
           "reported": {"child_equal_k": eq, "share_of_equal_k_deficit_left_at_equal_fve": e1["mean"] / eq["mean"],
                        "child_deficit_per_config_at_topk_fve": [float(np.mean([
                            at_fve(s[i], "batch", s[i][T]["fve"], "child")[0] - s[i][T]["child"] for s in seeds])) for i in seeds[0]]},
           "arms": {f"{m}/k{k}": {q: float(arm(f"{m}/k{k}", q).mean()) for q in ("fve", "child", "parent", "mmcs", "l0")}
                    for m in GRID for k in GRID[m]}}
    text = json.dumps(out, indent=1)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
