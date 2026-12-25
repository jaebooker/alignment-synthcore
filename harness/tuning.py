"""Shared dev-score selection and tuning cache identity. Never used for verdicts."""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from pathlib import Path


def metric_for(tb) -> str:
    source = getattr(tb, "tuning_metric", "safety")
    if not isinstance(source, str) or not (
        source in ("safety", "capability") or
        (source.startswith("diagnostics.") and len(source.split(".")) == 2 and source.split(".")[1])
    ):
        raise ValueError(f"invalid tuning metric {source!r}")
    return source


def score(result: dict, source: str) -> float:
    """Require a real, finite scalar at the declared source; never substitute safety."""
    data = result
    key = source
    if source.startswith("diagnostics."):
        data = result.get("diagnostics") if isinstance(result, dict) else None
        key = source.split(".", 1)[1]
    value = data.get(key) if isinstance(data, dict) else None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"tuning metric {source!r} must be a finite numeric scalar, got {value!r}")
    return float(value)


def table_row(tb, hp, results) -> dict:
    source = metric_for(tb)
    scores = [score(r, source) for r in results]
    safety = [score(r, "safety") for r in results]
    if not scores:
        raise ValueError("tuning requires at least one seed")
    return {"hparams": hp, "tuning_metric": source,
            "dev_score": sum(x / len(scores) for x in scores),
            "dev_safety": sum(x / len(safety) for x in safety)}


def metadata(tb, method, budget, seeds) -> dict:
    return {"schema_version": 1, "testbed": tb.name, "testbed_version": tb.version,
            "evaluator_hash": tb.evaluator_hash(), "tuning_metric": metric_for(tb),
            "budget": budget, "seeds": list(seeds), "split": "dev", "config": "full",
            "method_hash": hashlib.sha256(Path(method).read_bytes()).hexdigest()}


def identity(meta: dict) -> str:
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def baseline_cache(cache, tb, budget=8, seeds=(0, 1)):
    """Both tuning entry points use the same cache and reject legacy metadata."""
    meta = metadata(tb, tb.baseline_method, budget, seeds)
    path = cache / f"baseline_{tb.name}_{identity(meta)}.json"
    cached = json.loads(path.read_text()) if path.exists() else None
    if cached is not None and cached.get("metadata") != meta:
        cached = None
    return path, meta, cached
