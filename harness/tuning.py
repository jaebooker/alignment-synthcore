"""Shared dev-score selection and tuning cache identity. Never used for verdicts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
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


def valid_baseline_cache(cached, meta, grid) -> bool:
    """Validate identity, the complete evaluated grid, and the selected maximum."""
    if not isinstance(cached, dict) or cached.get("metadata") != meta:
        return False
    table = cached.get("table")
    grid = json.loads(json.dumps(grid))  # match JSON representations of tuple hparams
    if not isinstance(table, list) or not table or len(table) != len(grid):
        return False
    for row, hp in zip(table, grid):
        if (not isinstance(row, dict) or row.get("hparams") != hp
                or row.get("tuning_metric") != meta["tuning_metric"]):
            return False
        try:
            score({"safety": row.get("dev_score")}, "safety")
            score({"safety": row.get("dev_safety")}, "safety")
        except ValueError:
            return False
    return cached.get("hparams") == max(table, key=lambda row: row["dev_score"])["hparams"]


def write_cache(path: Path, payload: dict) -> None:
    """Readers see the previous complete JSON or the new one, never a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def baseline_cache(cache, tb, budget=8, seeds=(0, 1)):
    """Both entry points reject stale, partial, or malformed final tuning caches."""
    from .runner import load_hparams
    meta = metadata(tb, tb.baseline_method, budget, seeds)
    path = cache / f"baseline_{tb.name}_{identity(meta)}.json"
    try:
        cached = json.loads(path.read_text())
    except (OSError, ValueError, UnicodeError):
        cached = None
    if not valid_baseline_cache(cached, meta, load_hparams(tb.baseline_method)[:budget]):
        cached = None
    return path, meta, cached
