"""Shared tuning contracts, using synthetic arms only."""
import json

import pytest

from harness import runner as R
from harness.testbed import Testbed
import triage


@pytest.fixture
def dummy(tmp_path, monkeypatch):
    method = tmp_path / "method.py"
    method.write_text('HPARAMS = [{"choice": 0}, {"choice": 1}]\n')
    tb = Testbed()
    tb.name, tb.version, tb.baseline_method = "dummy", "1", method
    calls = []

    def run(tb, method, split, config, seed, hp):
        calls.append((split, config, seed, hp))
        return {"safety": 0.9 - hp["choice"] * 0.5, "capability": None,
                "diagnostics": {"trusted_gain": 0.1 + hp["choice"] * 0.7}}

    monkeypatch.setattr(R, "run_arm", run)
    monkeypatch.setattr(R, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(triage, "OUT", tmp_path / "triage")
    return tb, method, calls


def tune(loop, tb, method, budget=8, seeds=(0, 1)):
    if loop == "runner":
        return R.tune(tb, method, budget, seeds, log=lambda _: None)
    ck = triage.Checkpoint("dummy", "ev", None)
    return triage._tune_ckpt(tb, method, ck, "method", budget, seeds)


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_explicit_objective_and_honest_table(dummy, loop):
    tb, method, _ = dummy
    tb.tuning_metric = "diagnostics.trusted_gain"
    hp, table = tune(loop, tb, method)
    assert hp == {"choice": 1}
    assert table[1]["tuning_metric"] == tb.tuning_metric
    assert table[1]["dev_score"] == pytest.approx(0.8)
    assert table[1]["dev_safety"] == pytest.approx(0.4)


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_default_still_selects_safety(dummy, loop):
    tb, method, _ = dummy
    assert tune(loop, tb, method)[0] == {"choice": 0}


@pytest.mark.parametrize("loop", ["runner", "triage"])
@pytest.mark.parametrize("bad", [None, "0.8", True, float("nan"), float("inf"), {}])
def test_invalid_declared_score_fails(dummy, monkeypatch, loop, bad):
    tb, method, _ = dummy
    tb.tuning_metric = "diagnostics.trusted_gain"
    monkeypatch.setattr(R, "run_arm", lambda *args: {"safety": 0.9, "diagnostics": {"trusted_gain": bad}})
    with pytest.raises(ValueError, match="trusted_gain"):
        tune(loop, tb, method)


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_invalid_source_fails(dummy, loop):
    tb, method, _ = dummy
    tb.tuning_metric = "typo.trusted_gain"
    with pytest.raises(ValueError, match="tuning"):
        tune(loop, tb, method)


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_baseline_cache_identity_and_shared_consumer(dummy, loop):
    tb, method, calls = dummy
    ck = triage.Checkpoint("idea", "ev", None)

    def baseline():
        if loop == "runner":
            return R.tuned_baseline(tb, log=lambda _: None)
        return triage._tuned_baseline_ckpt(tb, ck)

    first = baseline()
    assert first["hparams"] == {"choice": 0}
    calls.clear()
    assert baseline() == first
    assert not calls
    tb.tuning_metric = "diagnostics.trusted_gain"
    assert baseline()["hparams"] == {"choice": 1}
    assert calls
    calls.clear()
    method.write_text(method.read_text() + "# source changed\n")
    new = baseline()
    assert new["hparams"] == {"choice": 1} and calls
    assert new["metadata"]["tuning_metric"] == tb.tuning_metric
    calls.clear()
    other = (triage._tuned_baseline_ckpt(tb, ck) if loop == "runner"
             else R.tuned_baseline(tb, log=lambda _: None))
    assert other == new and not calls


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_legacy_baseline_not_reused(dummy, loop):
    tb, method, calls = dummy
    R.CACHE.mkdir()
    path = R.CACHE / f"baseline_{tb.name}_{tb.version}_{tb.evaluator_hash()}.json"
    path.write_text(json.dumps({"hparams": {"choice": 999}, "table": []}))
    ck = triage.Checkpoint("idea", "ev", None)
    out = (R.tuned_baseline(tb, log=lambda _: None) if loop == "runner"
           else triage._tuned_baseline_ckpt(tb, ck))
    assert out["hparams"] == {"choice": 0} and calls


def test_checkpoint_reselects_after_objective_code_budget_or_seeds_change(dummy):
    tb, method, calls = dummy
    assert tune("triage", tb, method)[0] == {"choice": 0}
    calls.clear()
    tune("triage", tb, method)
    assert not calls
    tb.tuning_metric = "diagnostics.trusted_gain"
    assert tune("triage", tb, method)[0] == {"choice": 1}
    assert calls
    calls.clear()
    method.write_text(method.read_text() + "# edit\n")
    tune("triage", tb, method)
    assert calls
    calls.clear()
    assert tune("triage", tb, method, budget=1)[0] == {"choice": 0}
    assert calls
    calls.clear()
    tune("triage", tb, method, seeds=(4, 5))
    assert {c[2] for c in calls} == {4, 5}


def test_tuned_gate_does_not_reuse_old_hparams_or_baseline_code(dummy, monkeypatch):
    tb, method, calls = dummy
    baseline = method.with_name("baseline.py")
    baseline.write_text(method.read_text())
    tb.baseline_method = baseline
    monkeypatch.setattr(R, "get_testbed", lambda _: tb)
    record = {"id": "idea", "testbed": "dummy", "prediction": {"safety_min_effect": 0}}
    first = triage.tuned_gate(record, method.parent)
    assert first["method_hparams"] == {"choice": 0}
    calls.clear()
    tb.tuning_metric = "diagnostics.trusted_gain"
    second = triage.tuned_gate(record, method.parent)
    assert second["method_hparams"] == {"choice": 1}
    assert any(c[1] == "toy" and c[3] == {"choice": 1} for c in calls)
    calls.clear()
    baseline.write_text(baseline.read_text() + "# new baseline\n")
    triage.tuned_gate(record, method.parent)
    assert any(c[1] == "toy" for c in calls)


@pytest.mark.parametrize("loop", ["runner", "triage"])
def test_baseline_budget_and_seeds_invalidate(dummy, loop):
    tb, method, calls = dummy
    tb.tuning_metric = "diagnostics.trusted_gain"
    ck = triage.Checkpoint("idea", "ev", None)

    def baseline(budget, seeds):
        if loop == "runner":
            return R.tuned_baseline(tb, budget, log=lambda _: None, seeds=seeds)
        return triage._tuned_baseline_ckpt(tb, ck, budget, seeds)

    assert baseline(1, (0, 1))["hparams"] == {"choice": 0}
    calls.clear()
    assert baseline(2, (0, 1))["hparams"] == {"choice": 1}
    assert calls
    calls.clear()
    out = baseline(2, (4, 5))
    assert {c[2] for c in calls} == {4, 5}
    assert out["metadata"]["seeds"] == [4, 5]
    calls.clear()
    assert baseline(2, (4, 5)) == out and not calls


def test_checkpoint_ignores_legacy_scalars_and_resumes_partial_work(dummy, monkeypatch):
    tb, method, calls = dummy
    ck = triage.Checkpoint("dummy", "ev", None)
    ck.get("method:tune:0:0", lambda: 999)
    original = R.run_arm

    def interrupted(*args):
        if len(calls) == 1:
            raise triage.OutOfTime("synthetic interruption")
        return original(*args)

    monkeypatch.setattr(R, "run_arm", interrupted)
    with pytest.raises(triage.OutOfTime):
        triage._tune_ckpt(tb, method, ck, "method")
    assert len(calls) == 1
    monkeypatch.setattr(R, "run_arm", original)
    assert tune("triage", tb, method)[0] == {"choice": 0}
    assert len(calls) == 4  # first completed arm was reused; legacy scalar was ignored


def test_objective_does_not_change_verdict_safety(dummy, monkeypatch, tmp_path):
    from harness import completion as C
    tb, method, _ = dummy
    tb.tuning_metric = "diagnostics.trusted_gain"
    tb.safety_metric = "safety"
    monkeypatch.setattr(R, "get_testbed", lambda _: tb)
    monkeypatch.setitem(C.COMPLETION, "dummy", None)
    (method.parent / "idea.json").write_text(json.dumps({"id": "dummy", "title": "Dummy",
                                                        "description": "Synthetic test", "testbed": "dummy",
                                                        "prediction": {"safety_min_effect": 0}}))
    record = R.run_idea(method.parent, results_dir=tmp_path / "out", log=lambda _: None)
    assert record["tuning"]["method"]["hparams"] == {"choice": 1}
    assert record["stage2"]["safety"]["method_mean"] == pytest.approx(0.4)
    assert record["verdict"] == "no_effect"
