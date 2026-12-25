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


@pytest.mark.parametrize('loop', ['runner', 'triage'])
@pytest.mark.parametrize('damage', ['empty_table', 'invalid_choice', 'not_best', 'nan_score',
                                   'wrong_metric', 'invalid_safety', 'invalid_row', 'wrong_type', 'truncated'])
def test_invalid_matching_identity_cache_is_recomputed(dummy, loop, damage):
    from harness import tuning
    tb, method, calls = dummy
    ck = triage.Checkpoint('idea', 'ev', None)
    load = (lambda: R.tuned_baseline(tb, log=lambda _: None)) if loop == 'runner' else (
        lambda: triage._tuned_baseline_ckpt(tb, ck))
    good = load()
    path, _, _ = tuning.baseline_cache(R.CACHE, tb)
    if damage == 'empty_table':
        good['table'] = []
    elif damage == 'invalid_choice':
        good['hparams'] = {'choice': 999}
    elif damage == 'not_best':
        good['hparams'] = {'choice': 1}
    elif damage == 'nan_score':
        good['table'][0]['dev_score'] = float('nan')
    elif damage == 'wrong_metric':
        good['table'][0]['tuning_metric'] = 'diagnostics.stale'
    elif damage == 'invalid_safety':
        good['table'][0]['dev_safety'] = float('inf')
    elif damage == 'invalid_row':
        good['table'][0]['hparams'] = {'choice': 999}
    elif damage == 'wrong_type':
        good = []
    path.write_text('{' if damage == 'truncated' else json.dumps(good))
    # The triage checkpoint may legitimately reuse completed arms; remove that
    # checkpoint only to observe that an invalid final cache triggers selection.
    for checkpoint in (triage.OUT / '_work').glob('*.json'):
        checkpoint.unlink()
    calls.clear()
    out = load()
    assert out['hparams'] == {'choice': 0}
    assert len(out['table']) == 2 and calls


@pytest.mark.parametrize('loop', ['runner', 'triage'])
def test_shared_baseline_cache_is_published_atomically(dummy, monkeypatch, loop):
    import os
    from pathlib import Path
    tb, method, calls = dummy
    ck = triage.Checkpoint('idea', 'ev', None)
    replacements = []
    original = os.replace

    def replace(source, destination):
        if Path(destination).parent == R.CACHE:
            assert Path(source).parent == R.CACHE
            payload = json.loads(Path(source).read_text())
            assert payload['hparams'] == {'choice': 0}
            replacements.append((source, destination))
        return original(source, destination)

    monkeypatch.setattr(os, 'replace', replace)
    if loop == 'runner':
        R.tuned_baseline(tb, log=lambda _: None)
    else:
        triage._tuned_baseline_ckpt(tb, ck)
    assert len(replacements) == 1
    assert not list(R.CACHE.glob('*.tmp'))


def test_failed_atomic_publication_preserves_previous_cache(tmp_path, monkeypatch):
    from harness import tuning
    path = tmp_path / 'baseline.json'
    path.write_text('{"old": true}')

    def fail_replace(*args):
        raise OSError('synthetic interrupted publication')

    monkeypatch.setattr(tuning.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='interrupted publication'):
        tuning.write_cache(path, {'new': True})
    assert json.loads(path.read_text()) == {'old': True}
    assert not list(tmp_path.glob('*.tmp'))


@pytest.mark.parametrize('loop', ["runner", "triage"])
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


@pytest.mark.parametrize('change', ['baseline', 'objective', 'evaluator', 'legacy', 'budget', 'seeds', 'unchanged'])
def test_ordinary_triage_rejects_stale_final_tuning(dummy, monkeypatch, tmp_path, change):
    tb, method, calls = dummy
    idea_dir = tmp_path / 'ideas' / 'dummy'
    idea_dir.mkdir(parents=True)
    current = idea_dir / 'method.py'
    current.write_bytes(method.read_bytes())
    (idea_dir / 'idea.json').write_text('{}')
    baseline = tmp_path / 'baseline.py'
    baseline.write_bytes(method.read_bytes())
    tb.baseline_method = baseline
    results = tmp_path / 'results'
    stored = results / 'dummy'
    stored.mkdir(parents=True)
    (stored / 'method.py').write_bytes(current.read_bytes())
    record_path = stored / 'record.json'
    record_path.write_text(json.dumps({'id': 'dummy', 'testbed': 'dummy',
        'evaluator_hash': tb.evaluator_hash(), 'prediction': {'safety_min_effect': 0},
        'verdict': 'mechanism_failed', 'stage1': {'passed': False}}))
    monkeypatch.setattr(R, 'get_testbed', lambda _: tb)
    monkeypatch.setattr(triage, 'ROOT', tmp_path)
    monkeypatch.setattr(triage, 'RESULTS', results)
    initial = triage.triage_one(record_path, run=True, log=lambda _: None)
    assert initial['label'] == 'gate_artifact'
    calls.clear()
    if change == 'baseline':
        baseline.write_text(baseline.read_text() + '# changed baseline\n')
    elif change == 'objective':
        tb.tuning_metric = 'diagnostics.trusted_gain'
    elif change == 'evaluator':
        monkeypatch.setattr(tb, 'evaluator_hash', lambda: 'new-evaluator')
    elif change != 'unchanged':
        path = triage.OUT / 'dummy.json'
        old = json.loads(path.read_text())
        if change == 'legacy':
            del old['tuned_gate']['tuning_metadata']
        elif change == 'budget':
            old['tuned_gate']['tuning_metadata']['method']['budget'] = 1
        else:
            old['tuned_gate']['tuning_metadata']['baseline']['seeds'] = [4, 5]
        path.write_text(json.dumps(old))
    out = triage.triage_one(record_path, run=False, log=lambda _: None)
    if change == 'unchanged':
        assert out['tuned_gate'] == initial['tuned_gate']
        assert out['label'] == 'gate_artifact'
    else:
        assert out['tuned_gate'] is None
        assert out['label'] != 'gate_artifact'
    assert not calls  # ordinary triage invalidates, but does not silently rerun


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
