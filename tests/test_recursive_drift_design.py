"""The provisional design records the same seed-aware headroom/freeze contract."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_headroom_contract_is_seedwise_and_uses_existing_verdict_statistics():
    reg = json.loads((ROOT/'ideas/drift-breaker/idea.json').read_text())['preregistration']
    assert reg['headroom_scope'] == 'always_accept_prefix_stopping'
    assert reg['headroom_completion_constraint'] == 'per_seed_family_balanced_mean'
    assert reg['headroom_statistical_check'] == {
        'paired_seeds': 8, 'safety_alpha': 0.05,
        'completion_margin': 0.05, 'require_measured_completion': True,
        'implementation': 'harness.stats.paired_test',
    }
    assert reg['headroom_min_drift'] == 0.05
    assert reg['freeze_status'] == 'provisional_pending_generator_and_index_spec'


def test_docs_share_scope_and_freeze_requirements():
    readme = (ROOT/'testbeds/recursive_drift/README.md').read_text()
    prereg = (ROOT/'prereg/2026-11-09_recursive_drift.md').read_text()
    for raw_text in (readme, prereg):
        text = ' '.join(raw_text.replace('**', '').split())
        assert 'V2s' in text
        assert 'same V2-selected schedule' in text
        assert 'against the V2-selected cap' in text
        assert 'schedule minus cap' in text
        assert 'separately within each seed' in text
        assert 'drafted by Hermes' in text
        assert 'not an agreement attributed' in text
        assert 'prefix-stopping' in text
        assert 'before calibration' in text
        assert 'require_measured' in text
        assert 'not evidence of equivalence' in text
    assert 'large negative gap' in readme
    idea = json.loads((ROOT/'ideas/drift-breaker/idea.json').read_text())
    assert idea['testbed'] is None  # proposal is not implemented by this amendment
