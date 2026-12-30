"""Generated diagnostics, not an equivalence approval or a CORE worker."""
import hashlib
import os
import pickle
from types import SimpleNamespace
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ft16_grouped_rf import GeneratedGroups, check_version
from src.tcp_ci import rq1_fitted_snapshot_prototype as snap
from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
from src.tcp_ci.pre_freeze.loader_cursor_candidate import receipt
from src.tcp_ci.pre_freeze.final_report_evidence_candidate import row_hasher, update_rows
from src.tcp_ci.rq2_cold_start_orchestrator import _select_with_cost_provider


def fixture(n):
    width = {2048: 16, 10000: 50}[n]
    rng = np.random.default_rng(163 + n)
    patterns = rng.integers(0, 5, (41, 7)).astype(float)
    patterns[:, 0] /= 5
    if n == 10000:
        patterns[::4, 2] = np.nan
    x = pd.DataFrame(patterns[rng.integers(41, size=n)], columns=wf.F1_ONLY_FEATURES)
    x['project_id'] = wf.PROJECT
    x['build_index'] = np.arange(n) // width + 1
    x['build_id'] = 'b' + x.build_index.astype(str)
    x['test_id'] = 't' + (np.arange(n) % width).astype(str)
    x['failed'] = rng.integers(0, 2, n, dtype=np.int8)
    x.loc[x.build_index % 3 == 0, "failed"] = 0
    return x.iloc[:-width], x.iloc[-width:]


def fingerprint(tree, size):
    from sklearn.ensemble._forest import _generate_sample_indices
    seed = tree.random_state
    ix = _generate_sample_indices(seed, size, size)
    t = tree.tree_
    # Hash named fields, excluding uninitialized C struct padding.
    nodes = t.__getstate__()['nodes']
    fields = {k: hashlib.sha256(nodes[k].tobytes()).hexdigest() for k in nodes.dtype.names}
    return dict(seed=int(seed), bootstrap=hashlib.sha256(ix.tobytes()).hexdigest(),
                classes=tree.classes_.tolist(), nodes=fields,
                values=hashlib.sha256(t.value.tobytes()).hexdigest(),
                mixed=bool(np.any((t.children_left == -1) & (t.value[:, 0, 1] > 0)
                                  & (t.value[:, 0, 1] < 1))))


def decisions(pred, target, cutoff):
    index = int(target.build_index.iloc[0])
    costs = target[['test_id']].copy()
    costs['estimated_cost_ms'] = np.arange(len(target)) % 7 + 1.
    ids = tuple(target.test_id)
    inputs = ids, tuple(costs.estimated_cost_ms), (.25,) * len(ids)
    choices = []
    results = []
    for model in wf.MODELS:
        for arm in wf.ARMS:
            for variant, col in wf.PROBABILITY_COLUMNS.items():
                # Keep the other model slots fixed at the zero-risk fallback.
                p = pred[col].to_numpy() if model == 'random_forest' else np.zeros(len(ids))
                for rho in wf.RHOS:
                    s = _select_with_cost_provider(pred[wf.KEY], lambda: costs, p, rho)
                    status, pair = wf._h2_pair(s, inputs, model, variant, rho, index)
                    choices.append(wf.Choice(arm, model, variant, rho, cutoff, 'computed',
                                             s, tuple(p), ids, status, pair))
                    results.append((s.selected_test_ids, s.estimated_selected_cost_ms, s.fallback_reason))
    digest = receipt(wf.PROJECT, index, pred, choices, cost_provider=lambda: costs)
    h = row_hasher()
    update_rows(h, wf.PROJECT, index, target.set_index('test_id'), ids)
    # Reveal generated outcomes only after all 108 choices have been fixed.
    oracle = target[wf.KEY + ['failed']].assign(execution_time_ms=np.arange(len(ids)) + 1.)
    reports, paired, statuses, keys = [], [], [], []
    for c in choices:
        keys.append((c.model, c.arm, c.variant, c.rho))
        metrics = wf.evaluate_post_selection(
            oracle, c.selection, rho=c.rho, model=c.model,
            probability=wf.PROBABILITY_COLUMNS[c.variant], cost_policy='historical_median',
            baseline='risk_density', observation_regime=wf.REGIME)
        reports.append((c.arm, metrics, c.selection.retained_risk_ratio))
        step = SimpleNamespace(project_id=wf.PROJECT, build_index=index, model=c.model,
                               probability_variant=c.variant, selected_test_ids=c.selection.selected_test_ids,
                               selection_mode=c.selection.selection_mode, report=metrics,
                               h2_status=c.h2_status, h2_budget_pairing=c.h2_pairing)
        rows, states = wf._score_h2([step], oracle)
        assert len(rows) == (64 if c.model == 'random_forest' else 0)
        statuses.append((c.arm, states))
        paired.extend((c.arm, row) for row in rows)
    assert len(set(keys)) == 108 and len(paired) == 36 * 64
    return dict(selection=results, receipt=digest, paired_rows=h.hexdigest(), keys=keys,
                reports=exact(reports), paired=exact(paired), statuses=exact(statuses))


def exact(value):
    """Keep every report field, including signed zero and undefined metrics."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return {'float64': np.float64(value).tobytes().hex()}
    if isinstance(value, dict):
        return {k: exact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact(v) for v in value]
    return value


def ordinal(forest, transformed, reverse=False):
    """Independent test reference, downstream of the fitted sklearn preprocessor."""
    assert (forest.n_estimators, forest.n_jobs, forest.random_state) == (100, -1, 42)
    assert len(forest.estimators_) == 100 and forest.classes_.tolist() == [0, 1]
    matrix = forest._validate_X_predict(transformed)
    total = np.zeros((len(matrix), 2), dtype=np.float64)
    trees = reversed(forest.estimators_) if reverse else forest.estimators_
    for tree in trees:
        assert tree.classes_.tolist() == [0, 1]
        values = tree.predict_proba(matrix, check_input=False)
        assert values.shape == total.shape
        total += values
    total /= 100
    return total


def bits(left, right):
    x, y = (np.asarray(v, dtype=np.float64) for v in (left, right))
    assert x.shape == y.shape and x.size and np.isfinite(x).all() and np.isfinite(y).all()
    return int(np.count_nonzero(x.view(np.uint64) != y.view(np.uint64)))


def require_probability(left, right):
    assert bits(left, right) == 0, 'probability bits differ'


def negative_groups(m, x):
    saved = m.groups
    for bad in (saved[:-1], saved[::-1], (saved[1],) + saved[1:]):
        m.groups = bad
        with pytest.raises(ValueError, match='schedule'):
            m.predict_proba(x)
    m.groups = saved
    with patch('sklearn.__version__', 'incompatible'), pytest.raises(RuntimeError, match='1.6.1'):
        m.predict_proba(x)
    with patch.object(m, 'classes_', np.array([1, 0])), pytest.raises(ValueError, match='class ordering'):
        m.predict_proba(x)
    with patch('sklearn.tree.DecisionTreeClassifier.predict_proba', return_value=np.zeros((1, 2))):
        with pytest.raises(ValueError, match='Incomplete'):
            m.predict_proba(x)
    path = m.root / '95.pkl'
    original = path.read_bytes()
    path.rename(m.root / 'missing')
    with pytest.raises(FileNotFoundError):
        m.predict_proba(x)
    path.write_bytes(b'broken')
    with pytest.raises(ValueError, match='fingerprint'):
        m.predict_proba(x)
    # Rehash intentionally malformed content to exercise semantic checks.
    for reason in ('identity', 'count', 'class ordering'):
        start, trees = pickle.loads(original)
        if reason == 'identity':
            trees[-1].random_state ^= 1
        elif reason == 'count':
            trees.pop()
        else:
            trees[-1].classes_ = np.array([1, 0])
        blob = pickle.dumps((start, trees), protocol=5)
        path.write_bytes(blob)
        m.groups = saved[:-1] + ((start, hashlib.sha256(blob).digest()),)
        with pytest.raises(ValueError, match=reason):
            m.predict_proba(x)
    path.write_bytes(original)
    m.groups = saved


def exercise(n, mode, root):
    check_version()
    dev, target = fixture(n)
    grouped = mode in ('C', 'D')
    evidence = {'vectors': []}
    original = snap.fit_probability_model
    predict = snap.positive_probability

    def fit(model, x, y):
        evidence['training_rows'] = len(x)
        if grouped:
            return GeneratedGroups(model, x, y, root)
        return original(model, x, y)

    def capture(model, frame):
        if grouped:
            result = predict(model, frame)
        else:
            forest = model.named_steps['model']
            # Replace only the classifier prediction, including during calibrator fit.
            with patch.object(forest, 'predict_proba', lambda x: ordinal(forest, x)):
                result = predict(model, frame)
            if mode == 'A' and not evidence['vectors']:
                reverse = ordinal(forest, model[:-1].transform(frame), reverse=True)[:, 1]
                with pytest.raises(AssertionError, match='probability bits'):
                    require_probability(result, reverse)
                print(n, 'reverse order detected', bits(result, reverse), flush=True)
        assert result.shape == (len(frame),) and result.dtype == np.float64
        evidence['vectors'].append(result.tolist())
        return result

    with patch.object(snap, 'fit_probability_model', fit), patch.object(snap, 'positive_probability', capture):
        s = snap.fit_rq1_snapshot(dev, model_name='random_forest', **wf._configs())
        assert s.calibration_support_sufficient and s.platt is not None and s.isotonic is not None
        pred = snap.predict_from_rq1_snapshot(s, target.drop(columns='failed'))
    assert pred[wf.KEY].equals(target[wf.KEY])
    m = s.fitted_model
    evidence['support'] = bool(s.calibration_support_sufficient)
    evidence['classes'] = m.classes_.tolist()
    evidence['cutoffs'] = [s.model_fit_last_build_index, s.calibration_first_build_index,
                           s.calibration_last_build_index, s.last_development_build_index]
    assert evidence['cutoffs'] == {2048: [101,102,127,127], 10000: [159,160,199,199]}[n]
    groups = m.batches() if grouped else [m.named_steps['model'].estimators_]
    evidence['trees'] = [fingerprint(t, evidence['training_rows']) for group in groups for t in group]
    assert len(evidence['trees']) == 100 and any(t['mixed'] for t in evidence['trees'])
    require_probability(evidence['vectors'][1], pred['p_uncalibrated'])
    for col in ('p_platt', 'p_isotonic'):
        evidence['vectors'].append(pred[col].tolist())
    assert list(map(len, evidence['vectors'])) == {2048: [416,16,16,16], 10000: [2000,50,50,50]}[n]
    evidence.update(decisions(pred, target, s.last_development_build_index))
    fallback = _select_with_cost_provider(pred[wf.KEY], lambda: pytest.fail('zero risk read costs'),
                                          np.zeros(len(pred)), .95)
    assert fallback.fallback_reason == 'zero_total_predicted_risk'
    assert fallback.selected_test_ids == tuple(pred.test_id)
    if mode == 'C':
        negative_groups(m, target[list(wf.F1_ONLY_FEATURES)])
        print(n, 'group negative checks passed', flush=True)
    (root / 'result.json').write_text(json.dumps(evidence, allow_nan=False))


def compare(a, b):
    assert a['classes'] == b['classes'] == [0, 1]
    assert a['support'] and b['support']
    assert len(a['trees']) == len(b['trees']) == 100
    assert len(a['vectors']) == len(b['vectors']) == 4
    assert len(a['selection']) == len(b['selection']) == 108
    assert len(a['paired']) == len(b['paired']) == 2304

    def differences(field, extract=lambda v: v):
        assert len(a[field]) == len(b[field])
        return sum(extract(x) != extract(y) for x, y in zip(a[field], b[field]))

    counts = dict(trees=differences('trees'), sets=differences('selection', lambda s: set(s[0])),
                  order=differences('selection', lambda s: s[0]),
                  costs=differences('selection', lambda s: exact(s[1])),
                  fallback=differences('selection', lambda s: s[2]),
                  risk=differences('reports'), paired=differences('paired'),
                  receipts=int(a['receipt'] != b['receipt']))
    for name, x, y in zip(('cal_input', 'raw', 'platt', 'isotonic'), a['vectors'], b['vectors']):
        counts[name] = bits(x, y)
    for field, count in counts.items():
        assert count == 0, f"{field} mismatches: {count}"
    assert a == b  # includes all status, row digests, keys, training counts and cutoffs
    return counts


@pytest.mark.parametrize('n', [2048, 10000])
def test_generated_diagnostic(n, tmp_path):
    results = {}
    for mode in 'ABCD':
        root = tmp_path / mode
        root.mkdir()
        subprocess.run(
            [sys.executable, '-B', __file__, str(n), mode, str(root)],
            check=True,
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2])),
        )
        results[mode] = json.loads((root / 'result.json').read_text())
    summary = {}
    for pair in ('AB', 'CD', 'AC', 'BD'):
        summary[pair] = compare(results[pair[0]], results[pair[1]])
        print(n, pair, summary[pair])
    (tmp_path / 'comparisons.json').write_text(json.dumps(summary))
    damaged = results['D']
    raw = damaged['vectors'][1]
    raw[0] = float(np.nextafter(raw[0], 1.))
    with pytest.raises(AssertionError, match='raw'):
        compare(results['A'], damaged)
    raw.pop()
    with pytest.raises(AssertionError):
        compare(results['A'], damaged)


if __name__ == '__main__':
    exercise(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
