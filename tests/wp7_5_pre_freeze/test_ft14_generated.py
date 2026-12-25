"""FT1.4 engineering only. No external inputs or production entry point."""
import json
from pathlib import Path

import pytest
from project_supervisor_candidate import identity
from test_final_report_evidence_candidate import generated, REG, PID
from src.tcp_ci.pre_freeze import report_sap_adapter_candidate as legacy
from src.tcp_ci.pre_freeze import report_sap_adapter_v2_candidate as current
from src.tcp_ci.pre_freeze.execution_storage_candidate import run_fixture, table_read
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader


def test_genuine_run(tmp_path):
    root = tmp_path/'generated'
    rec, pins = generated(root)
    job = identity(rec, pins)
    job['environment']['kind'] = 'generated_real_estimators'
    from src.tcp_ci.pre_freeze.durable_project_candidate import digest, sha
    job['candidate_sha256'] = digest([job['candidate_sha256'], sha(Path(__file__))])
    work = tmp_path/'scratch'
    work.mkdir()
    journal = tmp_path/'journal'
    with RawProjectLoader(root, rec, pins, scratch_root=work, staging_only=False) as loader:
        manifest, path, stats = run_fixture(loader, job, tmp_path/'reports', work, journal)
    print(stats, flush=True)
    # Cache the shared initial snapshot once per target, then load each distinct arm.
    assert stats['rf_saves'] == 12 and stats['rf_loads'] == 5+10+30+80
    assert stats['rf_save_ns'] > 0 and stats['rf_load_ns'] > 0
    assert not list(work.rglob('rf-*.pkl'))
    assert stats['fit_attempts'] == 36 and stats['receipts'] == 40
    def read(name):
        return table_read(path/name, manifest['tables'][name])
    fits = read('physical.jsonl.gz')
    assert set(fits.attempt_status) == {'SUCCESS'}
    assert (fits.cutoff == fits.target_build_index - 1).all()
    for key, minimum in dict(model_fit_builds=100, calibration_builds=20, positive_rows=5,
                             negative_rows=5, failing_builds=2, passing_builds=2).items():
        assert min(fits[key]) >= minimum
    assert len(job['schedule']) >= 20
    assert (fits.attempt_elapsed_ns >= fits.snapshot_total_ns).all()
    print('attempt_ns', fits.groupby('model').attempt_elapsed_ns.sum().to_dict(), flush=True)
    assert sum(read(n).shape[0] for n in manifest['tables'] if n.endswith('__status.jsonl.gz')) == 4320
    assert sum(read(n).shape[0] for n in manifest['tables'] if n.endswith('__rq1.jsonl.gz')) == 36
    for adapter in (legacy, current):
        def extract():
            return adapter.extract(path, job, REG, journal_path=journal)
        rows = extract()
        assert len(rows) == 15 and all(r['n_common'] == 40 for r in rows[6:12])
        with pytest.raises(ValueError):
            adapter.extract_archive(path, job, REG)
        with pytest.raises(FileNotFoundError):
            adapter.extract(path, job, REG, journal_path=tmp_path/'missing')
        with pytest.raises(ValueError):
            adapter.extract(path, dict(job, project_id=PID+'2'), REG, journal_path=journal)
        last = sorted(journal.iterdir())[-1]
        saved = last.read_bytes()
        last.unlink()
        with pytest.raises(ValueError):
            extract()
        for key in ('abort', 'hash'):
            event = json.loads(saved)
            if key == 'abort':
                event['kind'] = 'PROJECT_ABORTED'
            else:
                event['body']['manifest_sha256'] = '0'*64
            last.write_text(json.dumps(event))
            with pytest.raises(ValueError):
                extract()
        last.write_bytes(saved)
        for f in (journal/'000007.json', path/'receipts.jsonl.gz'):
            original = f.read_bytes()
            if f.parent == journal:
                event = json.loads(original)
                assert event['kind'] == 'TARGET_FIXED'
                event['body']['decision_sha256'] = '0'*64
                f.write_text(json.dumps(event))
            else:
                f.write_bytes(original+b'x')
            with pytest.raises(ValueError):
                extract()
            f.write_bytes(original)


def test_effective_models_and_support(tmp_path):
    import pickle
    import numpy as np
    import pandas as pd
    from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
    from src.tcp_ci.walk_forward_causal_state_v1 import CausalState
    from src.tcp_ci.pre_freeze.final_report_evidence_candidate import fit_attempt
    from src.tcp_ci.pre_freeze.durable_project_candidate import digest
    from src.tcp_ci.pre_freeze.execution_storage_candidate import AttemptJournal

    cfg = wf._configs()
    names = wf.load_yaml(Path('configs/wp7_5_r3_method_candidate.yaml'))['rq1']['features']
    assert tuple(names) == tuple(wf.F1_ONLY_FEATURES) and len(names) == 7
    state = CausalState(expected_project=PID)
    rec, pins = generated(tmp_path)
    parts = []
    with RawProjectLoader(tmp_path, rec, pins, staging_only=False) as loader:
        for i in range(1, 161):
            pre = state.prepare(loader.next_context())
            observed = state.advance(loader.reveal(i))
            parts.append(pre[wf.KEY+names].merge(observed[wf.KEY+['failed']], validate='one_to_one'))
            loader.acknowledge_consumed(i)
        target = state.prepare(loader.next_context())[wf.KEY+names]
    data = pd.concat(parts, ignore_index=True)
    data['failed'] = data.failed.astype('int8')
    assert data[names].to_numpy().dtype == np.float64
    assert set(data.loc[data.build_index <= 128,'failed']) == {0,1}
    models = wf.load_yaml(Path('configs/rq1_models_v1.yaml'))['models']
    for name, expected_type in zip(wf.MODELS, ('LogisticRegression','RandomForestClassifier','XGBClassifier')):
        s = wf.fit_rq1_snapshot(data, model_name=name, **cfg)
        assert s.model_fit_last_build_index == 128 < s.calibration_first_build_index
        assert s.calibration_last_build_index == 160
        assert s.platt.epsilon == 1e-6 and s.isotonic.out_of_bounds == 'clip'
        prep, est = s.fitted_model.steps
        assert type(est[1]).__name__ == expected_type
        transform = prep[1].named_transformers_['numeric']
        imputer = transform.named_steps['imputer']
        assert imputer.strategy == 'median' and imputer.add_indicator
        assert transform.named_steps['scaler'].n_samples_seen_ == 512
        expected = {k:v for k,v in models[name].items() if k not in ('status','probability_output')}
        actual = {k:est[1].get_params()[k] for k in expected}
        assert actual == expected
        # Normalize YAML integer representations of float-valued estimator options.
        typed = {k:type(actual[k])(v) if v is not None else v for k,v in expected.items()}
        assert digest(actual) == digest(typed)
        print(name, digest(actual), 'snapshot_bytes', len(pickle.dumps(s, protocol=4)))
        if name == 'random_forest':
            from src.tcp_ci.walk_forward_incremental_v1 import _TemporaryRF
            io = dict(rf_save_ns=0, rf_load_ns=0, rf_saves=0, rf_loads=0)
            slot = _TemporaryRF(tmp_path, 'initial', s, io)
            restored = slot.load()
            assert restored.model_name == name and restored.project_id == PID
            assert restored.last_development_build_index == 160
            pd.testing.assert_frame_equal(wf.predict_from_rq1_snapshot(s, target),
                                          wf.predict_from_rq1_snapshot(restored, target),
                                          check_exact=True)
            slot.path.write_bytes(b'corrupt')
            with pytest.raises(ValueError, match='fingerprint'):
                slot.load()
    model = 'logistic_regression'
    attempts = []
    def fit(frame):
        return fit_attempt(wf.fit_rq1_snapshot, frame, model=model, arm='initial',
                           index=len(frame)//4+1, config=cfg, events=[], attempt_sink=attempts.append)
    limited = data.copy()
    limited.loc[limited.build_index > 100, 'failed'] = 0
    s = fit(limited)
    assert not s.calibration_support_sufficient and s.platt is None and s.isotonic is None
    assert attempts[-1]['attempt_status'] == 'INSUFFICIENT_CALIBRATION_SUPPORT'
    pred = wf.predict_from_rq1_snapshot(s, target)
    assert pred.p_uncalibrated.between(0, 1).all()
    assert pred[['p_platt','p_isotonic']].isna().all().all()
    for bad in (data.assign(failed=0), data.iloc[:400]):
        with pytest.raises(ValueError):
            fit(bad)
        event = attempts[-1]
        assert event['attempt_status'] == 'BASE_FIT_PREREQUISITE_FAILED'
        j = AttemptJournal(tmp_path/str(len(bad)), PID)
        j.begin(event['target_build_index'], model, 'initial')
        j.finish(event)
        j.abort(ValueError('base fit unavailable'))
        assert event['attempt_elapsed_ns'] >= 0


def test_locked_configuration(tmp_path):
    import hashlib
    from src.tcp_ci.pre_freeze.sap_candidate import registry
    from src.tcp_ci.pre_freeze.execution_storage_candidate import run_core
    from project_supervisor_candidate import run_core as supervisor_core
    config = Path('configs/wp7_5_r3_method_candidate.yaml').read_bytes()
    old = config.replace(b'STAGING_IMPLEMENTED_PRODUCTION_NOT_AUTHORIZED', b'NOT_IMPLEMENTED')
    assert hashlib.sha256(old).hexdigest() == '0705dd8b3493908a8188d72b0b26331e143e568800c3b70e50c18e49f211beb5'
    for payload in (old, config+b' '):
        path = tmp_path/'candidate.yaml'
        path.write_bytes(payload)
        with pytest.raises(ValueError, match='fingerprint'):
            registry(path)
    for func in (run_core, supervisor_core):
        with pytest.raises(PermissionError):
            func(method_freeze='APPROVED', execution_authorized=True)


def test_odd_halves_and_postcondition():
    import pandas as pd
    import numpy as np
    from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
    from src.tcp_ci.rq2_selector import _make_result
    status = pd.DataFrame([dict(project=PID, model='logistic_regression', probability='platt',
        rho=.95, arm=a, build_index=i, status='computed') for i in range(1, 42) for a in wf.ARMS])
    rows, _ = wf._rq3_common_targets(status, pd.DataFrame(), range(1,42))
    assert rows.first_common.eq(20).all() and rows.second_common.eq(21).all()
    # Isolate the numerical postcondition, without changing the greedy stopping rule.
    for gap in (5e-13, 2e-12):
        p = np.array([.95-gap, .05+gap])
        def check():
            return _make_result(['a','b'], p, np.ones(2), [0], 1., .95, 'heuristic')
        if gap < 1e-12:
            assert check().retained_risk < .95
        else:
            with pytest.raises(RuntimeError):
                check()


def test_calibration_recovery_at_scheduled_refresh():
    """Initial calibration window has no failures. Five targets add six positives."""
    import pandas as pd
    from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
    from src.tcp_ci.walk_forward_incremental_v1 import _run_incremental

    def build(i):
        return pd.DataFrame([
            dict(project_id=wf.PROJECT, build_id=str(i), build_index=i, test_id=str(k),
                 build_started_at=pd.Timestamp('2020-01-01', tz='UTC') + pd.Timedelta(days=i),
                 failed=int((i <= 100 or i > 128) and i % 2 == 1 and k < 2),
                 execution_time_ms=10+k) for k in range(4)])
    dev = pd.concat([build(i) for i in range(1,129)], ignore_index=True)
    contexts = pd.concat([build(i)[wf.CTX] for i in range(129,161)], ignore_index=True)
    events = []
    def fixed(index, choices):
        assert len(choices) == 108
        for choice in choices:
            h = wf.ARMS[choice.arm]
            j = index-129
            assert choice.cutoff == 128 + (j//h*h if h else 0)
            skip = choice.variant != 'uncalibrated' and choice.cutoff == 128
            assert (choice.selection is None) == skip
            if skip:
                assert choice.status == 'INSUFFICIENT_CALIBRATION_SUPPORT'
                assert choice.h2_pairing is None and not choice.probabilities
        events.append(index)
    def reveal(index):
        assert events[-1] == index
        return build(index)[wf.ORACLE]
    fits, _, _ = _run_incremental(dev, contexts, reveal, on_fixed=fixed, h2_enabled=True,
                                  scored_sink=lambda *args: None)
    assert len(fits) == 33 and events == list(range(129,161))


def test_sap_inventory_and_guard_boundaries():
    from test_sap_candidate import make, run
    from src.tcp_ci.pre_freeze.sap_candidate import analyze, SCOPE
    rows = make(8)
    expected = [f'datasets/synthetic@p{i}' for i in range(8)]
    with pytest.raises(ValueError, match='inventory'):
        analyze(rows, REG, scope=SCOPE, expected_projects=expected+expected[:1])
    for r in rows:
        r.update(reference_fr=.95, break_even_seconds=0.)
    rows[0]['auc_delta'] = -1e-5
    out = run(rows, n=8, assumptions_ok=True)
    assert not out[0]['gates']['auc_delta']['pass']
    assert out[6]['gates']['reference_fr']['pass']
    assert out[12]['gates']['break_even_seconds']['pass']
    assert not any(r['confirmatory_claim'] for r in out)


def test_h2_mask_parity():
    import numpy as np
    from src.tcp_ci.rq2_h2_postselection_reporting import _score_one
    rng = np.random.default_rng(20261129)
    ids = tuple(f't{i}' for i in rng.permutation(451))
    failures = rng.integers(0, 2, size=len(ids))
    durations = rng.random(len(ids))
    for selected in ((), ids[::-2], ids[::-1]):
        original = np.array([v in set(selected) for v in ids], dtype=bool)
        row = _score_one(common={}, baseline='random_matched_budget', role='budget_comparator',
                         repetition=0, selected=selected, estimated_cost_ms=1., cap_ms=1.,
                         oracle_ids=ids, failures=failures, durations=durations)
        assert row['observed_selected_ms'] == float(np.sum(durations[original]))
        assert row['captured_failures'] == int(np.sum(failures[original]))
        assert row['n_selected'] == original.sum()


def test_retire_only_due_snapshots():
    import weakref
    from src.tcp_ci.walk_forward_incremental_v1 import _release_due_snapshots

    class Snapshot:
        pass

    initial = Snapshot()
    slots = {('rf', arm): initial for arm in ('static', 'h5', 'h10', 'h20')}
    _release_due_snapshots(slots, ['rf'], ['h5'])
    assert slots == {('rf', a): initial for a in ('static', 'h10', 'h20')}
    slots['rf', 'h5'] = Snapshot()
    prior = weakref.ref(slots['rf', 'h5'])
    _release_due_snapshots(slots, ['rf'], ['h5', 'h10'])
    assert prior() is None
    assert slots == {('rf', 'static'): initial, ('rf', 'h20'): initial}
    with pytest.raises(ValueError):
        _release_due_snapshots(slots, ['rf'], ['static'])


def test_indexed_oracle_exact_filter_order():
    import pandas as pd
    from src.tcp_ci.rq2_h2_postselection_reporting import _oracle_for_build, _oracle_positions

    projects = [PID, PID+'2']
    oracle = pd.DataFrame([
        dict(project_id=p, build_id=str(i), build_index=str(i), test_id=t,
             failed=int(t == 'b'), execution_time_ms=cost)
        for t, cost in [('c', 1e12), ('a', .0001), ('b', .0002)]
        for i in [2, 1] for p in projects
    ], index=[0, 1]*6)
    positions = _oracle_positions(oracle)
    for p in projects:
        for i in (1, 2):
            original = oracle.loc[oracle.project_id.eq(p) & oracle.build_index.astype(float).eq(i)]
            pd.testing.assert_frame_equal(_oracle_for_build(oracle, positions, p, i), original,
                                          check_exact=True)
    with pytest.raises(ValueError, match='Duplicate'):
        _oracle_positions(pd.concat([oracle, oracle.iloc[:1]]))
    with pytest.raises(ValueError, match='Missing'):
        _oracle_for_build(oracle, positions, PID, 3)
