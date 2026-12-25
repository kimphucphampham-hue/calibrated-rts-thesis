"""Opt-in generated-fixture reporting evidence. No CORE entrypoint or approval."""
import hashlib, json, math
from time import perf_counter_ns


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def row_hasher():
    h = hashlib.sha256()
    h.update(b'rq1-paired-row-identity-label-v1\n')
    return h


def update_rows(h, project, index, truth, ids):
    """Bind the exact row population/labels consumed by RQ1, not probabilities."""
    require(len(ids) == len(truth) and len(set(ids)) == len(ids) and set(ids) == set(truth.index), 'RQ1 pair identity mismatch')
    require(set(truth.project_id) == {project} and set(truth.build_index) == {index} and truth.build_id.nunique() == 1, 'RQ1 pair build mismatch')
    build = str(truth.build_id.iloc[0])
    for test in sorted(ids):
        label = truth.at[test, 'failed']
        require(isinstance(test, str) and label in (0, 1), 'invalid pair identity/label')
        h.update(json.dumps([project, build, int(index), test, int(label)], ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n')


def fit_attempt(fitter, data, *, model, arm, index, config, events, attempt_sink, clock=perf_counter_ns):
    """Count every invocation, including exceptions; errors abort rather than retry.
    On failure the sink must retain the attempt in the caller's failure evidence.
    The outer interval includes validation, splitting and all calibrator work.
    """
    require(callable(attempt_sink) and arm in ('initial', 'h5', 'h10', 'h20'), 'attempt sink/arm required')
    inner = []
    start = clock()
    try:
        snapshot = fitter(data, model_name=model, timing_sink=inner.append, **config)
        require(len(inner) == 1 and inner[0]['model'] == model and inner[0]['cutoff'] == index - 1, 'attempt timing identity mismatch')
        require(snapshot.last_development_build_index == index - 1, 'attempt cutoff mismatch')
        status = 'SUCCESS' if snapshot.calibration_support_sufficient else 'INSUFFICIENT_CALIBRATION_SUPPORT'
        elapsed = clock() - start
        require(type(elapsed) is int and elapsed >= inner[0]['snapshot_total_ns'] >= 0, 'attempt timing interval mismatch')
    except BaseException as exc:
        elapsed = clock() - start
        status = 'FAILED_ABORTED'
        if isinstance(exc, ValueError) and str(exc) in (
            'Training data must contain both target classes.',
            'Initial model-fit partition is below the configured minimum_model_fit_builds.',
        ):
            status = 'BASE_FIT_PREREQUISITE_FAILED'
        attempt_sink(dict(model=model, arm=arm, target_build_index=index, cutoff=index-1, attempt_status=status, attempt_elapsed_ns=elapsed, error_type=type(exc).__name__))
        raise
    attempt = dict(model=model, arm=arm, target_build_index=index, cutoff=index-1, attempt_status=status, attempt_elapsed_ns=elapsed)
    attempt_sink(attempt.copy())
    events.append(dict(inner[0], attempt_status=status, attempt_elapsed_ns=elapsed))
    return snapshot


def h3_break_even(physical, rq2, schedule, arm, project, *, model='logistic_regression'):
    """Complete-schedule serial-work proxy. Failed projects are not complete."""
    schedule = list(schedule)
    require(schedule and schedule == sorted(set(schedule)) and arm in ('h5','h10','h20'), 'invalid H3 schedule/arm')
    expected = {(m,'initial',schedule[0]) for m in ('logistic_regression','random_forest','xgboost')}
    expected |= {(m,a,i) for m in ('logistic_regression','random_forest','xgboost') for a,h in [('h5',5),('h10',10),('h20',20)] for j,i in enumerate(schedule) if j>0 and j%h==0}
    keys = [(r['model'],r['arm'],r['target_build_index']) for r in physical]
    require(len(keys) == len(expected) and set(keys) == expected, 'attempt schedule incomplete/duplicate')
    for r in physical:
        require(r['cutoff'] == r['target_build_index']-1 and r['attempt_status'] in ('SUCCESS','INSUFFICIENT_CALIBRATION_SUPPORT'), 'invalid completed attempt')
        require(type(r['attempt_elapsed_ns']) is int and type(r['snapshot_total_ns']) is int and r['attempt_elapsed_ns'] >= r['snapshot_total_ns'] >= 0, 'invalid attempt time')
    def arm_rows(a):
        rows = [r for r in rq2 if r['arm'] == a]
        d = {}
        for r in rows:
            i = r['build_index']
            require(type(i) is int or (isinstance(i,str) and i.isascii() and i.isdecimal() and str(int(i))==i), 'invalid build index')
            i = int(i)
            require(i not in d and r['project']==project and r['model']==model and r['probability']=='p_platt' and r['rho']==.95, 'H3 RQ2 identity mismatch')
            for k in ('observed_selected_ms','observed_full_ms'):
                v=r[k]; require(type(v) in (int,float) and math.isfinite(v) and v>=0,'invalid duration')
            require(r['observed_selected_ms']<=r['observed_full_ms'],'selected exceeds full duration')
            d[i]=r
        require(set(d)==set(schedule), 'H3 incomplete target schedule')
        return d
    static, periodic = arm_rows('static'), arm_rows(arm)
    for i in schedule:
        require(all(static[i][k]==periodic[i][k] for k in ('build_id','n_tests','total_failures','observed_full_ms')), 'H3 paired oracle denominator mismatch')
    refresh=[r for r in physical if r['model']==model and r['arm']==arm]
    saved=math.fsum(static[i]['observed_selected_ms']-periodic[i]['observed_selected_ms'] for i in schedule)/1000
    overhead=sum(r['attempt_elapsed_ns'] for r in refresh)/1e9
    return dict(saved_test_seconds=saved,additional_snapshot_seconds=overhead,break_even_seconds=saved-overhead,n_refresh_attempts=len(refresh),n_insufficient_calibration_attempts=sum(r['attempt_status']=='INSUFFICIENT_CALIBRATION_SUPPORT' for r in refresh),overhead_status='COMPLETE_ATTEMPT_ACCOUNTING_FIXTURE_ONLY')
