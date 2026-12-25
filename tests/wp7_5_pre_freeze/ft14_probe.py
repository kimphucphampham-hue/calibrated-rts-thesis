"""Generated component probes only. Run one stage under an external watchdog."""
import math
import pickle
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
from src.tcp_ci import walk_forward_incremental_v1 as inc
from src.tcp_ci.rq1_pipeline import build_rq1_model
from src.tcp_ci.model_runner import fit_probability_model
from src.tcp_ci.pre_freeze.execution_storage_candidate import ResourceBudget, rss_highwater, PrefixStore


def prefix(percent, budget):
    # Storage-only stress. No raw loader or fixture evidence writer involved.
    pid = 'datasets/synthetic@fixture'
    total = math.ceil(6469640 * percent / 100)
    cutoff = math.ceil(6460639 * percent / 100)
    rng = np.random.default_rng(20261129)
    start = perf_counter()
    with PrefixStore(budget.work/'history.sqlite', pid) as store:
        for end in (cutoff, total):
            while store.count < end:
                n = min(4509, end-store.count)
                index = store.last+1
                data = pd.DataFrame(dict(project_id=pid, build_id=str(index), build_index=index,
                                         test_id=[f't{k:05d}' for k in range(n)]))
                for col in wf.F1_ONLY_FEATURES:
                    data[col] = rng.random(n)
                data['failed'] = (rng.random(n)<.05).astype('int8')
                store.append(data)
                if index % 50 == 0:
                    budget.check('prefix_write')
            if end == cutoff:
                history = store.materialize(store.last)
                assert len(history) == cutoff
                print('prefix rows db_bytes shallow_frame_bytes', cutoff, store.path.stat().st_size,
                      history.memory_usage().sum(), flush=True)
                del history
        budget.check('prefix_done')
        print('storage rows db_bytes elapsed_s peak_bytes', total, store.path.stat().st_size,
              perf_counter()-start, rss_highwater(), flush=True)


def estimator(percent, budget, name):
    n = math.ceil(5128913 * percent / 100)
    rng = np.random.default_rng(20261129)
    # Independent synthetic predictors, noisy sparse labels, no calibration or replay.
    x = pd.DataFrame(rng.random((n, 7)), columns=wf.F1_ONLY_FEATURES)
    for col in ('recent_failure', 'consecutive_failures', 'consecutive_passes',
                'test_age_builds', 'time_since_last_failure_builds'):
        x[col] = np.floor(x[col] * (2 if col == 'recent_failure' else 100))
    y = pd.Series((rng.random(n) < .05).astype('int8'))
    model = build_rq1_model(name, list(x), wf._configs()['model_config'])
    budget.check('before_fit')
    start = perf_counter()
    fit_probability_model(model, x, y)
    elapsed = perf_counter() - start
    trees = model.named_steps['model'].estimators_ if name == 'random_forest' else ()
    if name == 'random_forest':
        assert len(trees) == 100
    predictions = model.predict_proba(x.iloc[:256])
    assert np.isfinite(predictions).all() and predictions.shape == (256, 2)
    with (budget.work/'model.pkl').open('xb') as f:
        pickle.dump(model, f, protocol=4)
    budget.check('after_fit')
    print(name, 'rows matrix_bytes fit_s nodes model_bytes peak_bytes', n, int(x.memory_usage(index=False).sum()),
          elapsed, sum(t.tree_.node_count for t in trees),
          (budget.work/'model.pkl').stat().st_size, rss_highwater(), flush=True)


def spool(percent, budget, *, widest_only=False):
    # Component-only. Reuse genuine three-model predictions on generated history.
    width = math.ceil(4509 * percent / 100)
    targets = 1 if widest_only else math.ceil(297 * percent / 100)
    count = max(32, targets)
    def frame(i, size):
        j = np.arange(size)
        return pd.DataFrame(dict(project_id=wf.PROJECT, build_id=str(i), build_index=i,
            test_id=[f't{k:05d}' for k in j], build_started_at=pd.Timestamp('2020-01-01', tz='UTC')+
            pd.Timedelta(days=i), failed=((i%2 == 0) & (j%7 == 0)).astype('int8'),
            execution_time_ms=10+j%13))
    # Only a small history is needed. Last development build covers all IDs.
    dev = pd.concat([frame(i, 4 if i < 4*count else width) for i in range(1,4*count+1)],
                    ignore_index=True)[wf.RAW]
    schedule = list(range(4*count+1, 5*count+1))
    ctx = pd.concat([frame(i,width if i <= schedule[targets-1] else 4)[wf.CTX]
                     for i in schedule], ignore_index=True)
    class SampleComplete(Exception):
        pass
    with inc._ScoredSpool(scratch_root=budget.work) as db:
        def sink(i, choices, reports, oracle):
            assert len(choices) == 108
            db.append(i, choices, reports, oracle)
            budget.check('append')
            if (i - 4*count) % 5 == 0:
                print('progress targets seconds bytes', i-4*count, perf_counter()-start,
                      db.size_bytes(), flush=True)
            if i == schedule[targets-1]:
                raise SampleComplete
        start = perf_counter()
        try:
            inc._run_incremental(dev, ctx, lambda i: frame(i,width)[wf.ORACLE],
                                 h2_enabled=True, scored_sink=sink)
        except SampleComplete:
            pass
        db.seal(schedule[:targets])
        print('H2 width targets spool_bytes prepare_s peak_bytes', width, targets,
              db.size_bytes(), perf_counter()-start, rss_highwater(), flush=True)
        start = perf_counter()
        total = 0
        for _, tables in db.iter_reports():
            total += len(tables['h2_build'])
            budget.check('report')
        print('H2 rows max report_s cumulative_peak_bytes', total, targets*108*64,
              perf_counter()-start, rss_highwater(), flush=True)
        assert total == targets*108*64


if __name__ == '__main__':
    mode, level = sys.argv[1:]
    if level not in ('1','10','50','100'):
        raise ValueError('invalid level')
    with tempfile.TemporaryDirectory() as directory:
        budget = ResourceBudget(Path(directory), rss_limit=4*1024**3)
        if mode == 'widest' and level == '1':
            # One maximum-width target only. Never a completed project.
            spool(100, budget, widest_only=True)
        elif mode in ('lr', 'rf', 'xgb'):
            names = {'lr': 'logistic_regression', 'rf': 'random_forest', 'xgb': 'xgboost'}
            estimator(int(level), budget, names[mode])
        else:
            {'h2': spool, 'prefix': prefix}[mode](int(level), budget)
