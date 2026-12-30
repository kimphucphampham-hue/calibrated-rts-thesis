"""Generated-only differential checks against the unprepared and full-frame paths."""
import zlib
import pandas as pd
import pytest

from src.tcp_ci import walk_forward_pre_freeze_v1 as wf
from src.tcp_ci import walk_forward_incremental_v1 as inc
from src.tcp_ci.rq2_h2_budget_pairing import _prepare_h2, pair_h2_budget_comparators_for_build
from src.tcp_ci.rq2_cold_start_orchestrator import _select_with_cost_provider, NO_POSITIVE_HISTORY_ERROR
from src.tcp_ci.pre_freeze import durable_project_candidate as durable
from src.tcp_ci.pre_freeze import report_sap_adapter_v2_candidate as sap
from src.tcp_ci.pre_freeze.h2_groups_candidate import H2Groups
from src.tcp_ci.pre_freeze.sap_candidate import registry
from test_durable_project_candidate import identity

PID = 'datasets/synthetic@fixture'
IDS = ('d', 'b', 'a', 'c')
COSTS = (0.1, 0.2, 0.3, 0.4)
RATES = (0.5, 0.5, 0., 1.)
KEY = ('logistic_regression', 'platt', .95)


def test_exact_pairing_and_isolation():
    prepared = _prepare_h2(PID, 129, IDS, COSTS, RATES)
    for rho in ('0.90', '0.95', '0.99'):
        for model, seed, reference in [('xgboost', 0, ('d','b')), ('logistic_regression', 42, IDS)]:
            condition = ('model='+model, 'probability=platt', 'rho='+rho,
                         'cost_policy=historical_median', 'observation='+wf.REGIME)
            args = dict(project_id=PID, build_index=129, condition_key=condition,
                        test_ids=IDS, estimated_costs_ms=COSTS, historical_failure_rates=RATES,
                        base_seed=seed, reference_selected_test_ids=reference)
            ref = pair_h2_budget_comparators_for_build(**args)
            assert len(ref.random_pair.random_replicates) == 30
            assert pair_h2_budget_comparators_for_build(**args, _prepared=prepared) == ref
    for change in [dict(project_id='other'), dict(build_index=130), dict(test_ids=IDS[::-1]),
                   dict(estimated_costs_ms=COSTS[::-1]), dict(historical_failure_rates=RATES[::-1])]:
        with pytest.raises(ValueError, match='Prepared H2'):
            pair_h2_budget_comparators_for_build(**dict(args, **change), _prepared=prepared)


def target(i, mode):
    frame = pd.DataFrame(dict(project_id=PID, build_index=i, build_id=str(i), test_id=IDS))
    costs = frame.assign(estimated_cost_ms=COSTS)
    def provider():
        if mode == 'cold':
            raise ValueError(NO_POSITIVE_HISTORY_ERROR)
        return costs
    p = (0.,)*4 if mode == 'zero' else (.8, .17, .02, .01)
    model, variant, rho = KEY
    s = _select_with_cost_provider(frame, provider, p, rho)
    status, pair = wf._h2_pair(s, (IDS,COSTS,RATES), model, variant, rho, i, project_id=PID)
    oracle = frame.assign(execution_time_ms=[1.,2.,3.,4.], failed=[i%2,0,0,0])
    metrics = wf.evaluate_post_selection(
        oracle, s, rho=rho, model=model, probability='p_platt',
        cost_policy='historical_median', baseline='risk_density', observation_regime=wf.REGIME)
    choices = [wf.Choice(a, model, variant, rho, 128, 'computed', s, p, IDS, status, pair)
               for a in wf.ARMS]
    reports = [dict(build_index=i, arm=a, model=model, variant=variant, rho=rho,
                    status='computed', metrics=metrics) for a in wf.ARMS]
    return i, choices, reports, oracle


@pytest.mark.parametrize('modes', [('normal','normal','cold','zero'), ('cold','zero')])
def test_stream_exact_and_sap(tmp_path, modes):
    ident = identity()
    ident['schedule'] = list(range(129, 129+len(modes)))
    with inc._ScoredSpool(project_id=PID, scratch_root=tmp_path) as db:
        for i, mode in zip(ident['schedule'], modes):
            db.append(*target(i, mode))
        db.seal(ident['schedule'])
        [(key, ref)] = db.iter_reports()
        assert key == KEY
        with durable.ProjectWriter(tmp_path/'reports', ident) as writer:
            for key, tables in db.iter_reports(stream_h2=True):
                writer.sink(key, tables)
                for name, expected in ref.items():
                    filename = durable.stratum_name(key)+'__'+name+'.jsonl.gz'
                    assert writer.meta[filename] == durable.table_write(tmp_path/filename, expected)
                    assert (writer.tmp/filename).read_bytes() == (tmp_path/filename).read_bytes()
                if 'normal' in modes:
                    assert isinstance(tables['h2_build'], H2Groups)
                    assert len(ref['h2_build']) == 2*4*64
                    assert set(ref['random_project'].n_repeats) == {30}
                    assert set(ref['h2_project'].n_not_applicable_builds) == {2}
                    reg = [c for c in registry('configs/wp7_5_r3_method_candidate.yaml')
                           if c['rq']=='RQ2' and 'rho095' in c['id']]
                    assert len(reg) == 3
                    rows = sap._rows(writer.tmp, ident, reg, dict(tables=writer.meta))
                    assert all(r['n_common']==2 for r in rows)
                    assert sorted(r['n_repetitions'] for r in rows)==[1,1,30]
                else:
                    assert tables['h2_build'].empty and tables['h2_project'].empty
        assert not writer.final.exists()


@pytest.mark.parametrize('damage', ['missing', 'corrupt', 'duplicate', 'missing_group', 'corrupt_group'])
def test_spool_fail_closed(tmp_path, damage):
    ident = identity()
    with inc._ScoredSpool(project_id=PID, scratch_root=tmp_path) as db:
        with pytest.raises((ValueError, EOFError, zlib.error)):
            with durable.ProjectWriter(tmp_path/'reports', ident) as writer:
                for i in ident['schedule']:
                    _, cs, rs, oracle = target(i, 'normal')
                    if damage == 'duplicate':
                        cs[1] = cs[0]
                    db.append(i, cs, rs, oracle)
                db.seal(ident['schedule'])
                if damage == 'missing':
                    db._db.execute('DELETE FROM records WHERE target=129')
                if damage == 'corrupt':
                    db._db.execute("UPDATE records SET payload=X'00'")
                for key, tables in db.iter_reports(stream_h2=True):
                    if damage == 'missing_group':
                        db._db.execute('DELETE FROM h2_rows WHERE build=129')
                    if damage == 'corrupt_group':
                        db._db.execute("UPDATE h2_rows SET payload=X'00'")
                    writer.sink(key, tables)
        assert not writer.final.exists() and not writer.tmp.exists()
