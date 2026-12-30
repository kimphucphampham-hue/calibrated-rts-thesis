"""Generated fixture integration only. No public real-project entrypoint."""
from dataclasses import fields,is_dataclass
import hashlib,json,math
import numpy as np
import pandas as pd
from src.tcp_ci import walk_forward_pre_freeze_v1 as v1
from src.tcp_ci import walk_forward_incremental_v1 as inc
from src.tcp_ci.walk_forward_causal_state_v1 import CausalState
from src.tcp_ci.rq1_fitted_snapshot_prototype import RQ1FittedSnapshot
from src.tcp_ci.rq2_baseline_pairing import derive_random_seed

FIXTURE_IDS=frozenset(('datasets/synthetic@fixture','datasets/synthetic@fixture2'))

def require(ok,msg):
    if not ok: raise ValueError(msg)

def canonical(v):
    if isinstance(v,np.generic): v=v.item()
    if is_dataclass(v): return [type(v).__name__,[[f.name,canonical(getattr(v,f.name))] for f in fields(v)]]
    if v is None or isinstance(v,(str,bool,int)): return v
    if isinstance(v,float): return ['float',v.hex()]
    if isinstance(v,(list,tuple)): return [type(v).__name__,[canonical(x) for x in v]]
    raise TypeError('unsupported digest type '+str(type(v)))

def receipt(pid,index,pre,choices,*,cost_provider):
    universe={(m,a,p,r) for m in v1.MODELS for a in v1.ARMS for p in v1.PROBABILITY_COLUMNS for r in v1.RHOS}
    keys=[(c.model,c.arm,c.variant,c.rho) for c in choices]
    require(len(keys)==108 and set(keys)==universe,'incomplete or duplicate 108-condition matrix')
    ids=tuple(pre.test_id); require(set(pre.project_id)=={pid} and set(pre.build_index)=={index},'context mismatch')
    costs=None
    for c in choices:
        require(c.candidate_ids==ids and 0<c.cutoff<index,'choice identity/cutoff mismatch')
        if c.status=='INSUFFICIENT_CALIBRATION_SUPPORT':
            require(c.variant!='uncalibrated' and c.selection is None and not c.probabilities and c.h2_pairing is None and c.h2_status==c.status,'bad skip')
            continue
        require(c.status=='computed' and c.selection is not None and len(c.probabilities)==len(ids) and all(math.isfinite(p) and 0<=p<=1 for p in c.probabilities),'invalid computed choice')
        s=c.selection
        require(s.project_id==pid and int(s.build_index)==index and s.n_candidates==len(ids) and len(set(s.selected_test_ids))==len(s.selected_test_ids) and set(s.selected_test_ids)<=set(ids),'selection identity mismatch')
        if s.selection_mode=='fallback_retest_all':
            require(set(s.selected_test_ids)==set(ids) and s.fallback_reason in ('zero_total_predicted_risk','no_positive_prior_cost_history') and c.h2_pairing is None and c.h2_status=='not_applicable_'+s.fallback_reason,'invalid fallback')
            continue
        require(s.selection_mode=='normal_risk_density' and c.h2_status=='computed' and c.h2_pairing is not None,'missing H2')
        pair=c.h2_pairing; rp=pair.random_pair
        if costs is None:
            cost_frame=cost_provider(); require(tuple(cost_frame.test_id)==ids,'cost identity mismatch'); costs=dict(zip(ids,cost_frame.estimated_cost_ms))
        cap=math.fsum(float(costs[t]) for t in s.selected_test_ids)
        expected=('model='+c.model,'probability='+c.variant,f'rho={c.rho:.2f}','cost_policy=historical_median','observation='+v1.REGIME)
        require(rp.project_id==pid and rp.build_index==index and rp.condition_key==expected and rp.reference_selected_test_ids==tuple(sorted(s.selected_test_ids)) and rp.reference_estimated_cost_ms==cap,'H2 reference mismatch')
        require(len(rp.random_replicates)==30 and [r.repetition for r in rp.random_replicates]==list(range(30)),'incomplete random replicates')
        for r in rp.random_replicates:
            for seed,comp in ((r.matched_count_seed,'random_matched_count'),(r.budget_seed,'random_matched_budget')):
                require(seed==derive_random_seed(project_id=pid,build_index=index,condition_key=expected,repetition=r.repetition,comparator=comp),'seed identity mismatch')
            require(r.budget_capped is not None and r.budget_capped.estimated_cost_ms<=cap,'random cap exceeded')
        require(pair.failure_history_budget.estimated_cost_ms<=cap and pair.history_duration_budget.estimated_cost_ms<=cap,'history cap exceeded')
    return hashlib.sha256(json.dumps(canonical((pid,index,str(pre.build_id.iloc[0]),tuple(choices))),separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _run_generated_fixture(loader,*,report_sink,on_fixed=lambda i,d:None,evidence_v2=False,attempt_sink=None,history_store=None,attempt_start=None,resource_check=None,spool_root=None,rf_io=None,stream_h2=False,grouped_rf=False):
    """Reserved generated fixture IDs, bounded size. Full-prefix RAM, not CORE feasibility."""
    from functools import partial
    from shutil import rmtree
    require(type(grouped_rf) is bool and (not grouped_rf or (evidence_v2 and rf_io is not None)), 'generated RF requires v2 spool')
    pid=loader.project_id
    require(pid in FIXTURE_IDS and 0<loader.total<=(200 if evidence_v2 else 160) and loader.staging_summary()['rows']<=(800 if evidence_v2 else 640) and loader.phase=='READY','generated fixture only')
    if evidence_v2:
        from src.tcp_ci.pre_freeze.final_report_evidence_candidate import fit_attempt
        require(callable(attempt_sink),'attempt sink required')
    cfg=v1._configs(); config=v1.WorkingConfig(); state=CausalState(expected_project=pid)
    require(history_store is None or evidence_v2,'disk history requires evidence v2')
    require(attempt_start is None or evidence_v2,'attempt start requires evidence v2')
    training=[] if history_store is None else history_store; snapshots={}; fits=[]; events=[]; receipts={}
    schedule=list(range(loader.development+1,loader.total+1))
    with inc._ScoredSpool(project_id=pid,evidence_v2=evidence_v2,scratch_root=spool_root) as spool:
        def check(stage):
            if resource_check is not None: resource_check(stage,spool._path)
        for index in range(1,loader.total+1):
            check('before_context')
            current=loader.next_context(); pre=state.prepare(current); digest=None
            if index>loader.development:
                j=index-loader.development-1; arms=['initial'] if j==0 else [a for a,h in v1.ARMS.items() if h is not None and j%h==0]
                if arms:
                    if j:
                        inc._release_due_snapshots(snapshots, config.models, arms)
                    check('before_prefix')
                    data=pd.concat(training,ignore_index=True) if history_store is None else history_store.materialize(index-1)
                    check('after_prefix')
                    require(set(data.project_id)=={pid} and int(data.build_index.max())==index-1,'training prefix mismatch')
                    for model in config.models:
                        for arm in arms:
                            if evidence_v2:
                                check('before_fit')
                                if attempt_start is not None: attempt_start(index,model,arm)
                                fitter = v1.fit_rq1_snapshot
                                if grouped_rf and model == 'random_forest':
                                    require(arm in ('initial', 'h5', 'h10', 'h20'), 'RF arm')
                                    root = spool._path.parent / ('groups-' + arm)
                                    # Only the due arm has been released. Initial may still be shared.
                                    if root.exists():
                                        rmtree(root)
                                    root.mkdir()
                                    fitter = partial(fitter, _generated_rf_root=root)
                                s=fit_attempt(fitter,data,model=model,arm=arm,index=index,config=cfg,events=events,attempt_sink=attempt_sink)
                            else:
                                s=v1.fit_rq1_snapshot(data,model_name=model,timing_sink=events.append,**cfg)
                            check('after_fit')
                            require(s.project_id==pid and tuple(s.feature_columns)==tuple(v1.F1_ONLY_FEATURES) and s.last_development_build_index==index-1,'snapshot identity/cutoff mismatch')
                            fits.append((index,model,arm,s.last_development_build_index))
                            if rf_io is not None and model == 'random_forest' and isinstance(s, RQ1FittedSnapshot):
                                s = inc._TemporaryRF(spool._path.parent, arm, s, rf_io)
                                check('after_rf_save')
                            for a in (v1.ARMS if arm=='initial' else [arm]): snapshots[model,a]=s
                    del data, s
                decision=pre[['project_id','build_index','test_id','execution_time_mean_history_ms']].copy()
                choices=inc._choose_target(state,pre,decision,snapshots,index,config,True,project_id=pid)
                digest=receipt(pid,index,pre,choices,cost_provider=lambda:state.estimated_costs(pre))
                loader.mark_fixed(index,digest); receipts[index]=digest; on_fixed(index,digest)
                check('before_reveal')
            realized=v1._truth(current,loader.reveal(index),expected_project=pid)
            if digest is not None:
                reports=[]
                for c in choices:
                    row=dict(build_index=index,arm=c.arm,model=c.model,variant=c.variant,rho=c.rho,status=c.status)
                    if c.selection is not None:
                        row['metrics']=v1.evaluate_post_selection(realized,c.selection,rho=c.rho,model=c.model,probability=v1.PROBABILITY_COLUMNS[c.variant],cost_policy='historical_median',baseline='risk_density',observation_regime=v1.REGIME)
                    reports.append(row)
                spool.append(index,choices,tuple(reports),realized[v1.ORACLE].copy())
                del choices, reports, c
            observed=state.advance(realized[v1.ORACLE]); train=pre[v1.KEY+list(v1.F1_ONLY_FEATURES)].merge(observed[v1.KEY+['failed']],on=v1.KEY,validate='one_to_one',sort=False)
            train['failed']=train.failed.astype('int8'); training.append(train)
            loader.acknowledge_consumed(index,decision_sha256=digest)
            check('after_target')
        require(loader.phase=='DONE' and state.last_index==loader.total,'incomplete cursor')
        # Fitted models are not needed during report materialization.
        for slot in set(s for s in snapshots.values() if isinstance(s, inc._TemporaryRF)):
            slot.path.unlink()
        snapshots.clear()
        if grouped_rf:
            for root in spool._path.parent.glob('groups-*'):
                rmtree(root)
        del state, training, current, pre, realized, observed, train
        spool.seal(schedule); physical,logical=v1._timing_report(fits,events)
        for key,tables in spool.iter_reports(stream_h2=stream_h2):
            check('before_report_sink'); report_sink(key,tables); check('after_report_sink')
            del tables
    return fits,physical,logical,receipts
