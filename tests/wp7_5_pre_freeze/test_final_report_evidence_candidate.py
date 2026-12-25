import json, math, zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import pytest
from src.tcp_ci.pre_freeze.final_report_evidence_candidate import row_hasher, update_rows, fit_attempt, h3_break_even
from src.tcp_ci.pre_freeze.durable_project_candidate import ProjectWriter, verify_complete, table_read, digest
from src.tcp_ci.pre_freeze.sap_candidate import registry, analyze, SCOPE
from src.tcp_ci.pre_freeze.report_sap_adapter_v2_candidate import extract, extract_archive
from src.tcp_ci.pre_freeze.execution_storage_candidate import AttemptJournal
from test_walk_forward_raw_loader_candidate import write
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader, fingerprint
from src.tcp_ci.pre_freeze.loader_cursor_candidate import _run_generated_fixture
from src.tcp_ci import walk_forward_pre_freeze_v1 as v1, walk_forward_incremental_v1 as inc

ROOT=Path(__file__).parent
PID='datasets/synthetic@fixture'
REG=registry(ROOT.parents[1]/'configs/wp7_5_r3_method_candidate.yaml')

def truth():
    return pd.DataFrame(dict(project_id=[PID,PID],build_index=[129,129],build_id=['0001','0001'],test_id=['0002','2'],failed=[1,0])).set_index('test_id')
def dh(t,ids=None):
    h=row_hasher();update_rows(h,PID,129,t,list(t.index) if ids is None else ids);return h.hexdigest()
def test_pair_digest_population():
    t=truth();assert dh(t)==dh(t.iloc[::-1]);assert dh(t)!=dh(t.assign(failed=[0,1]));assert dh(t)!=dh(t.rename(index={'0002':'02'}));assert dh(t)!=dh(t.assign(build_id='1'))
    with pytest.raises(ValueError,match='identity'):dh(t,['2','2'])
    with pytest.raises(ValueError,match='build'):dh(t.assign(project_id='foreign'))

def test_attempt_success_and_insufficient():
    for supported in (True,False):
        events=[];attempts=[];ticks=iter([100,125])
        def fitter(data,model_name,timing_sink,**kw):
            timing_sink(dict(model=model_name,cutoff=128,snapshot_total_ns=20));return SimpleNamespace(last_development_build_index=128,calibration_support_sufficient=supported)
        fit_attempt(fitter,None,model='logistic_regression',arm='initial',index=129,config={},events=events,attempt_sink=attempts.append,clock=lambda:next(ticks))
        assert events[0]['attempt_elapsed_ns']==25 and attempts[0]['attempt_elapsed_ns']==25
        assert attempts[0]['attempt_status']==('SUCCESS' if supported else 'INSUFFICIENT_CALIBRATION_SUPPORT')

def test_attempt_failure_is_recorded_and_reraised():
    attempts=[];events=[];ticks=iter([100,199])
    def fail(*a,**k):raise RuntimeError('fit error')
    with pytest.raises(RuntimeError,match='fit error'):
        fit_attempt(fail,None,model='logistic_regression',arm='h5',index=134,config={},events=events,attempt_sink=attempts.append,clock=lambda:next(ticks))
    assert not events and attempts==[dict(model='logistic_regression',arm='h5',target_build_index=134,cutoff=133,attempt_status='FAILED_ABORTED',attempt_elapsed_ns=99,error_type='RuntimeError')]

def test_attempt_invalid_timing_fails_closed():
    attempts=[];events=[];ticks=iter([100,125,126])
    def fitter(*a,**kw):
        kw['timing_sink'](dict(model='wrong',cutoff=128,snapshot_total_ns=1));return SimpleNamespace(last_development_build_index=128,calibration_support_sufficient=True)
    with pytest.raises(ValueError,match='timing identity'):
        fit_attempt(fitter,None,model='logistic_regression',arm='initial',index=129,config={},events=events,attempt_sink=attempts.append,clock=lambda:next(ticks))
    assert attempts[0]['attempt_status']=='FAILED_ABORTED' and not events

def timing_rows(schedule):
    return [dict(model=m,arm=a,target_build_index=i,cutoff=i-1,attempt_status='SUCCESS',attempt_elapsed_ns=1_000_000_000,snapshot_total_ns=999_000_000) for m in v1.MODELS for a,h in [('initial',None),('h5',5),('h10',10),('h20',20)] for j,i in enumerate(schedule) if (a=='initial' and j==0) or (h and j>0 and j%h==0)]
def rq2_rows(schedule):
    return [dict(project=PID,model='logistic_regression',probability='p_platt',rho=.95,arm=a,build_index=str(i),build_id=str(i),n_tests=4,total_failures=1,observed_full_ms=4000.,observed_selected_ms=2000. if a=='static' else 1000.) for a in ('static','h5','h10','h20') for i in schedule]
def test_break_even_exact_known_values():
    s=list(range(161,201));p=timing_rows(s);r=rq2_rows(s)
    z=h3_break_even(p,r,s,'h5',PID);assert z['saved_test_seconds']==40 and z['additional_snapshot_seconds']==7 and z['break_even_seconds']==33
    x=next(x for x in p if x['model']=='logistic_regression' and x['arm']=='h5');x['attempt_status']='INSUFFICIENT_CALIBRATION_SUPPORT';assert h3_break_even(p,r,s,'h5',PID)['n_insufficient_calibration_attempts']==1
    x['attempt_status']='FAILED_ABORTED'
    with pytest.raises(ValueError,match='completed attempt'):h3_break_even(p,r,s,'h5',PID)

def test_break_even_rejects_missing_and_unpaired():
    s=list(range(161,201));p=timing_rows(s);r=rq2_rows(s)
    with pytest.raises(ValueError,match='attempt schedule'):h3_break_even(p[:-1],r,s,'h5',PID)
    with pytest.raises(ValueError,match='target schedule'):h3_break_even(p,r[1:],s,'h5',PID)
    r[0]['total_failures']=2
    with pytest.raises(ValueError,match='denominator'):h3_break_even(p,r,s,'h5',PID)

def generated(root):
    raw=root/'data/raw/tcp_ci/main_dataset'/PID;split=root/'data/processed/tcp_ci/core_split'/PID.replace('/','__').replace('@','__');builds=[];exe=[];derived=[]
    for i in range(1,201):
        b=str(i);t=(pd.Timestamp('2020-01-01',tz='UTC')+pd.Timedelta(days=i)).isoformat();builds.append((b,t))
        for j,k in enumerate(['0002','10','alpha','beta']):
            exe.append((b,k,'j',int(j==0 and i%2==0),11+j));derived.append((PID,b,i,t))
    write(raw/'builds.csv',['id','started_at'],builds);write(raw/'exe.csv',['build','test','job','verdict','duration'],exe)
    write(split/'train.csv',['project_id','build_id','build_index','build_started_at'],derived[:640]);write(split/'test.csv',['project_id','build_id','build_index','build_started_at'],derived[640:])
    return dict(project_id=PID,total_builds=200,development_builds=160,development_rows=640,evaluation_rows_identity_only=160,source_fingerprints={k:fingerprint(split/k) for k in ('train.csv','test.csv')}),{k:fingerprint(raw/k) for k in ('builds.csv','exe.csv')}

def test_integrated_optin_report(tmp_path):
    """Actual loader, selector, reports and durable writer; stub fits/predictions only."""
    rec,pins=generated(tmp_path/'generated');schedule=list(range(161,201));attempts=[]
    i=dict(scope='GENERATED_FIXTURE_ONLY',execution_authorized=False,method_freeze='NOT_APPROVED',project_id=PID,schedule=schedule,environment={'kind':'stub_model_fixture'},**{k:'a'*64 for k in ('candidate_sha256','baseline_sha256','witness_sha256','config_sha256','writer_sha256','fixture_inputs_sha256')})
    i['fixture_inputs_sha256']=digest({'rec':rec,'pins':pins})
    def fake_fit(data,model_name,timing_sink,**kw):
        cutoff=int(data.build_index.max());e=dict(model=model_name,cutoff=cutoff,calibration_status='SUFFICIENT',model_fit_builds=cutoff-20,calibration_builds=20,expanded_by_builds=0,positive_rows=10,negative_rows=70,failing_builds=10,passing_builds=10)
        e.update({k:0 for k in ('snapshot_total_ns','model_fit_ns','calibration_prediction_ns','platt_fit_ns','isotonic_fit_ns','other_snapshot_ns')});timing_sink(e)
        return SimpleNamespace(project_id=PID,feature_columns=v1.F1_ONLY_FEATURES,last_development_build_index=cutoff,calibration_support_sufficient=True)
    def fake_predict(snapshot,pre):
        r=pre[v1.KEY].copy()
        for c in v1.PROBABILITY_COLUMNS.values():r[c]=0.0
        return r
    journal = AttemptJournal(tmp_path/'journal', PID)
    with patch.object(v1,'fit_rq1_snapshot',fake_fit),patch.object(inc,'predict_from_rq1_snapshot',fake_predict):
        with RawProjectLoader(tmp_path/'generated',rec,pins,staging_only=False) as loader,ProjectWriter(tmp_path/'reports',i) as w:
            fits,physical,logical,receipts=_run_generated_fixture(loader,report_sink=w.sink,evidence_v2=True,attempt_start=journal.begin,on_fixed=journal.fixed,attempt_sink=lambda e:(attempts.append(e),journal.finish(e)))
            m=w.finish(physical,logical,receipts);p=w.final
    assert len(fits)==len(attempts)==len(physical)==36 and len(receipts)==40 and len(m['tables'])==273
    assert verify_complete(p,i)==m
    journal.complete(m,p)
    rows=extract(p,i,REG,journal_path=journal.path);assert len(rows)==15 and all(all(x is not None for pair in row['pairs'].values() for x in pair) for row in rows[:6]+rows[12:])
    assert all(r['reason']=='NO_H2_COMPUTED_TARGETS' for r in rows[6:12])
    assert all(r['pair_evidence']=='EXACT_ROW_IDENTITY_LABEL_DIGEST' for r in rows[:6])
    # Derive the expected digest independently from generated raw identities/labels.
    import hashlib
    h=hashlib.sha256(b'rq1-paired-row-identity-label-v1\n')
    for n in schedule:
        for test in sorted(['0002','10','alpha','beta']):h.update((json.dumps([PID,str(n),n,test,int(test=='0002' and n%2==0)],separators=(',',':'))+'\n').encode())
    assert all(r['paired_row_sha256']==h.hexdigest() for r in rows[:6])
    assert all(r['break_even_seconds']==-r['additional_snapshot_seconds'] and r['pairs']['block_variance']==(0.,0.) for r in rows[12:])
    assert [r['n_refresh_attempts'] for r in rows[12:]]==[7,3,1]
    out=analyze(rows,REG,scope=SCOPE,expected_projects=[PID]);assert all(x['holm_p']==1 and not x['confirmatory_claim'] for x in out['contrasts'])
    print('R3_D1_REPORT_EVIDENCE=PASS; 40 targets / 36 stub attempts / 273 payloads / 9 defined fixture slots / 6 H2 zero-risk N/A / NO INFERENCE',flush=True)

def test_legacy_report_rejected(tmp_path):
    with zipfile.ZipFile(ROOT/'SANDBOX_PERSISTED_REPORT.fixture') as z:z.extractall(tmp_path)
    m=json.loads((tmp_path/'MANIFEST.json').read_text())
    with pytest.raises(ValueError,match='H1 paired-row digest'):extract_archive(tmp_path,m['identity'],REG)


def test_cursor_failed_attempt_before_target_reveal(tmp_path):
    rec,pins=generated(tmp_path/'generated');attempts=[];calls=[]
    def fail(*a,**k):raise RuntimeError('controlled snapshot failure')
    with RawProjectLoader(tmp_path/'generated',rec,pins,staging_only=False) as loader:
        original=loader.reveal
        def reveal(i):calls.append(i);return original(i)
        with patch.object(loader,'reveal',side_effect=reveal),patch.object(v1,'fit_rq1_snapshot',fail):
            with pytest.raises(RuntimeError,match='controlled snapshot failure'):_run_generated_fixture(loader,report_sink=lambda *a:pytest.fail('unexpected report'),evidence_v2=True,attempt_sink=attempts.append)
        assert loader.phase=='CONTEXT' and calls==list(range(1,161))
    assert len(attempts)==1 and attempts[0]['target_build_index']==161 and attempts[0]['attempt_status']=='FAILED_ABORTED' and attempts[0]['attempt_elapsed_ns']>=0
