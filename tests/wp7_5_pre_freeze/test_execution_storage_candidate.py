import json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import pytest
import numpy as np
from src.tcp_ci.pre_freeze.execution_storage_candidate import PrefixStore, AttemptJournal, ResourceBudget, run_fixture, run_core, COLUMNS, verify_run_complete
from src.tcp_ci.pre_freeze.durable_project_candidate import verify_complete, digest
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader
from test_final_report_evidence_candidate import generated, PID, REG
from src.tcp_ci.pre_freeze.report_sap_adapter_v2_candidate import extract
from src.tcp_ci import walk_forward_pre_freeze_v1 as v1, walk_forward_incremental_v1 as inc
from src.tcp_ci.walk_forward_causal_state_v1 import CausalState

def entries(path):
    records=[json.loads(p.read_text()) for p in sorted(path.glob('*.json'))]
    assert [r['seq'] for r in records]==list(range(len(records))) and all(r['project_id']==PID for r in records)
    return records

def frame(i):
    values={'project_id':[PID]*2,'build_id':['000'+str(i)]*2,'build_index':[i]*2,'test_id':['0002','10']}
    for k in v1.F1_ONLY_FEATURES:
        values[k]=[np.nan,float(i)/3] if k in ('failure_rate_history','recent_failure','time_since_last_failure_builds','execution_time_mean_history_ms') else [0,i]
    values['failed']=np.array([0,1],dtype='int8')
    return pd.DataFrame(values,columns=COLUMNS)

def test_prefix_exact_bits_order(tmp_path):
    parts=[]
    with PrefixStore(tmp_path/'store',PID) as s:
        for i in range(1,8):
            f=frame(i);parts.append(f);s.append(f)
            got=s.materialize(i);want=pd.concat(parts,ignore_index=True)
            pd.testing.assert_frame_equal(got,want,check_exact=True)
            for c in got.select_dtypes(include='float'):
                assert np.array_equal(got[c].to_numpy().view('uint64'),want[c].to_numpy().view('uint64'))
        with pytest.raises(ValueError,match='cutoff'):s.materialize(6)
        with pytest.raises(ValueError,match='cutoff'):s.materialize(8)
    assert s.closed

def test_prefix_bad_order_dtype_duplicate(tmp_path):
    with PrefixStore(tmp_path/'store',PID) as s:
        with pytest.raises(ValueError,match='nonchronological'):s.append(frame(2))
        s.append(frame(1))
        with pytest.raises(ValueError,match='dtype drift'):s.append(frame(2).astype({'failed':'int64'}))
        with pytest.raises(ValueError,match='identity'):s.append(frame(2).assign(test_id='same'))
        assert s.last==1 and s.count==2

def test_corrupt_prefix(tmp_path):
    with PrefixStore(tmp_path/'store',PID) as s:
        s.append(frame(1));s.db.execute("UPDATE history SET payload=X'00'");s.db.commit()
        with pytest.raises(ValueError,match='integrity'):s.materialize(1)

def test_resource_stops(tmp_path):
    (tmp_path/'data').write_bytes(b'a'*1024)
    with pytest.raises(ValueError,match='scratch byte'):ResourceBudget(tmp_path,rss_limit=2**63-1,scratch_limit=512,reserve=1).check('test')
    with pytest.raises(ValueError,match='RSS high-water'):ResourceBudget(tmp_path,rss_limit=1,reserve=1).check('test')
    with pytest.raises(ValueError,match='disk reserve'):ResourceBudget(tmp_path,rss_limit=2**63-1,reserve=2**63-1).check('test')

def test_interrupted_process(tmp_path):
    path=tmp_path/'journal'
    code='from src.tcp_ci.pre_freeze.execution_storage_candidate import AttemptJournal; import os; j=AttemptJournal(%r,%r); j.begin(161,"logistic_regression","initial"); os._exit(17)'%(str(path),PID)
    r=subprocess.run([sys.executable,'-B','-c',code],timeout=30)
    assert r.returncode==17
    assert [e['kind'] for e in entries(path)]==['PROJECT_STARTED','ATTEMPT_STARTED']
    with pytest.raises(FileExistsError):AttemptJournal(path,PID)

def test_journal_mismatch(tmp_path):
    j=AttemptJournal(tmp_path/'journal',PID);j.begin(161,'logistic_regression','initial')
    event=dict(target_build_index=161,cutoff=160,model='random_forest',arm='initial',attempt_status='SUCCESS',attempt_elapsed_ns=0)
    with pytest.raises(ValueError,match='mismatch'):j.finish(event)
    j.abort(RuntimeError('interrupted'))
    r=entries(j.path);assert r[-1]['kind']=='PROJECT_ABORTED' and r[-1]['body']['unresolved_attempt']==[161,'logistic_regression','initial']

def setup(tmp_path):
    rec,pins=generated(tmp_path/'generated');work=tmp_path/'scratch';work.mkdir()
    i=dict(scope='GENERATED_FIXTURE_ONLY',execution_authorized=False,method_freeze='NOT_APPROVED',project_id=PID,schedule=list(range(161,201)),environment={'kind':'stub_model_fixture'},**{k:'a'*64 for k in ('candidate_sha256','baseline_sha256','witness_sha256','config_sha256','writer_sha256')})
    i['fixture_inputs_sha256']=digest({'rec':rec,'pins':pins});return rec,pins,work,i

def test_fixture_integration(tmp_path):
    rec,pins,work,i=setup(tmp_path);parts=[];prefixes=[]
    with RawProjectLoader(tmp_path/'generated',rec,pins,staging_only=False) as loader:
        state=CausalState(expected_project=PID)
        for index in range(1,201):
            ctx=loader.next_context();pre=state.prepare(ctx)
            if index>160:loader.mark_fixed(index,'a'*64)
            real=state.advance(loader.reveal(index))
            f=pre[v1.KEY+list(v1.F1_ONLY_FEATURES)].merge(real[v1.KEY+['failed']],on=v1.KEY,validate='one_to_one',sort=False);f['failed']=f.failed.astype('int8');parts.append(f)
            loader.acknowledge_consumed(index,decision_sha256='a'*64 if index>160 else None)
    def fake_fit(data,model_name,timing_sink,**kw):
        cutoff=int(data.build_index.max());pd.testing.assert_frame_equal(data,pd.concat(parts[:cutoff],ignore_index=True),check_exact=True);prefixes.append((model_name,cutoff))
        e=dict(model=model_name,cutoff=cutoff,calibration_status='SUFFICIENT',model_fit_builds=cutoff-20,calibration_builds=20,expanded_by_builds=0,positive_rows=10,negative_rows=70,failing_builds=10,passing_builds=10)
        e.update({k:0 for k in ('snapshot_total_ns','model_fit_ns','calibration_prediction_ns','platt_fit_ns','isotonic_fit_ns','other_snapshot_ns')});timing_sink(e)
        return SimpleNamespace(project_id=PID,feature_columns=v1.F1_ONLY_FEATURES,last_development_build_index=cutoff,calibration_support_sufficient=True)
    def fake_predict(snapshot,pre):
        f=pre[v1.KEY].copy()
        for c in v1.PROBABILITY_COLUMNS.values():f[c]=0.0
        return f
    jpath=tmp_path/'journal';output=tmp_path/'reports'
    with RawProjectLoader(tmp_path/'generated',rec,pins,staging_only=False) as loader:
        original=loader.reveal
        def reveal(index):
            if index>160:
                r=entries(jpath)[-1];assert r['kind']=='TARGET_FIXED' and r['body']['build_index']==index
            return original(index)
        with patch.object(loader,'reveal',side_effect=reveal),patch.object(v1,'fit_rq1_snapshot',fake_fit),patch.object(inc,'predict_from_rq1_snapshot',fake_predict):
            m,path,summary=run_fixture(loader,i,output,work,jpath,budget=ResourceBudget(work,reserve=1))
    assert summary['history_rows']==800 and summary['history_builds']==200 and summary['fit_attempts']==36 and summary['receipts']==40
    assert len(prefixes)==36 and verify_complete(path,i)==m and len(m['tables'])==273
    assert verify_run_complete(path,i,jpath)==m
    ev=entries(jpath);assert len(ev)==114 and ev[-1]['kind']=='PROJECT_COMPLETE'
    assert sum(e['kind']=='ATTEMPT_STARTED' for e in ev)==sum(e['kind']=='ATTEMPT_FINISHED' for e in ev)==36
    assert sum(e['kind']=='TARGET_FIXED' for e in ev)==40
    rows=extract(path,i,REG,journal_path=jpath);assert len(rows)==15 and all(r['pair_evidence']=='EXACT_ROW_IDENTITY_LABEL_DIGEST' for r in rows[:6]);assert all(r['pairs']['block_variance']==(0.,0.) for r in rows[12:])
    first=next(x for x in ev if x['kind']=='TARGET_FIXED'); f=jpath/('%06d.json'%first['seq']); saved=f.read_bytes(); first['body']['decision_sha256']='b'*64; f.write_text(json.dumps(first))
    with pytest.raises(ValueError,match='journal/report'):verify_run_complete(path,i,jpath)
    f.write_bytes(saved)
    print('R3_D2_DISK_PREFIX_JOURNAL=PASS; 200 builds / 800 rows / 36 exact prefixes / 40 receipts / 273 payloads / 114 journal events / STUB ONLY',flush=True)

def test_failed_fit_journal_survives(tmp_path):
    rec,pins,work,i=setup(tmp_path);calls=[];jpath=tmp_path/'journal'
    def fail(*a,**k):raise RuntimeError('controlled fit failure')
    with RawProjectLoader(tmp_path/'generated',rec,pins,staging_only=False) as loader:
        original=loader.reveal
        def reveal(index):calls.append(index);return original(index)
        with patch.object(loader,'reveal',side_effect=reveal),patch.object(v1,'fit_rq1_snapshot',fail):
            with pytest.raises(RuntimeError,match='controlled fit failure'):run_fixture(loader,i,tmp_path/'reports',work,jpath,budget=ResourceBudget(work,reserve=1))
    assert calls==list(range(1,161));ev=entries(jpath);assert [e['kind'] for e in ev]==['PROJECT_STARTED','ATTEMPT_STARTED','ATTEMPT_FINISHED','PROJECT_ABORTED'];assert ev[2]['body']['attempt_status']=='FAILED_ABORTED'
    assert not list((tmp_path/'reports').glob('*/COMPLETE.json'))

def test_execution_lock(tmp_path):
    with pytest.raises(PermissionError):run_core(execution_authorized=True)
    with pytest.raises(ValueError,match='generated fixture'):PrefixStore(tmp_path/'store','datasets/JMRI@JMRI')
    with pytest.raises(ValueError,match='execution lock'):run_fixture(SimpleNamespace(project_id='datasets/JMRI@JMRI'),{},tmp_path/'out',tmp_path,tmp_path/'j')
