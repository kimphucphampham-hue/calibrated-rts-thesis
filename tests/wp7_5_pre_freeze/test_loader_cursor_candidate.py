import pandas as pd
import pytest
from unittest.mock import patch
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader,fingerprint
from test_walk_forward_raw_loader_candidate import write
from src.tcp_ci.pre_freeze.loader_cursor_candidate import _run_generated_fixture
from src.tcp_ci import walk_forward_pre_freeze_v1 as v1
from src.tcp_ci import walk_forward_incremental_v1 as inc
from src.tcp_ci.walk_forward_causal_state_v1 import CausalState

PID='datasets/synthetic@fixture'
def generated(root,pid=PID,mutate=False):
    raw=root/'data/raw/tcp_ci/main_dataset'/pid; split=root/'data/processed/tcp_ci/core_split'/pid.replace('/','__').replace('@','__')
    n=160; dev=128; ids=['0002','10','alpha','beta']; builds=[]; exe=[]; derived=[]
    for i in range(1,n+1):
        b=str(i); t=(pd.Timestamp('2020-01-01',tz='UTC')+pd.Timedelta(days=i)).isoformat();builds.append((b,t))
        for j,k in enumerate(ids):
            y=int((i+j)%(4+j)==0); d=11+7*j+i%3
            if mutate and i==129:y=1-y;d+=100000
            exe.append((b,k,'j',y,d));derived.append((pid,b,i,t))
    write(raw/'builds.csv',['id','started_at'],builds);write(raw/'exe.csv',['build','test','job','verdict','duration'],list(reversed(exe)))
    write(split/'train.csv',['project_id','build_id','build_index','build_started_at'],derived[:dev*4]);write(split/'test.csv',['project_id','build_id','build_index','build_started_at'],derived[dev*4:])
    return dict(project_id=pid,total_builds=n,development_builds=dev,development_rows=dev*4,evaluation_rows_identity_only=(n-dev)*4,source_fingerprints={k:fingerprint(split/k) for k in ('train.csv','test.csv')}),{k:fingerprint(raw/k) for k in ('builds.csv','exe.csv')}

def test_cursor_three_models(tmp_path):
    rec,pins=generated(tmp_path); counts={}; order=[]
    def sink(key,tables):
        assert key not in counts; counts[key]=len(tables['status']); assert counts[key]==128
        for name,table in tables.items():
            if 'project' in table and not table.empty: assert set(table.project)=={PID},name
        assert set(tables['status'].status)=={'computed'}
    with RawProjectLoader(tmp_path,rec,pins,staging_only=False) as loader:
        original=loader.reveal
        def reveal(i):
            if i>128: assert order[-1]==i and loader.phase=='FIXED'
            return original(i)
        with patch.object(loader,'reveal',side_effect=reveal):
            fits,physical,logical,receipts=_run_generated_fixture(loader,report_sink=sink,on_fixed=lambda i,d:order.append(i))
        assert loader.phase=='DONE'
    assert len(fits)==len(physical)==33 and len(logical)==12 and len(counts)==27 and sum(counts.values())==3456
    assert list(receipts)==order==list(range(129,161))
    print('CURSOR_3_MODELS: 33 fits / 3456 conditions / 27 strata / 32 receipts PASS',flush=True)

def test_reject_missing_choice_before_reveal(tmp_path):
    rec,pins=generated(tmp_path)
    with RawProjectLoader(tmp_path,rec,pins,staging_only=False) as loader:
        calls=[]; original=loader.reveal; choose=inc._choose_target
        def reveal(i): calls.append(i);return original(i)
        with patch.object(loader,'reveal',side_effect=reveal),patch.object(inc,'_choose_target',side_effect=lambda *a,**k:choose(*a,**k)[:-1]):
            with pytest.raises(ValueError,match='108-condition'):_run_generated_fixture(loader,report_sink=lambda *a:None)
        assert calls==list(range(1,129)) and loader.phase=='CONTEXT'

def test_real_id_rejected(tmp_path):
    rec,pins=generated(tmp_path,pid='datasets/camunda@camunda-bpm-platform')
    with pytest.raises(ValueError,match='real oracle execution locked'):
        RawProjectLoader(tmp_path,rec,pins,staging_only=False)
    with RawProjectLoader(tmp_path,rec,pins,staging_only=True) as loader:
        with pytest.raises(ValueError,match='generated fixture only'):_run_generated_fixture(loader,report_sink=lambda *a:None)
        assert loader.phase=='READY'

def test_wrong_project_state_rejected(tmp_path):
    rec,pins=generated(tmp_path)
    with RawProjectLoader(tmp_path,rec,pins,staging_only=False) as loader:
        ctx=loader.next_context()
        with pytest.raises(ValueError):CausalState().prepare(ctx)
        s=CausalState(expected_project=PID);s.prepare(ctx);oracle=loader.reveal(1)
        with pytest.raises(ValueError):s.advance(oracle.assign(project_id='datasets/synthetic@fixture2'))
        assert s.last_index==0;s.advance(oracle);assert s.last_index==1

def test_target_mutation_and_score_failure(tmp_path):
    observed=[]; truths=[]
    for mode in (False,True):
        root=tmp_path/str(mode); rec,pins=generated(root,mutate=mode)
        with RawProjectLoader(root,rec,pins,staging_only=False) as loader:
            def stop(realized,*args,**kwargs):
                truths.append(tuple(realized.failed));raise RuntimeError('test scoring stop')
            with patch.object(v1,'evaluate_post_selection',side_effect=stop):
                with pytest.raises(RuntimeError,match='test scoring stop'):_run_generated_fixture(loader,report_sink=lambda *a:None,on_fixed=lambda i,d:observed.append((i,d)))
            assert loader.phase=='REVEALED'
    assert len(observed)==2 and observed[0]==observed[1] and truths[0]!=truths[1]
