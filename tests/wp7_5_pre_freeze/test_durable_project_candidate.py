import json, os, hashlib
from pathlib import Path
import pandas as pd
import pytest
from src.tcp_ci.pre_freeze.durable_project_candidate import *

def identity():
    return dict(scope='GENERATED_FIXTURE_ONLY',execution_authorized=False,method_freeze='NOT_APPROVED',project_id='datasets/synthetic@fixture',schedule=[129,130],environment={'python':'fixture'},**{k:'a'*64 for k in ('candidate_sha256','baseline_sha256','witness_sha256','config_sha256','writer_sha256','fixture_inputs_sha256')})
def tables(key,ident):
    frames={n:pd.DataFrame() for n in TABLES}
    frames['status']=pd.DataFrame([dict(project=ident['project_id'],model=key[0],probability=key[1],rho=key[2],arm=a,build_index=i,status='computed') for a in ARMS for i in ident['schedule']]);return frames
def timing(ident):
    return pd.DataFrame([dict(model=m,arm='initial',target_build_index=129) for m in MODELS]),pd.DataFrame([dict(model=m,arm=a) for m in MODELS for a in ARMS]),{i:'a'*64 for i in ident['schedule']}
def complete(root,ident):
    with ProjectWriter(root,ident) as w:
        for k in KEYS:w.sink(k,tables(k,ident))
        m=w.finish(*timing(ident));return w.final,m

def test_scalar_roundtrip(tmp_path):
    f=pd.DataFrame({'id':['0002','NA','',None],'x':[2/27,1e-300,-0.,float('nan')],'n':pd.Series([2**60,2,3,4],dtype='int64'),'flag':[True,False,False,True]})
    p=tmp_path/'x.gz';m=table_write(p,f);g=table_read(p,m);assert list(g.id)==list(f.id);assert g.x[0].hex()==f.x[0].hex() and g.x[2].hex()==f.x[2].hex() and g.x[3] is None;assert g.n[0]==2**60;assert g.flag[0] is True

def test_complete_resume(tmp_path):
    i=identity();p,m=complete(tmp_path,i);assert len(m['tables'])==273 and verify_complete(p,i)==m
    with pytest.raises(ValueError,match='exists'):
        with ProjectWriter(tmp_path,i):pass
    j=dict(i,environment={'python':'changed'})
    with pytest.raises(ValueError,match='completion mismatch'):verify_complete(p,j)

def test_tamper(tmp_path):
    i=identity();p,m=complete(tmp_path,i);n=next(iter(m['tables']));(p/n).write_bytes(b'bad')
    with pytest.raises(ValueError,match='fingerprint'):verify_complete(p,i)

def test_incomplete_cleanup(tmp_path):
    i=identity()
    with pytest.raises(ValueError,match='incomplete reporting'):
        with ProjectWriter(tmp_path,i) as w:w.sink(KEYS[0],tables(KEYS[0],i));w.finish(*timing(i))
    assert not list(tmp_path.iterdir())

def test_duplicate_and_bad_schedule(tmp_path):
    i=identity()
    with ProjectWriter(tmp_path,i) as w:
        k=KEYS[0];f=tables(k,i);f['status']=f['status'].iloc[:-1]
        with pytest.raises(ValueError,match='schedule'):w.sink(k,f)
        w.sink(k,tables(k,i))
        with pytest.raises(ValueError,match='duplicate'):w.sink(k,tables(k,i))

def test_receipt_gate(tmp_path):
    i=identity()
    with ProjectWriter(tmp_path,i) as w:
        for k in KEYS:w.sink(k,tables(k,i))
        p,l,r=timing(i)
        with pytest.raises(ValueError,match='receipts'):w.finish(p,l,{129:'a'*64})
    assert not list(tmp_path.iterdir())

def test_timing_gate(tmp_path):
    i=identity()
    with ProjectWriter(tmp_path,i) as w:
        for k in KEYS:w.sink(k,tables(k,i))
        p,l,r=timing(i)
        with pytest.raises(ValueError,match='timing schedule'):w.finish(p.iloc[:-1],l,r)

def test_lock_and_real_rejection(tmp_path):
    i=identity()
    with pytest.raises(ValueError,match='fixture-only'):ProjectWriter(tmp_path,dict(i,project_id='datasets/facebook@buck'))
    with ProjectWriter(tmp_path,i):
        with pytest.raises(FileExistsError):
            with ProjectWriter(tmp_path,i):pass

def test_integrated_cursor_report(tmp_path):
    from test_loader_cursor_candidate import generated
    from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader
    from src.tcp_ci.pre_freeze.loader_cursor_candidate import _run_generated_fixture
    from src.tcp_ci import walk_forward_pre_freeze_v1 as v1
    import platform, sklearn, xgboost
    root=tmp_path/'generated';rec,pins=generated(root)
    i=identity();i.update(schedule=list(range(129,161)),fixture_inputs_sha256=digest({'rec':rec,'pins':pins}),environment=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__))
    # The fixture identity binds the exact extracted release fingerprints supplied by the launcher.
    if os.environ.get('R3_C1_IDENTITY_JSON'):i.update(json.loads(os.environ['R3_C1_IDENTITY_JSON']))
    with RawProjectLoader(root,rec,pins,staging_only=False) as loader, ProjectWriter(tmp_path/'reports',i) as w:
        def sink(key,frames):
            w.sink(key,frames)
            for n,frame in frames.items():
                name=stratum_name(key)+'__'+n+'.jsonl.gz';g=table_read(w.tmp/name,w.meta[name]);assert list(g.columns)==list(frame.columns) and len(g)==len(frame)
                # JSON normalized scalars (including null) must match exactly, including float bits.
                for a,b in zip(frame.itertuples(index=False,name=None),g.itertuples(index=False,name=None)):
                    assert encoded([cell(x) for x in a])==encoded([cell(x) for x in b]),name
        fits,physical,logical,receipts=_run_generated_fixture(loader,report_sink=sink)
        assert loader.phase=='DONE';m=w.finish(physical,logical,receipts);p=w.final
    assert len(fits)==33 and len(receipts)==32 and len(m['tables'])==273 and sum(x['rows'] for n,x in m['tables'].items() if n.endswith('__status.jsonl.gz'))==3456
    assert verify_complete(p,i)==m
    print('R3_C1_INTEGRATED_REPORT=PASS; 27 strata / 273 tables / 3456 statuses / 33 fits / 32 receipts; bytes='+str(sum(x['bytes'] for x in m['tables'].values())),flush=True)
