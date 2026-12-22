"""Generated fixture tests only; no user dataset access."""
import csv
import hashlib
import sqlite3
import tempfile
from pathlib import Path
import pandas as pd
import pytest
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader, CTX, ORACLE, fingerprint

PID='datasets/synthetic@fixture'
BUCK='datasets/facebook@buck'
RECEIPT=hashlib.sha256(b'synthetic-fixed-decisions').hexdigest()


def write(path,fields,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(data)


def fixture(root, pid=PID, mutation=None):
    raw=root/'data/raw/tcp_ci/main_dataset'/pid; split=root/'data/processed/tcp_ci/core_split'/pid.replace('/','__').replace('@','__')
    # Numeric tie-break 2 before 10, not lexicographic; raw executions shuffled.
    ids=['2','10','11','12','13']; ts=['2020-01-01 00:00:00']*2+['2020-01-02 00:00:00','2020-01-03 00:00:00','2020-01-04 00:00:00']
    naive=pid==BUCK
    times=[t if naive else t+'+00:00' for t in ts]
    meta=list(reversed(list(zip(ids,times))))
    exe=[(b,t,'j',j%4,0 if j==0 else 7+j) for j,b in enumerate(ids) for t in ('0002','10')]
    exe=list(reversed(exe))
    derived=[(pid,b,i,t+'+00:00') for i,(b,t) in enumerate(zip(ids,ts),1) for _ in range(2)]
    if mutation=='duplicate': exe.append(exe[0])
    if mutation=='unlinked': exe[0]=('999',*exe[0][1:])
    if mutation=='fractional': exe[0]=(*exe[0][:-1],'.5')
    if mutation=='duration_overflow': exe[0]=(*exe[0][:-1],str(2**53))
    if mutation=='verdict': exe[0]=(*exe[0][:3],4,exe[0][-1])
    if mutation=='mixed_zone': meta[0]=(meta[0][0],ts[-1]+(' +00:00' if naive else ''))
    if mutation=='duplicate_build': meta[0]=meta[1]
    if mutation=='missing_build': exe=exe[2:]
    if mutation=='time': derived[0]=(pid,'2',1,'2020-01-01 01:00:00+00:00')
    if mutation=='project': derived[0]=('wrong',*derived[0][1:])
    if mutation=='order': derived[0],derived[2]=derived[2],derived[0]
    if mutation=='tie_order': derived=[(p,{'2':'10','10':'2'}.get(b,b),i,t) for p,b,i,t in derived]
    if mutation=='partition': derived[-1]=(pid,'12',4,derived[-1][-1])
    write(raw/'builds.csv',['id','started_at'],meta);write(raw/'exe.csv',['build','test','job','verdict','duration'],exe)
    write(split/'train.csv',['project_id','build_id','build_index','build_started_at'],derived[:8]);write(split/'test.csv',['project_id','build_id','build_index','build_started_at'],derived[8:])
    record=dict(project_id=pid,total_builds=5,development_builds=4,development_rows=8,evaluation_rows_identity_only=2,source_fingerprints={n:fingerprint(split/n) for n in ('train.csv','test.csv')})
    pins={n:fingerprint(raw/n) for n in ('builds.csv','exe.csv')}
    return record,pins,raw


@pytest.mark.parametrize('pid',[PID,BUCK])
def test_full_fixture_sequence(tmp_path,pid):
    r,p,_=fixture(tmp_path,pid)
    if pid==BUCK:
        with pytest.raises(ValueError,match='real oracle execution locked'):
            RawProjectLoader(tmp_path,r,p,staging_only=False)
        with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path,staging_only=True) as a:
            assert a.staging_summary()['timezone']=='CONDITIONAL_UTC_UNRESOLVED'
            assert list(a.next_context())==CTX
            with pytest.raises(ValueError,match='staging-only'):a.reveal(1)
        return
    with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path,staging_only=False) as a:
        stats=a.staging_summary();assert stats['rows']==10 and stats['builds']==5
        assert stats['timezone']==('CONDITIONAL_UTC_UNRESOLVED' if pid==BUCK else 'EXPLICIT_OFFSET_PRESENT')
        sql=[]; a._db.set_trace_callback(sql.append)
        for b,bid in enumerate(['2','10','11','12','13'],1):
            sql.clear();ctx=a.next_context(); assert list(ctx)==CTX and set(ctx.build_id)=={bid} and set(ctx.project_id)=={pid}
            assert list(ctx.test_id)==['0002','10']; assert len(sql)==1 and sql[0].startswith('SELECT t FROM raw')
            assert str(ctx.build_started_at.dtype).startswith('datetime64[ns, UTC]') or 'UTC' in str(ctx.build_started_at.dtype)
            with pytest.raises(ValueError): a.next_context()
            with pytest.raises(ValueError): a.reveal(b+1)
            if b==5:
                with pytest.raises(ValueError,match='denied'):a.reveal(b)
                with pytest.raises(ValueError):a.mark_fixed(b,'bad')
                a.mark_fixed(b,RECEIPT)
                with pytest.raises(ValueError):a.mark_fixed(b,RECEIPT)
            else:
                with pytest.raises(ValueError):a.mark_fixed(b,RECEIPT)
            oracle=a.reveal(b);assert list(oracle)==ORACLE and list(oracle.test_id)==list(ctx.test_id)
            assert set(oracle.failed)=={int((b-1)%4!=0)} and set(oracle.execution_time_ms)=={0 if b==1 else 6+b}
            with pytest.raises(ValueError):a.reveal(b)
            with pytest.raises(ValueError):a.acknowledge_consumed(b,decision_sha256='wrong')
            a.acknowledge_consumed(b,decision_sha256=RECEIPT if b==5 else None)
        assert a.phase=='DONE'
        with pytest.raises(ValueError):a.next_context()
    assert a.phase=='CLOSED' and not list(tmp_path.glob('r3b-loader-*'))


@pytest.mark.parametrize('mutation',['duplicate','unlinked','fractional','duration_overflow','verdict','mixed_zone','duplicate_build','missing_build','time','project','order','tie_order','partition'])
def test_invalid_inputs(tmp_path,mutation):
    r,p,_=fixture(tmp_path,mutation=mutation)
    with pytest.raises((ValueError,sqlite3.IntegrityError)):
        with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path): pass
    assert not list(tmp_path.glob('r3b-loader-*'))


def test_pin_tamper(tmp_path):
    r,p,raw=fixture(tmp_path)
    with (raw/'exe.csv').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='fingerprint'):
        with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path): pass


def test_staging_only(tmp_path):
    r,p,_=fixture(tmp_path)
    with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path) as a:
        a.next_context()
        with pytest.raises(ValueError,match='staging-only'):a.reveal(1)


def test_mutation_isolated_until_reveal(tmp_path):
    r,p,raw=fixture(tmp_path/'a')
    r2,p2,raw2=fixture(tmp_path/'b')
    f=raw2/'exe.csv'; data=list(csv.reader(f.open()));data[1][-1]='99999';data[1][-2]='1';write(f,data[0],data[1:]);p2['exe.csv']=fingerprint(f)
    with RawProjectLoader(tmp_path/'a',r,p,staging_only=False) as a,RawProjectLoader(tmp_path/'b',r2,p2,staging_only=False) as b:
        for i in range(1,6):
            pd.testing.assert_frame_equal(a.next_context(),b.next_context())
            if i==5:
                a.mark_fixed(i,RECEIPT);b.mark_fixed(i,RECEIPT)
            x,y=a.reveal(i),b.reveal(i)
            if i<5:pd.testing.assert_frame_equal(x,y)
            else:assert not x.equals(y)
            a.acknowledge_consumed(i,decision_sha256=RECEIPT if i==5 else None);b.acknowledge_consumed(i,decision_sha256=RECEIPT if i==5 else None)


def test_cleanup_and_change_detection(tmp_path):
    r,p,raw=fixture(tmp_path)
    with pytest.raises(ValueError,match='changed while open'):
        with RawProjectLoader(tmp_path,r,p,scratch_root=tmp_path):
            with (raw/'exe.csv').open('a') as f:f.write('\n')
    assert not list(tmp_path.glob('r3b-loader-*'))
