import json,sys
import pytest
from project_supervisor_candidate import monitor,run_generated,run_core
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader
from test_walk_forward_raw_loader_candidate import fixture,BUCK

def test_real_lock(tmp_path):
    rec,pins,_=fixture(tmp_path,BUCK)
    with pytest.raises(ValueError,match='real oracle execution locked'):RawProjectLoader(tmp_path,rec,pins,staging_only=False)
    with RawProjectLoader(tmp_path,rec,pins) as loader:
        loader.next_context()
        with pytest.raises(ValueError,match='staging-only'):loader.reveal(1)
    with pytest.raises(PermissionError):run_core(execution_authorized=True)

@pytest.mark.parametrize('kind,limit,command,reason',[
 ('rss',dict(rss_limit=1),'import time;time.sleep(10)','RSS_LIMIT'),
 ('timeout',dict(timeout=1),'import time;time.sleep(10)','TIMEOUT'),
 ('storage',dict(storage_limit=1),'import time;time.sleep(10)','STORAGE_LIMIT'),
 ('reserve',dict(reserve=2**62),'import time;time.sleep(10)','DISK_RESERVE'),
 ('exit',{},'import sys;sys.exit(17)','WORKER_EXIT_OR_NO_SAMPLE')])
def test_monitor_stop(tmp_path,kind,limit,command,reason):
    (tmp_path/'existing').write_bytes(b'123');opts=dict(reserve=1,timeout=10,poll=.05);opts.update(limit)
    r=monitor([sys.executable,'-B','-c',command],tmp_path,**opts)
    assert r['reason']==reason and r['exit_code']!=0
    assert (tmp_path/'WORKER.log').is_file()

def test_supervised_full_fixture_and_resume(tmp_path):
    root=tmp_path/'run';state,s=run_generated(root);assert state=='COMPLETED' and s['status']=='COMPLETE'
    assert s['worker']['summary']['history_rows']==800 and s['worker']['summary']['receipts']==40 and s['worker']['summary']['fit_attempts']==36
    assert s['monitor']['samples']>0 and not list((root/'scratch').glob('r6-synthetic-*'))
    before=(root/'WORKER.log').stat().st_mtime_ns
    assert run_generated(root)==('VERIFIED_RESUME',s) and (root/'WORKER.log').stat().st_mtime_ns==before
    files=sorted((root/'journal').glob('*.json'));last=files[-1];saved=last.read_bytes();last.unlink()
    with pytest.raises(ValueError,match='journal not complete'):run_generated(root)
    last.write_bytes(saved)
    path=root/'SUPERVISOR.json';status=json.loads(path.read_text());status['status']='INCOMPLETE';path.write_text(json.dumps(status))
    with pytest.raises(ValueError,match='resume refused'):run_generated(root)
    path.write_text(json.dumps(s));assert run_generated(root)==('VERIFIED_RESUME',s)
    print('R3_D2_ASSEMBLY=PASS; 36 stub attempts / 40 receipts / 273 payloads / monitored child / verified resume',flush=True)

def test_incomplete_directory_not_retried(tmp_path):
    root=tmp_path/'run';root.mkdir()
    with pytest.raises(FileNotFoundError):run_generated(root)
    assert not (root/'WORKER.log').exists()
