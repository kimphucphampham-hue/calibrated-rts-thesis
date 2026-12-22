"""Locked fixture project supervisor. Sampled direct child RSS, workspace bytes,
free disk and timeout. One cooperating parent, POSIX local filesystem only."""
import json,os,platform,signal,subprocess,sys,time,shutil,tempfile
from pathlib import Path
from types import SimpleNamespace
from src.tcp_ci.pre_freeze.durable_project_candidate import encoded,digest,sha,write_bytes,sync_dir
from src.tcp_ci.pre_freeze.execution_storage_candidate import ResourceBudget,run_fixture,verify_run_complete
from src.tcp_ci.pre_freeze.walk_forward_raw_loader_candidate import RawProjectLoader
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
PID='datasets/synthetic@fixture'; SCOPE='GENERATED_STUB_FIXTURE_ONLY'; GIB=1024**3
WITNESS='7d8b9c0c5cd4b76b667d11bbb8a43f74cbc72b49369d50c45c711b22f3074d69'
BASE='60fce79c6f200970ade4c651abb9092f7d14bd1ea48ef00ce5e5997d5b64e7eb'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def persist(path,obj):
    write_bytes(Path(path),encoded(obj));sync_dir(Path(path).parent)
def rss(pid):
    p=subprocess.run(['ps','-o','rss=','-p',str(pid)],capture_output=True,text=True,timeout=5)
    if p.returncode!=0 or not p.stdout.strip():return None
    return int(p.stdout.strip())*1024
def workspace_bytes(root):
    total=0
    for p in root.rglob('*'):
        if p.is_symlink():raise ValueError('unexpected workspace symlink')
        try:
            if p.is_file():total+=p.stat().st_size
        except FileNotFoundError:pass
    return total
def stop_group(child):
    if child.poll() is None:
        try:os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            child.wait(timeout=5)
def monitor(command,root,*,rss_limit=8*GIB,storage_limit=32*GIB,reserve=20*GIB,timeout=180,poll=.20):
    """Internal helper; fixture controller invokes fixed worker command only."""
    require(all(type(v) is int and v>0 for v in (rss_limit,storage_limit,reserve,timeout)) and .01<=poll<=1,'invalid limits')
    root=Path(root).resolve(strict=True);started=time.monotonic();peak_rss=peak_bytes=samples=0;reason=None
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(REPO),str(ROOT))),PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with (root/'WORKER.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while child.poll() is None:
                if time.monotonic()-started>=timeout:reason='TIMEOUT';break
                current=rss(child.pid)
                if current is None:
                    # ps may lose a process just as it exits. Do not mislabel a normal exit.
                    try:child.wait(timeout=.2)
                    except subprocess.TimeoutExpired:reason='RSS_SAMPLE_UNAVAILABLE'
                    break
                samples+=1;peak_rss=max(peak_rss,current)
                size=workspace_bytes(root);peak_bytes=max(peak_bytes,size)
                if current>rss_limit:reason='RSS_LIMIT';break
                if size>storage_limit:reason='STORAGE_LIMIT';break
                if shutil.disk_usage(root).free<reserve:reason='DISK_RESERVE';break
                time.sleep(poll)
            if reason:stop_group(child)
            rc=child.wait(timeout=5)
        except BaseException:
            stop_group(child);raise
        finally:log.flush();os.fsync(log.fileno())
    peak_bytes=max(peak_bytes,workspace_bytes(root))
    if reason is None and peak_bytes>storage_limit:reason='STORAGE_LIMIT'
    if reason is None and shutil.disk_usage(root).free<reserve:reason='DISK_RESERVE'
    return dict(reason=reason or ('EXIT_OK' if rc==0 and samples else 'WORKER_EXIT_OR_NO_SAMPLE'),exit_code=rc,samples=samples,sampled_child_peak_rss_bytes=peak_rss,sampled_workspace_bytes=peak_bytes,elapsed_seconds=time.monotonic()-started)
def source_identity():
    # Every copied production/config file plus worker/candidate/test helpers.
    paths=['configs/calibration_v1.yaml', 'configs/core_features_v1.yaml', 'configs/core_history_features_v1.yaml', 'configs/core_project_screening_v1.yaml', 'configs/core_projects_v1.yaml', 'configs/core_rq1_v1.yaml', 'configs/core_temporal_split_v1.yaml', 'configs/rq1_models_v1.yaml', 'configs/rq1_v1.yaml', 'configs/walk_forward_pre_freeze_v1.yaml', 'configs/wp7_5_r3_method_candidate.yaml', 'docs/protocol_amendments.md', 'docs/protocol_v1.md', 'docs/rq2_m2_decision_register.md', 'docs/rq2_method_contract_v1.md', 'docs/wp7_5_r3_protocol_method_addendum_candidate.md', 'src/tcp_ci/build_history_features.py', 'src/tcp_ci/calibration_split.py', 'src/tcp_ci/core_rq1_runner.py', 'src/tcp_ci/model_runner.py', 'src/tcp_ci/pre_freeze/__init__.py', 'src/tcp_ci/pre_freeze/durable_project_candidate.py', 'src/tcp_ci/pre_freeze/execution_storage_candidate.py', 'src/tcp_ci/pre_freeze/final_report_evidence_candidate.py', 'src/tcp_ci/pre_freeze/loader_cursor_candidate.py', 'src/tcp_ci/pre_freeze/report_sap_adapter_candidate.py', 'src/tcp_ci/pre_freeze/report_sap_adapter_v2_candidate.py', 'src/tcp_ci/pre_freeze/sap_candidate.py', 'src/tcp_ci/pre_freeze/walk_forward_raw_loader_candidate.py', 'src/tcp_ci/probability_calibration.py', 'src/tcp_ci/probability_metrics.py', 'src/tcp_ci/rq1_evaluator.py', 'src/tcp_ci/rq1_fitted_snapshot_prototype.py', 'src/tcp_ci/rq1_pipeline.py', 'src/tcp_ci/rq1_preselection_adapter.py', 'src/tcp_ci/rq1_rq2_multibuild_prototype.py', 'src/tcp_ci/rq1_rq2_single_build_bridge.py', 'src/tcp_ci/rq2_baseline_pairing.py', 'src/tcp_ci/rq2_baselines.py', 'src/tcp_ci/rq2_causal_feature_materializer.py', 'src/tcp_ci/rq2_cold_start_orchestrator.py', 'src/tcp_ci/rq2_cold_start_reporting.py', 'src/tcp_ci/rq2_cost_adapter.py', 'src/tcp_ci/rq2_h2_budget_pairing.py', 'src/tcp_ci/rq2_h2_postselection_reporting.py', 'src/tcp_ci/rq2_selector.py', 'src/tcp_ci/rq2_walk_forward_prototype.py', 'src/tcp_ci/walk_forward_causal_state_v1.py', 'src/tcp_ci/walk_forward_incremental_v1.py', 'src/tcp_ci/walk_forward_pre_freeze_v1.py', 'tests/test_f2_temporal_missing_timestamp.py', 'tests/test_rq1_f1_optin_pre_freeze.py', 'tests/test_rq1_fitted_snapshot_prototype.py', 'tests/test_rq1_preselection_adapter.py', 'tests/test_rq1_rq2_h2_budget_integration.py', 'tests/test_rq1_rq2_multibuild_causal.py', 'tests/test_rq1_rq2_multibuild_prototype.py', 'tests/test_rq1_rq2_single_build_bridge.py', 'tests/test_rq1_rq2_snapshot_multibuild_integration.py', 'tests/test_rq2_baseline_pairing.py', 'tests/test_rq2_budget_numeric_boundary.py', 'tests/test_rq2_cold_start_reporting.py', 'tests/test_rq2_cost_adapter.py', 'tests/test_rq2_h2_budget_pairing.py', 'tests/test_rq2_h2_postselection_reporting.py', 'tests/test_rq2_probability_pairing.py', 'tests/test_rq2_reporting_condition_isolation.py', 'tests/test_rq2_selector.py', 'tests/test_rq2_walk_forward_prototype.py', 'tests/test_rq3_f1_periodic_synthetic_pre_freeze.py', 'tests/test_walk_forward_incremental_v1.py', 'tests/test_walk_forward_pre_freeze_v1.py', 'tests/wp7_5_pre_freeze/project_supervisor_candidate.py', 'tests/wp7_5_pre_freeze/test_durable_project_candidate.py', 'tests/wp7_5_pre_freeze/test_execution_storage_candidate.py', 'tests/wp7_5_pre_freeze/test_final_report_evidence_candidate.py', 'tests/wp7_5_pre_freeze/test_loader_cursor_candidate.py', 'tests/wp7_5_pre_freeze/test_project_supervisor_candidate.py', 'tests/wp7_5_pre_freeze/test_sap_candidate.py', 'tests/wp7_5_pre_freeze/test_walk_forward_raw_loader_candidate.py']
    return digest({p:sha(REPO/p) for p in paths})

def identity(rec,pins):
    from importlib.metadata import version
    packages={n:version(n) for n in ('numpy','pandas','scikit-learn','xgboost','PyYAML')}
    return dict(scope='GENERATED_FIXTURE_ONLY',execution_authorized=False,method_freeze='NOT_APPROVED',project_id=PID,schedule=list(range(161,201)),environment={'kind':'stub_model_fixture','python':platform.python_version(),'platform':platform.platform(),'packages':packages},candidate_sha256=source_identity(),baseline_sha256=BASE,witness_sha256=WITNESS,config_sha256=sha(ROOT.parents[1]/'configs/wp7_5_r3_method_candidate.yaml'),writer_sha256=sha(REPO/'src/tcp_ci/pre_freeze/durable_project_candidate.py'),fixture_inputs_sha256=digest({'rec':rec,'pins':pins}))
def worker(root):
    from src.tcp_ci import walk_forward_pre_freeze_v1 as v1,walk_forward_incremental_v1 as inc
    from unittest.mock import patch
    from test_final_report_evidence_candidate import generated
    root=Path(root).resolve(strict=True);job=json.loads((root/'JOB.json').read_text())
    require(job['scope']==SCOPE and job['execution_authorized'] is False and job['identity']['project_id']==PID,'fixture scope locked')
    rec,pins=generated(root/'generated');require(job['identity']==identity(rec,pins),'worker fixture identity mismatch')
    work=root/'scratch';work.mkdir()
    def fake_fit(data,model_name,timing_sink,**kw):
        cutoff=int(data.build_index.max());e=dict(model=model_name,cutoff=cutoff,calibration_status='SUFFICIENT',model_fit_builds=cutoff-20,calibration_builds=20,expanded_by_builds=0,positive_rows=10,negative_rows=70,failing_builds=10,passing_builds=10)
        e.update({k:0 for k in ('snapshot_total_ns','model_fit_ns','calibration_prediction_ns','platt_fit_ns','isotonic_fit_ns','other_snapshot_ns')});timing_sink(e)
        return SimpleNamespace(project_id=PID,feature_columns=v1.F1_ONLY_FEATURES,last_development_build_index=cutoff,calibration_support_sufficient=True)
    def fake_predict(snapshot,pre):
        f=pre[v1.KEY].copy()
        for c in v1.PROBABILITY_COLUMNS.values():f[c]=0.0
        return f
    with patch.object(v1,'fit_rq1_snapshot',fake_fit),patch.object(inc,'predict_from_rq1_snapshot',fake_predict):
        with RawProjectLoader(root/'generated',rec,pins,scratch_root=work,staging_only=False) as loader:
            m,path,summary=run_fixture(loader,job['identity'],root/'reports',work,root/'journal',budget=ResourceBudget(work,reserve=job['reserve']))
    require(len(m['tables'])==273 and summary['receipts']==40 and summary['fit_attempts']==36,'worker output incomplete')
    persist(root/'WORKER_COMPLETE.json',dict(identity_sha256=m['identity_sha256'],manifest_sha256=sha(path/'MANIFEST.json'),summary=summary))
def verify(root,job):
    require(job['scope']==SCOPE and job['execution_authorized'] is False and job['identity']['project_id']==PID and job['identity']['candidate_sha256']==source_identity(),'fixture identity/lock')
    p=root/'reports'/digest(job['identity']);m=verify_run_complete(p,job['identity'],root/'journal');marker=json.loads((root/'WORKER_COMPLETE.json').read_text())
    require(marker['identity_sha256']==m['identity_sha256'] and marker['manifest_sha256']==sha(p/'MANIFEST.json'),'worker completion mismatch')
    return marker
def run_generated(root,*,reserve=1):
    """Fixed generated inputs only. Existing directory verify-only, never retry."""
    from test_final_report_evidence_candidate import generated
    root=Path(root).resolve();require(root.parent.is_dir(),'parent missing')
    with tempfile.TemporaryDirectory(prefix='supervisor-fixture-') as td:
        rec,pins=generated(Path(td));job=dict(scope=SCOPE,execution_authorized=False,identity=identity(rec,pins),reserve=reserve)
    if root.exists():
        require(json.loads((root/'JOB.json').read_text())==job,'resume job mismatch')
        status=json.loads((root/'SUPERVISOR.json').read_text());require(status['status']=='COMPLETE' and status['job_sha256']==digest(job) and status['monitor']['exit_code']==0 and status['monitor']['reason']=='EXIT_OK','resume refused: incomplete run')
        require(status['worker']==verify(root,job),'resume worker marker mismatch');return 'VERIFIED_RESUME',status
    root.mkdir();persist(root/'JOB.json',job)
    try:
        sample=monitor([sys.executable,'-B',str(ROOT/'project_supervisor_candidate.py'),'--fixture-worker',str(root)],root,reserve=reserve)
        require(sample['reason']=='EXIT_OK' and sample['exit_code']==0,'worker stopped: '+sample['reason'])
        marker=verify(root,job);status=dict(status='COMPLETE',job_sha256=digest(job),monitor=sample,worker=marker,scope=SCOPE,execution_authorized=False)
    except BaseException as exc:
        status=dict(status='INCOMPLETE',job_sha256=digest(job),error_type=type(exc).__name__,error=str(exc),monitor=locals().get('sample'),scope=SCOPE,execution_authorized=False)
        persist(root/'SUPERVISOR.json',status);raise
    persist(root/'SUPERVISOR.json',status);return 'COMPLETED',status
def run_core(*args,**kwargs):
    raise PermissionError('CORE execution_authorized=false; formal method/host/eligibility gate pending')
if __name__=='__main__':
    require(len(sys.argv)==3 and sys.argv[1]=='--fixture-worker','only generated fixture worker supported');worker(Path(sys.argv[2]))
