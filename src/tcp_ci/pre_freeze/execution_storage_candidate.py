"""Locked pre-freeze infrastructure. Generated fixtures only; no CORE entrypoint.
Private SQLite pickle records are produced and consumed by this process only.
Resource checks are sampled/cooperative, not a hard OS memory limit.
"""
import hashlib
import json
import os
import pickle
import resource
import shutil
import sqlite3
import sys
from pathlib import Path
from time import time_ns

import numpy as np
import pandas as pd
from src.tcp_ci.pre_freeze.durable_project_candidate import encoded, sync_dir, write_bytes, ProjectWriter, verify_complete, table_read, sha
from src.tcp_ci import walk_forward_pre_freeze_v1 as v1

FIXTURES = frozenset(('datasets/synthetic@fixture', 'datasets/synthetic@fixture2'))
GIB = 1024**3
COLUMNS = tuple(v1.KEY + list(v1.F1_ONLY_FEATURES) + ['failed'])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rss_highwater():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n if sys.platform == 'darwin' else n * 1024)


class ResourceBudget:
    """Byte ceilings checked at phase boundaries, not allocator guarantees."""
    def __init__(self, work, *, rss_limit=8*GIB, scratch_limit=32*GIB, reserve=20*GIB):
        self.work = Path(work).resolve(strict=True)
        require(self.work.is_dir() and all(type(x) is int and x > 0 for x in (rss_limit,scratch_limit,reserve)), 'invalid resource budget')
        self.rss_limit, self.scratch_limit, self.reserve = rss_limit,scratch_limit,reserve
        self.max_sampled_bytes = 0
        self.max_rss = 0

    def check(self, stage, *extra):
        paths = set()
        for root in (self.work, *(Path(p).resolve() for p in extra)):
            if root.is_file():
                paths.add(root)
            elif root.is_dir():
                paths.update(p.resolve() for p in root.rglob('*') if p.is_file() and not p.is_symlink())
        size = sum(p.stat().st_size for p in paths)
        self.max_sampled_bytes = max(self.max_sampled_bytes,size)
        self.max_rss = max(self.max_rss,rss_highwater())
        require(self.max_rss <= self.rss_limit, 'RSS high-water stop: '+stage)
        require(size <= self.scratch_limit, 'scratch byte stop: '+stage)
        for root in (self.work, *(Path(p).resolve().parent for p in extra)):
            require(shutil.disk_usage(root).free >= self.reserve, 'disk reserve stop: '+stage)


class PrefixStore:
    """One build/blob, strict chronological append; one full prefix on demand.
    Preallocate each column, copy one decoded block at a time. No retained frame
    list or concat of all blocks. Fit/preprocessing still need full-prefix RAM.
    """
    def __init__(self, path, pid):
        require(pid in FIXTURES, 'generated fixture only')
        self.path = Path(path)
        require(not self.path.exists(), 'history path already exists')
        self.pid = pid
        self.db = sqlite3.connect(str(self.path))
        self.db.execute('CREATE TABLE history (idx INTEGER PRIMARY KEY, n INTEGER NOT NULL, digest TEXT NOT NULL, payload BLOB NOT NULL)')
        self.last = self.count = 0
        self.dtypes = None
        self.closed = False
        self.db.commit()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def close(self):
        if not self.closed:
            self.db.close(); self.closed = True

    def append(self, frame):
        require(not self.closed and isinstance(frame,pd.DataFrame) and tuple(frame.columns)==COLUMNS and len(frame)>0, 'invalid prefix schema')
        require(set(frame.project_id)=={self.pid} and pd.api.types.is_integer_dtype(frame.build_index) and set(frame.build_index)=={self.last+1}, 'nonchronological prefix append')
        require(frame.build_id.nunique()==1 and all(isinstance(t,str) for k in ('project_id','build_id','test_id') for t in frame[k]) and frame.test_id.is_unique and frame.failed.isin([0,1]).all(), 'invalid prefix identity/label')
        types=tuple(frame.dtypes)
        require(all(isinstance(d,np.dtype) and d.kind in 'Oifu' for d in types), 'unsupported prefix dtype')
        require(self.dtypes is None or types==self.dtypes, 'prefix dtype drift')
        blob=pickle.dumps(frame.reset_index(drop=True),protocol=4)
        with self.db:
            self.db.execute('INSERT INTO history VALUES (?,?,?,?)',(self.last+1,len(frame),hashlib.sha256(blob).hexdigest(),blob))
        self.dtypes=types; self.last+=1; self.count+=len(frame)

    def materialize(self, cutoff):
        require(not self.closed and type(cutoff) is int and cutoff==self.last and self.last>0, 'prefix cutoff must equal last revealed build')
        arrays={k:np.empty(self.count,dtype=d) for k,d in zip(COLUMNS,self.dtypes)}
        position=0; expected=1
        for idx,n,digest,blob in self.db.execute('SELECT idx,n,digest,payload FROM history ORDER BY idx'):
            require(idx==expected and n>0 and position+n<=self.count and hashlib.sha256(blob).hexdigest()==digest, 'prefix integrity')
            f=pickle.loads(blob)
            require(tuple(f.columns)==COLUMNS and tuple(f.dtypes)==self.dtypes and len(f)==n and set(f.build_index)=={idx} and set(f.project_id)=={self.pid}, 'prefix block identity')
            for k in COLUMNS: arrays[k][position:position+n]=f[k].to_numpy(copy=False)
            position+=n;expected+=1
            del f,blob
        require(position==self.count and expected==cutoff+1,'incomplete prefix')
        return pd.DataFrame(arrays,columns=COLUMNS,copy=False)


class AttemptJournal:
    """Exclusive per-run directory outside scratch. Fsync each event before return.
    A killed process leaves STARTED without FINISHED; never fabricate timing.
    Not a checkpoint/resume of a partially completed project.
    """
    def __init__(self, path, pid):
        require(pid in FIXTURES,'generated fixture only')
        self.path=Path(path); self.path.mkdir()
        sync_dir(self.path.parent)
        self.pid=pid; self.seq=0; self.active=None; self.done=False
        self._write('PROJECT_STARTED',{})

    def _write(self, kind, body):
        require(not self.done,'journal terminal')
        event=dict(seq=self.seq,kind=kind,project_id=self.pid,recorded_unix_ns=time_ns(),body=body)
        write_bytes(self.path/('%06d.json'%self.seq),encoded(event))
        sync_dir(self.path);self.seq+=1

    def begin(self,index,model,arm):
        require(self.active is None and model in v1.MODELS and arm in ('initial','h5','h10','h20') and type(index) is int and index>1,'invalid attempt begin')
        self.active=(index,model,arm)
        self._write('ATTEMPT_STARTED',dict(target_build_index=index,model=model,arm=arm,cutoff=index-1))

    def finish(self,event):
        require(self.active==(event['target_build_index'],event['model'],event['arm']) and event['cutoff']==self.active[0]-1,'attempt journal mismatch')
        require(event['attempt_status'] in ('SUCCESS','INSUFFICIENT_CALIBRATION_SUPPORT','FAILED_ABORTED','BASE_FIT_PREREQUISITE_FAILED') and type(event['attempt_elapsed_ns']) is int and event['attempt_elapsed_ns']>=0,'invalid attempt status/time')
        self._write('ATTEMPT_FINISHED',event);self.active=None

    def fixed(self,index,receipt):
        require(self.active is None and type(index) is int and isinstance(receipt,str) and len(receipt)==64 and all(c in '0123456789abcdef' for c in receipt),'invalid fixed receipt')
        self._write('TARGET_FIXED',dict(build_index=index,decision_sha256=receipt))

    def complete(self,manifest,report_path):
        require(self.active is None and len(manifest['tables'])==273,'incomplete project journal')
        self._write('PROJECT_COMPLETE',dict(identity_sha256=manifest['identity_sha256'],manifest_sha256=sha(Path(report_path)/'MANIFEST.json')));self.done=True

    def abort(self,error):
        require(not self.done,'journal terminal')
        self._write('PROJECT_ABORTED',dict(error_type=type(error).__name__,unresolved_attempt=list(self.active) if self.active else None));self.done=True


def verify_run_complete(report_path, identity, journal_path):
    """Both report publication and journal must agree. Never resume an aborted run."""
    report_path=Path(report_path); journal_path=Path(journal_path)
    m=verify_complete(report_path,identity)
    files=sorted(journal_path.iterdir()); require(files and all(p.is_file() and not p.is_symlink() and p.name=='%06d.json'%i for i,p in enumerate(files)),'journal file inventory')
    records=[json.loads(p.read_text()) for p in files]
    require(all(r['seq']==i and r['project_id']==identity['project_id'] for i,r in enumerate(records)),'journal sequence/project identity')
    require(records[0]['kind']=='PROJECT_STARTED' and records[-1]['kind']=='PROJECT_COMPLETE' and records[-1]['body']==dict(identity_sha256=m['identity_sha256'],manifest_sha256=sha(report_path/'MANIFEST.json')),'journal not complete')
    physical=table_read(report_path/'physical.jsonl.gz',m['tables']['physical.jsonl.gz']).to_dict('records')
    receipts=table_read(report_path/'receipts.jsonl.gz',m['tables']['receipts.jsonl.gz']).to_dict('records')
    keys=('target_build_index','model','arm','cutoff'); status_keys=keys+('attempt_status','attempt_elapsed_ns')
    expected=[]
    for target in receipts:
        index=target['build_index']
        for e in physical:
            if e['target_build_index']==index:
                expected.append(('ATTEMPT_STARTED',{k:e[k] for k in keys}))
                expected.append(('ATTEMPT_FINISHED',{k:e[k] for k in status_keys}))
        expected.append(('TARGET_FIXED',target))
    require([(r['kind'],r['body']) for r in records[1:-1]]==expected,'journal/report timing or receipt mismatch')
    return m


def run_fixture(loader, identity, output, work, journal_path, *, budget=None, grouped_rf=False):
    """Only existing generated fixture IDs. Never unlock real loader/runner.
    Production host sizing, snapshot/spool memory and real execution remain pending.
    """
    from src.tcp_ci.pre_freeze.loader_cursor_candidate import _run_generated_fixture
    require(loader.project_id in FIXTURES and identity['project_id']==loader.project_id and identity['execution_authorized'] is False and identity['scope']=='GENERATED_FIXTURE_ONLY','fixture execution lock')
    require(type(grouped_rf) is bool and (grouped_rf ==
            (identity['environment'].get('rf_mode') == 'grouped_ordinal_v1')), 'RF evidence identity')
    work=Path(work).resolve(strict=True); output=Path(output); journal_path=Path(journal_path)
    require(output.resolve()!=work and work not in output.resolve().parents and work not in journal_path.resolve().parents,'durable evidence must be outside scratch')
    budget=budget or ResourceBudget(work)
    require(budget.work==work,'resource budget root mismatch')
    require(loader._tmp is not None,'loader scratch missing')
    loader_work=Path(loader._tmp.name)
    j=AttemptJournal(journal_path,loader.project_id)
    try:
        budget.check('before_project',loader_work,output,j.path)
        with PrefixStore(work/'training.sqlite',loader.project_id) as store, ProjectWriter(output,identity) as writer:
            def check(stage,spool):
                budget.check(stage,spool.parent,loader_work,writer.tmp,j.path)
            rf_io = dict(rf_save_ns=0, rf_load_ns=0, rf_saves=0, rf_loads=0)
            fits,physical,logical,receipts=_run_generated_fixture(loader,report_sink=writer.sink,evidence_v2=True,attempt_sink=j.finish,attempt_start=j.begin,on_fixed=j.fixed,history_store=store,resource_check=check,spool_root=work,rf_io=rf_io,stream_h2=True,grouped_rf=grouped_rf)
            manifest=writer.finish(physical,logical,receipts)
            require(verify_complete(writer.final,identity)==manifest,'publication verification mismatch')
            budget.check('after_report',loader_work,writer.final,j.path)
        j.complete(manifest,writer.final)
        require(verify_run_complete(writer.final,identity,j.path)==manifest,'joint completion mismatch')
        return manifest,writer.final,dict(history_rows=store.count,history_builds=store.last,history_db_bytes=store.path.stat().st_size,fit_attempts=len(fits),receipts=len(receipts),sampled_rss_highwater_bytes=budget.max_rss,sampled_storage_bytes=budget.max_sampled_bytes,**rf_io)
    except BaseException as exc:
        if not j.done: j.abort(exc)
        raise


def run_core(*args,**kwargs):
    raise PermissionError('CORE execution_authorized=false; no real execution entrypoint')


def verify_archived_fixture(path, identity):
    """Only the immutable standalone C1 archive predates execution journals."""
    manifest = verify_complete(path, identity)
    require(sha(Path(path)/'MANIFEST.json') ==
            '9dfe1850ed53c780c914b4bb6fb5b7503294b0d751fa2ffa87accbb253f75583',
            'not the standalone fixture')
    return manifest
