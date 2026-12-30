"""Fixture-only durable reporting adapter; no production execution authority.
Atomic project publication for a single cooperating writer on local filesystem.
"""
import gzip, hashlib, json, math, os, shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.tcp_ci.pre_freeze.h2_groups_candidate import H2Groups

TABLES=('rq1','bins','rq2','status','h2_build','h2_project','random_project','rq2_summary','rq3','rq3_blocks')
MODELS=('logistic_regression','random_forest','xgboost')
VARIANTS=('uncalibrated','platt','isotonic')
ARMS=('static','h5','h10','h20')
RHOS=(.90,.95,.99)
KEYS=tuple(sorted((m,v,r) for m in MODELS for v in VARIANTS for r in RHOS))
FIXTURE_IDS={'datasets/synthetic@fixture','datasets/synthetic@fixture2'}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def encoded(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8')
def digest(v):return hashlib.sha256(encoded(v)).hexdigest()
def cell(v):
    if isinstance(v,np.generic):v=v.item()
    if v is None or v is pd.NA or v is pd.NaT:return None
    if isinstance(v,float):
        if math.isnan(v):return None
        require(math.isfinite(v),'infinite table value');return v
    if isinstance(v,(str,bool,int)):return v
    raise ValueError('unsupported table scalar: '+type(v).__name__)
def sync_dir(path):
    fd=os.open(str(path),os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def write_bytes(path,b):
    with path.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
def table_write(path,frame):
    return _write_frames(path, (frame,))


def _write_frames(path, frames, project=None):
    schema = None
    count = 0
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as out:
            for frame in frames:
                require(isinstance(frame,pd.DataFrame) and frame.columns.is_unique and
                        all(isinstance(c,str) for c in frame.columns),'bad table schema')
                if project is not None:
                    require(set(frame.project)=={project},'foreign report project')
                current = (list(frame.columns), [str(d) for d in frame.dtypes])
                require(schema is None or current == schema, 'report group schema drift')
                schema = current
                for row in frame.itertuples(index=False,name=None):
                    out.write(encoded([cell(v) for v in row])+b'\n')
                count += len(frame)
            require(schema is not None, 'missing report groups')
        raw.flush();os.fsync(raw.fileno())
    return dict(columns=schema[0],dtypes=schema[1],rows=count,sha256=sha(path),bytes=path.stat().st_size)
def verified_rows(path,meta):
    require(path.stat().st_size==meta['bytes'] and sha(path)==meta['sha256'],'table fingerprint mismatch')
    count = 0
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            require(isinstance(row,list) and len(row)==len(meta['columns']), 'table row/schema mismatch')
            count += 1
            yield row
    require(count==meta['rows'], 'table row/schema mismatch')


def table_read(path,meta):
    rows = list(verified_rows(path,meta))
    # Consumers get explicit JSON scalar values; null is missing, dtype metadata retained.
    return pd.DataFrame(rows,columns=meta['columns'],dtype=object)
def stratum_name(key):return f'{key[0]}__{key[1]}__rho{int(round(key[2]*100)):02d}'
def validate_identity(identity):
    require(identity.get('scope')=='GENERATED_FIXTURE_ONLY' and identity.get('execution_authorized') is False and identity.get('project_id') in FIXTURE_IDS,'fixture-only identity required')
    require(identity.get('method_freeze')=='NOT_APPROVED','method lock')
    schedule=identity.get('schedule');require(isinstance(schedule,list) and schedule and schedule==sorted(set(schedule)) and all(type(i) is int and i>0 for i in schedule),'bad schedule')
    for k in ('candidate_sha256','baseline_sha256','witness_sha256','config_sha256','writer_sha256','fixture_inputs_sha256'):
        v=identity.get(k);require(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v),'missing identity '+k)
    require(isinstance(identity.get('environment'),dict) and identity['environment'],'environment missing')
    return digest(identity)
def verify_complete(path,identity):
    path=Path(path); ident=validate_identity(identity)
    require(path.is_dir() and not path.is_symlink(),'project missing')
    manifest=json.loads((path/'MANIFEST.json').read_text()); marker=json.loads((path/'COMPLETE.json').read_text())
    require(marker=={'manifest_sha256':sha(path/'MANIFEST.json'),'identity_sha256':ident},'completion mismatch')
    require(manifest['identity']==identity and manifest['identity_sha256']==ident,'resume identity mismatch')
    names={stratum_name(k)+'__'+n+'.jsonl.gz' for k in KEYS for n in TABLES}|{'physical.jsonl.gz','logical.jsonl.gz','receipts.jsonl.gz'}
    require(set(manifest['tables'])==names,'incomplete table inventory')
    require({p.name for p in path.iterdir()}==names|{'MANIFEST.json','COMPLETE.json'},'unexpected file inventory')
    for n,m in manifest['tables'].items():
        p=path/n;require(p.is_file() and not p.is_symlink() and p.stat().st_size==m['bytes'] and sha(p)==m['sha256'],'payload fingerprint mismatch '+n)
    return manifest
class ProjectWriter:
    def __init__(self,root,identity):
        self.identity=json.loads(encoded(identity)); self.ident=validate_identity(self.identity)
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.final=self.root/self.ident;self.lock=self.root/(self.ident+'.lock');self.tmp=None;self.meta={};self.seen=set();self.done=False
    def __enter__(self):
        self.lock.mkdir() # fail closed on concurrent or stale lock; never auto-delete stale state
        try:
            require(not self.final.exists(),'completed project exists; verify, do not overwrite')
            self.tmp=Path(tempfile.mkdtemp(prefix=self.ident+'.partial-',dir=self.root));return self
        except BaseException:self.lock.rmdir();raise
    def __exit__(self,*args):
        try:
            if self.tmp is not None and self.tmp.exists():shutil.rmtree(self.tmp)
        finally:self.lock.rmdir()
    def _write(self,n,frame):
        require(self.tmp is not None and not self.done and n not in self.meta,'writer not writable or duplicate table')
        self.meta[n]=table_write(self.tmp/n,frame)
    def sink(self,key,tables):
        key=tuple(key);require(key in KEYS and key not in self.seen and set(tables)==set(TABLES),'invalid or duplicate stratum')
        s=tables['status']; pid=self.identity['project_id'];schedule=self.identity['schedule']
        require(set(s.project)=={pid} and set(s.model)=={key[0]} and set(s.probability)=={key[1]} and set(s.rho)=={key[2]},'status stratum identity mismatch')
        require(len(s)==4*len(schedule) and set(zip(s.arm,s.build_index))=={(a,i) for a in ARMS for i in schedule},'incomplete status schedule')
        require(s.status.isin(['computed','INSUFFICIENT_CALIBRATION_SUPPORT']).all(),'unknown status')
        for n in TABLES:
            frame=tables[n]
            if n == 'h2_build' and isinstance(frame, H2Groups):
                name = stratum_name(key)+'__h2_build.jsonl.gz'
                require(self.tmp is not None and not self.done and name not in self.meta,
                        'writer not writable or duplicate table')
                self.meta[name] = _write_frames(self.tmp/name, frame.frames(ARMS), pid)
                continue
            if not frame.empty and 'project' in frame:require(set(frame.project)=={pid},'foreign report project')
            self._write(stratum_name(key)+'__'+n+'.jsonl.gz',frame)
        self.seen.add(key)
    def finish(self,physical,logical,receipts):
        require(self.seen==set(KEYS),'incomplete reporting strata');schedule=self.identity['schedule']
        require(list(receipts)==schedule and all(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v) for v in receipts.values()),'incomplete receipts')
        expected={(m,'initial',schedule[0]) for m in MODELS}|{(m,a,i) for m in MODELS for a,h in [('h5',5),('h10',10),('h20',20)] for j,i in enumerate(schedule) if j>0 and j%h==0}
        require(len(physical)==len(expected) and set(zip(physical.model,physical.arm,physical.target_build_index))==expected,'physical timing schedule mismatch')
        require(len(logical)==12 and set(zip(logical.model,logical.arm))=={(m,a) for m in MODELS for a in ARMS},'logical timing identity mismatch')
        self._write('physical.jsonl.gz',physical);self._write('logical.jsonl.gz',logical);self._write('receipts.jsonl.gz',pd.DataFrame({'build_index':list(receipts),'decision_sha256':list(receipts.values())}))
        manifest=dict(version='fixture-report-v1',identity=self.identity,identity_sha256=self.ident,tables=self.meta)
        write_bytes(self.tmp/'MANIFEST.json',encoded(manifest));write_bytes(self.tmp/'COMPLETE.json',encoded({'manifest_sha256':sha(self.tmp/'MANIFEST.json'),'identity_sha256':self.ident}))
        verify_complete(self.tmp,self.identity);sync_dir(self.tmp)
        require(not self.final.exists(),'output appeared during writing');os.rename(self.tmp,self.final);self.done=True;sync_dir(self.root)
        return verify_complete(self.final,self.identity)
