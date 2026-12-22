"""PRE-FREEZE loader candidate. No fitting, selection or CORE entry point.
Private scratch index is a cooperative API boundary, not a sandbox/security boundary.
"""
import csv
import hashlib
import math
import re
import resource
import shutil
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

KEY = ['project_id', 'build_id', 'build_index', 'test_id']
CTX = KEY + ['build_started_at']
ORACLE = KEY + ['failed', 'execution_time_ms']
NAIVE = frozenset(('datasets/facebook@buck', 'datasets/Graylog2@graylog2-server', 'datasets/SonarSource@sonarqube'))
csv.field_size_limit(16*1024**2)
BATCH = 20000
BUILD_CAP = 500000
DB_CAP = 2 * 1024**3
RSS_CAP = 4 * 1024**3
RESERVE = 1024**3


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def statkey(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def fingerprint(path):
    require(path.is_file() and not path.is_symlink(), 'missing or symlink input')
    before = statkey(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    require(before == statkey(path), 'input changed during hash')
    return {'size_bytes': before[2], 'sha256': h.hexdigest()}


def rows(path, cols):
    with path.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        require(r.fieldnames is not None and len(r.fieldnames) == len(set(r.fieldnames)) and set(cols) <= set(r.fieldnames), 'CSV schema: '+path.name)
        for line in r:
            require(None not in line and all(line[c] is not None for c in cols), 'malformed CSV: '+path.name)
            yield line


def ident(s):
    v = s.strip()
    require(v and v not in ('NA','NaN','nan','NULL','null'), 'invalid identifier')
    return v


def integer(s):
    s = s.strip()
    require(len(s) <= 64 and re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', s) is not None, 'invalid integral token')
    if s.isascii() and s.isdecimal():
        v = int(s); require(v <= 2**63-1, 'invalid integral value'); return v
    x = Decimal(s)
    require(x.is_finite() and 0 <= x <= 2**63-1 and x == x.to_integral_value(), 'invalid integral value')
    return int(x)


def stamp(s, naive):
    t = pd.Timestamp(s)
    require(not pd.isna(t) and (t.tzinfo is None) == naive, 'timestamp awareness mismatch')
    return t if naive else t.tz_convert('UTC')


def rss_bytes():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return n if sys.platform == 'darwin' else n*1024


def guard(work):
    require(rss_bytes() <= RSS_CAP, 'RSS high-water guard')
    require(shutil.disk_usage(work).free >= RESERVE, 'disk reserve guard')


class RawProjectLoader:
    """One project, one chronological cursor; no direct public oracle query.

    Context, development reveal, fix evaluation decisions, reveal evaluation,
    acknowledge consumed/scored, then next. Caller attests fix/score; this class
    cannot prove all choices were made or correctly scored. No real runner yet.
    The derived UTC representation is read, not imputed into raw timestamps.
    """
    def __init__(self, root, record, raw_pins, *, scratch_root=None, staging_only=True):
        self.root = Path(root).resolve()
        self.project_id = record['project_id']
        require(re.fullmatch(r'datasets/[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', self.project_id) is not None, 'invalid project identity')
        self.total = record['total_builds']; self.development = record['development_builds']
        require(type(self.total) is int and type(self.development) is int and 0 < self.development < self.total <= 500000 and self.development == math.floor(.8*self.total), 'invalid outer partition')
        self.record = record
        raw = self.root/'data/raw/tcp_ci/main_dataset'/self.project_id
        split = self.root/'data/processed/tcp_ci/core_split'/self.project_id.replace('/','__').replace('@','__')
        self._paths = [raw/'builds.csv',raw/'exe.csv',split/'train.csv',split/'test.csv']
        self._pins = [raw_pins['builds.csv'],raw_pins['exe.csv'],record['source_fingerprints']['train.csv'],record['source_fingerprints']['test.csv']]
        require(type(staging_only) is bool, 'invalid staging mode')
        require(staging_only or self.project_id in ('datasets/synthetic@fixture','datasets/synthetic@fixture2'), 'real oracle execution locked')
        self._staging_only = staging_only
        self._scratch_root = scratch_root
        self._tmp = None; self._db = None; self._phase = 'NEW'; self._i = 0
        self._clock = {}; self._ids = {}; self._counts = {}; self._receipt = None
        self._expected = None; self._stats = None

    def __enter__(self):
        require(self._phase == 'NEW', 'loader cannot be reused')
        try:
            for p in self._paths:
                require(p.resolve() == p and self.root in p.parents, 'unsafe input path')
            self._before = [statkey(p) for p in self._paths]
            for p,h in zip(self._paths,self._pins):
                require(fingerprint(p)==h,'input fingerprint mismatch: '+p.name)
            self._tmp = TemporaryDirectory(prefix='r3b-loader-', dir=self._scratch_root)
            work = Path(self._tmp.name); guard(work)
            self._db = sqlite3.connect(str(work/'raw.sqlite'))
            self._db.execute('PRAGMA journal_mode=OFF'); self._db.execute('PRAGMA synchronous=OFF')
            self._db.execute('PRAGMA temp_store=FILE'); self._db.execute('PRAGMA cache_size=-32768')
            page = self._db.execute('PRAGMA page_size').fetchone()[0]
            self._db.execute('PRAGMA max_page_count='+str(DB_CAP//page))
            self._stage(work)
            self._phase = 'READY'
            return self
        except BaseException:
            self.close(); raise

    def _stage(self, work):
        naive = self.project_id in NAIVE
        raw = []
        for r in rows(self._paths[0], ('id','started_at')):
            raw.append((ident(r['id']),stamp(r['started_at'],naive)))
            require(len(raw)<=self.total,'unexpected build count')
        require(len(raw)==self.total and len({b for b,t in raw})==self.total,'duplicate/missing raw build')
        # Same ordering as the accepted C3-B audit; verify against pinned derived identities below.
        f = pd.DataFrame(raw,columns=['id','clock']); num=pd.to_numeric(f.id,errors='coerce')
        f['tie']=num if num.notna().all() else f.id
        ordered=f.sort_values(['clock','tie'],kind='stable').index.tolist()
        byid={raw[k][0]:i for i,k in enumerate(ordered,1)}
        self._ids={i:raw[k][0] for i,k in enumerate(ordered,1)}
        raw_clock={i:raw[k][1] for i,k in enumerate(ordered,1)}
        self._db.execute('CREATE TABLE raw (b INTEGER NOT NULL,t TEXT NOT NULL,y INTEGER NOT NULL,d INTEGER NOT NULL,PRIMARY KEY(b,t)) WITHOUT ROWID')
        batch=[]; n=0
        for r in rows(self._paths[1],('build','test','job','verdict','duration')):
            b=ident(r['build']); require(b in byid,'unlinked raw build')
            ident(r['job']); y=integer(r['verdict']); d=integer(r['duration'])
            require(y in (0,1,2,3) and d<=2**53-1,'invalid verdict or duration domain')
            batch.append((byid[b],ident(r['test']),int(y!=0),d)); n+=1
            if len(batch)==BATCH:
                self._db.executemany('INSERT INTO raw VALUES(?,?,?,?)',batch); self._db.commit(); batch.clear(); guard(work)
        if batch:
            self._db.executemany('INSERT INTO raw VALUES(?,?,?,?)',batch); self._db.commit()
        self._counts=dict(self._db.execute('SELECT b,COUNT(*) FROM raw GROUP BY b'))
        require(set(self._counts)==set(self._ids) and max(self._counts.values())<=BUILD_CAP,'missing build or per-build guard')
        require(n==self.record['development_rows']+self.record['evaluation_rows_identity_only'],'raw row count mismatch')
        # Derived files are lineage-pinned. Read identity/time only (no F1/labels/durations).
        cols=['project_id','build_id','build_index','build_started_at']
        seen={}; last=0
        for path,lo,hi,want in ((self._paths[2],1,self.development,self.record['development_rows']), (self._paths[3],self.development+1,self.total,self.record['evaluation_rows_identity_only'])):
            count=0
            for chunk in pd.read_csv(path,usecols=cols,dtype=str,keep_default_na=False,chunksize=100000):
                require(chunk.project_id.eq(self.project_id).all(),'derived project mismatch')
                for (bid,ix,ts),size in chunk.groupby(['build_id','build_index','build_started_at'],sort=False,dropna=False).size().items():
                    b=integer(ix); require(lo<=b<=hi and b in self._ids and self._ids[b]==bid,'derived build identity mismatch')
                    require(b==last or b==last+1,'derived chronology mismatch')
                    # Grouping by key preserves first occurrence, so separately check row order below.
                    t=stamp(ts,False); check=t.tz_localize(None) if naive else t
                    require(check==raw_clock[b] and (b not in self._clock or self._clock[b]==t),'derived timestamp representation mismatch')
                    self._clock[b]=t; seen[b]=seen.get(b,0)+int(size); last=b
                seq=pd.to_numeric(chunk.build_index,errors='raise')
                require(seq.is_monotonic_increasing,'derived row chronology mismatch')
                count+=len(chunk); guard(work)
            require(count==want and last==hi,'derived partition mismatch')
        require(seen==self._counts,'raw/derived build counts mismatch')
        require(self._before==[statkey(p) for p in self._paths],'input changed during stage')
        guard(work)
        self._stats=dict(project_id=self.project_id,builds=self.total,development_builds=self.development,evaluation_builds=self.total-self.development,rows=n,development_rows=sum(v for b,v in self._counts.items() if b<=self.development),evaluation_rows=sum(v for b,v in self._counts.items() if b>self.development),max_rows_per_build=max(self._counts.values()),sqlite_bytes=(work/'raw.sqlite').stat().st_size,timezone='CONDITIONAL_UTC_UNRESOLVED' if naive else 'EXPLICIT_OFFSET_PRESENT',input_sha256='PASS',actual_ci_availability='NOT_VERIFIED')
        require(self._stats['development_rows']==self.record['development_rows'] and self._stats['evaluation_rows']==self.record['evaluation_rows_identity_only'],'partition count mismatch')

    @property
    def phase(self): return self._phase

    def staging_summary(self):
        require(self._stats is not None and self._phase!='CLOSED','not staged')
        return dict(self._stats)

    def next_context(self):
        require(self._phase=='READY' and self._i<self.total,'not ready or schedule exhausted')
        self._i+=1; b=self._i
        keys=tuple(t for (t,) in self._db.execute('SELECT t FROM raw WHERE b=? ORDER BY t',(b,)))
        require(len(keys)==self._counts[b],'candidate count mismatch')
        self._expected=keys; self._phase='CONTEXT'
        return pd.DataFrame([(self.project_id,self._ids[b],b,t,self._clock[b]) for t in keys],columns=CTX)

    def mark_fixed(self, build_index, decision_sha256):
        require(self._phase=='CONTEXT' and self._i>self.development and type(build_index) is int and build_index==self._i,'invalid evaluation freeze')
        require(isinstance(decision_sha256,str) and re.fullmatch('[0-9a-f]{64}',decision_sha256) is not None,'invalid decision receipt')
        self._receipt=decision_sha256; self._phase='FIXED'

    def reveal(self, build_index):
        require(not self._staging_only,'staging-only oracle reveal disabled')
        require(type(build_index) is int and build_index==self._i,'wrong oracle index')
        require((self._phase=='CONTEXT' and self._i<=self.development) or (self._phase=='FIXED' and self._i>self.development),'oracle reveal denied')
        b=self._i
        data=list(self._db.execute('SELECT t,y,d FROM raw WHERE b=? ORDER BY t',(b,)))
        require(tuple(t for t,y,d in data)==self._expected,'context/oracle bijection mismatch')
        self._phase='REVEALED'
        return pd.DataFrame([(self.project_id,self._ids[b],b,t,y,d) for t,y,d in data],columns=ORACLE)

    def acknowledge_consumed(self, build_index, *, decision_sha256=None):
        require(self._phase=='REVEALED' and type(build_index) is int and build_index==self._i,'invalid score/update acknowledgement')
        require(decision_sha256==self._receipt,'decision receipt mismatch')
        self._receipt=None; self._expected=None
        self._phase='DONE' if self._i==self.total else 'READY'

    def close(self):
        try:
            if self._db is not None: self._db.close()
        finally:
            self._db=None
            if self._tmp is not None: self._tmp.cleanup()
            self._phase='CLOSED'

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                require(self._before==[statkey(p) for p in self._paths],'input changed while open')
        finally:
            self.close()
