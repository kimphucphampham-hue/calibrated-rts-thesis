"""Pre-freeze fixture-only SAP mechanics. No production inference entry point."""
import hashlib, itertools, math, statistics
from pathlib import Path
import yaml
import numpy as np

SCOPE='GENERATED_FIXTURE_ONLY'
CONFIG_SHA='d29e940837082ece4d3d17d274ef9a1d029fb6cb041c0f32946ea1aab22d46e7'
FAMILIES={'RQ1':6,'RQ2':6,'RQ3':3}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def seed(rq,cid,metric):
    return int.from_bytes(hashlib.sha256(f'20261129|{rq}|{cid}|{metric}'.encode()).digest()[:8],'big')

def registry(path):
    b=Path(path).read_bytes(); require(hashlib.sha256(b).hexdigest()==CONFIG_SHA,'config fingerprint')
    c=yaml.safe_load(b); require(c['execution_authorized'] is False,'execution lock')
    rows=c['reporting']['statistics']['primary_contrasts']; require(len(rows)==15 and len({x['id'] for x in rows})==15,'registry inventory')
    for rq,n in FAMILIES.items():require(sum(x['rq']==rq for x in rows)==n,'family size')
    for x in rows:
        require(len(x['metrics'])==2 and all(x['bootstrap_seeds'][m]==seed(x['rq'],x['id'],m) for m in x['metrics']),'seed mapping')
    return rows

def number(x):
    require(x is None or (type(x) in (int,float) and math.isfinite(x)),'nonfinite/non-numeric metric')
    return x

def signed_rank(d):
    """Exact conditional sign enumeration; doubled average ranks are integers."""
    d=[number(x) for x in d];require(all(x is not None for x in d) and len(d)<=10,'signed-rank domain')
    d=[x for x in d if x!=0]; n=len(d)
    if not n:return dict(p=1.,nonzero_n=0,w_plus=0.,minimum_possible_p=1.)
    order=sorted(range(n),key=lambda i:abs(d[i])); ranks=[0]*n; j=0
    while j<n:
        k=j+1
        while k<n and abs(d[order[k]])==abs(d[order[j]]):k+=1
        for i in order[j:k]:ranks[i]=j+1+k
        j=k
    obs=sum(r for r,x in zip(ranks,d) if x>0)
    tail=sum(sum(r*s for r,s in zip(ranks,bits))>=obs for bits in itertools.product((0,1),repeat=n))
    return dict(p=tail/2**n,nonzero_n=n,w_plus=obs/2,minimum_possible_p=1/2**n)

def holm(p):
    require(all(type(x) in (int,float) and math.isfinite(x) and 0<=x<=1 for x in p),'invalid p')
    out=[None]*len(p); running=0.
    for j,i in enumerate(sorted(range(len(p)),key=lambda i:(p[i],i))):
        running=max(running,min(1.,(len(p)-j)*p[i]));out[i]=running
    return out

def summary(vals):
    if not vals:return None
    q=np.quantile(vals,[.25,.5,.75],method='linear');return dict(median=float(q[1]),q1=float(q[0]),q3=float(q[2]),iqr=float(q[2]-q[0]))

def component(pairs,rq,cid,metric,assumptions_ok):
    # pairs in canonical project order, first/second already oriented higher-is-better
    a=[x[0] for x in pairs];b=[x[1] for x in pairs];d=[x-y for x,y in pairs];n=len(d)
    require(all(math.isfinite(x) for x in d),'difference overflow')
    r=dict(n=n,first=summary(a),second=summary(b),difference=summary(d),bootstrap_ci=None,a12=None,paired_dominance=None,p=1.,nonzero_n=sum(x!=0 for x in d),minimum_possible_p=None,w_plus=None,testable=False)
    if n:
        r['a12']=sum((x>y)+.5*(x==y) for x in a for y in b)/n**2
        r['paired_dominance']=sum((x>0)+.5*(x==0) for x in d)/n
    if n>=8:
        rng=np.random.Generator(np.random.PCG64(seed(rq,cid,metric)))
        samples=np.asarray(d)[rng.integers(0,n,size=(10000,n))]
        r['bootstrap_ci']=[float(x) for x in np.quantile(np.median(samples,axis=1),[.025,.975],method='linear')]
        if assumptions_ok:r.update(signed_rank(d),testable=True)
    return r

def analyze(rows,reg,*,scope,expected_projects,assumptions_ok=False):
    """Rows: one normalized paired project/contrast; missing components explicit.
    Only generated IDs permitted; test p-values are synthetic mechanics, not evidence.
    Gate fields: RQ1 rank differences; RQ2 reference FR; RQ3 FR difference and B.
    """
    require(scope==SCOPE and type(assumptions_ok) is bool,'fixture-only scope')
    lookup={c['id']:c for c in reg}; groups={k:{} for k in lookup}; projects=set()
    for r in rows:
        p=r['project'];cid=r['contrast_id'];require(isinstance(p,str) and p.startswith('datasets/synthetic@') and p[len('datasets/synthetic@'):].isalnum(),'fixture project required')
        require(cid in lookup and p not in groups[cid],'duplicate/unknown project contrast')
        require(set(r['pairs'])==set(lookup[cid]['metrics']),'component inventory')
        for pair in r['pairs'].values():require(isinstance(pair,(tuple,list)) and len(pair)==2,'bad metric pair');number(pair[0]);number(pair[1])
        groups[cid][p]=r;projects.add(p)
    expected = tuple(expected_projects)
    require(expected and len(expected) == len(set(expected)) and set(expected) == projects,
            'unexpected project inventory')
    require(len(projects)<=10 and all(set(v)==projects for v in groups.values()),'explicit full project/contrast inventory required')
    out=[]
    for c in reg:
        cid=c['id']; rq=c['rq']; g=groups[cid]; metrics=c['metrics']; ids=[p for p in sorted(g) if all(x is not None for m in metrics for x in g[p]['pairs'][m])]
        components={m:component([g[p]['pairs'][m] for p in ids],rq,cid,m,assumptions_ok) for m in metrics}
        gates={}; eligible=len(ids)>=8
        fields={'RQ1':('ap_delta','auc_delta'),'RQ2':('reference_fr',),'RQ3':('fr_delta','break_even_seconds')}[rq]
        for f in fields:
            vals=[number(g[p].get(f)) for p in ids]; defined=[x for x in vals if x is not None]
            # RQ1 ranking uses the same jointly defined ranking subset for both metrics below.
            gates[f]={'defined_n':len(defined),'median':statistics.median(defined) if defined else None,'pass':False}
        if rq=='RQ1':
            rankids=[p for p in ids if all(g[p].get(f) is not None for f in fields)]
            for f in fields:
                v=[g[p][f] for p in rankids];gates[f]=dict(defined_n=len(v),median=statistics.median(v) if v else None,**{'pass':len(v)>=8 and min(v)>=0})
        else:
            for f in fields:
                z=gates[f]; z['pass']=eligible and z['defined_n']==len(ids) and z['median'] >= (.95 if f=='reference_fr' else 0)
        out.append(dict(rq=rq,contrast_id=cid,paired_projects=ids,excluded_projects={p:g[p].get('reason','UNDEFINED_COMPONENT') for p in sorted(g) if p not in ids},components=components,gates=gates,joint_p=max(x['p'] for x in components.values())))
    for rq,n in FAMILIES.items():
        family=[r for r in out if r['rq']==rq];require(len(family)==n,'family changed')
        for r,p in zip(family,holm([r['joint_p'] for r in family])):
            r['holm_p']=p;r['mechanical_fixture_criterion_met']=p<=.05 and all(z['pass'] for z in r['gates'].values());r['confirmatory_claim']=False
    return dict(scope=SCOPE,execution_authorized=False,method_freeze='NOT_APPROVED',contrasts=out)
