import copy,json,math, pathlib, random, zipfile
import pytest
from scipy.stats import wilcoxon
from src.tcp_ci.pre_freeze.sap_candidate import registry,seed,signed_rank,holm,analyze,SCOPE
from src.tcp_ci.pre_freeze.report_sap_adapter_candidate import extract_archive as extract
ROOT=pathlib.Path(__file__).parent
REG=registry(ROOT.parents[1]/'configs/wp7_5_r3_method_candidate.yaml')
def make(n=10):
    return [dict(project=f'datasets/synthetic@p{i}',contrast_id=c['id'],pairs={m:(.75,.25) for m in c['metrics']},ap_delta=0.,auc_delta=0.,reference_fr=.97,fr_delta=0.,break_even_seconds=1.) for i in range(n) for c in REG]
def run(rows, n=10, **kw):
    expected = [f'datasets/synthetic@p{i}' for i in range(n)]
    return analyze(rows,REG,scope=SCOPE,expected_projects=expected,**kw)['contrasts']
def test_registry_seeds():
    assert len(REG)==15 and len({seed(c['rq'],c['id'],m) for c in REG for m in c['metrics']})==30
    assert seed('RQ1',REG[0]['id'],'brier')==962786162859357489
@pytest.mark.parametrize('d',[[1,2,3,4,5,6,7,8],[-1,2,-3,4,5,6,-7,8],[1,-2,3,4]])
def test_signed_rank_reference(d):
    s=signed_rank(d);ref=wilcoxon(d,alternative='greater',method='exact');assert s['p']==ref.pvalue and s['w_plus']==ref.statistic
def test_ties_and_zero():
    assert signed_rank([1,-1,0])['p']==.75
    assert signed_rank([0,0])['p']==1
    assert signed_rank([1]*10)['p']==1/1024
    assert signed_rank([-1]*10)['p']==1
    with pytest.raises(ValueError):signed_rank([1]*11)
def test_holm():
    assert holm([.01,.04,.03,1])==[.04,.09,.09,1]
    assert holm([.01,.01,.01])==[.03]*3
def test_full_fixture_and_shuffle():
    a=make();out=run(a,assumptions_ok=True);random.Random(19).shuffle(a);assert run(a,assumptions_ok=True)==out
    assert all(r['mechanical_fixture_criterion_met'] and not r['confirmatory_claim'] for r in out)
    assert all(v['bootstrap_ci']==[.5,.5] and v['a12']==1 and v['paired_dominance']==1 for r in out for v in r['components'].values())
    assert out[0]['holm_p']==6/1024
    assert all(r['holm_p']==1 for r in run(a))
def test_joint_missing_and_fixed_family():
    a=make();cid=REG[0]['id'];match=[r for r in a if r['contrast_id']==cid]
    for r in match[:3]:r['pairs']['ece']=(None,.2)
    out=run(a,assumptions_ok=True);assert len(out)==15 and out[0]['joint_p']==1 and len(out[0]['paired_projects'])==7
    assert out[0]['components']['brier']['n']==7 and out[0]['components']['brier']['bootstrap_ci'] is None
    assert out[1]['holm_p']==6/1024
    assert all(r['holm_p']==1 for r in run(make(7),n=7,assumptions_ok=True))
def test_joint_max_and_gates():
    a=make();a[0]['ap_delta']=-.001
    for r in a:
        if r['contrast_id']==REG[1]['id']:r['pairs']['ece']=(.2,.2)
        if r['contrast_id']==REG[6]['id']:r['reference_fr']=.94
        if r['contrast_id']==REG[12]['id']:r['break_even_seconds']=None
    out=run(a,assumptions_ok=True)
    assert not out[0]['mechanical_fixture_criterion_met'] and out[0]['holm_p']<.05
    assert out[1]['joint_p']==1 and out[1]['components']['brier']['p']==1/1024
    assert not out[6]['mechanical_fixture_criterion_met'] and not out[12]['mechanical_fixture_criterion_met']
def test_invalid_inputs():
    a=make()
    for bad in (a+[a[0]],a[:-1],make(9)):
        with pytest.raises(ValueError):run(bad)
    for value in (float('nan'),float('inf'),True,'0.2'):
        bad=copy.deepcopy(a);bad[0]['pairs']['brier']=(value,.2)
        with pytest.raises(ValueError):run(bad)
    bad=copy.deepcopy(a);bad[0]['project']='datasets/JMRI@JMRI'
    with pytest.raises(ValueError):run(bad)
    with pytest.raises(ValueError):analyze(a,REG,scope='CORE',expected_projects=[])
def test_effect_sizes_distinct():
    a=make(8)
    for i,r in enumerate(x for x in a if x['contrast_id']==REG[0]['id']):r['pairs']['brier']=(i+1,i)
    m=run(a,n=8)[0]['components']['brier'];assert m['paired_dominance']==1 and m['a12']==.6171875

def test_actual_persisted_fixture(tmp_path):
    with zipfile.ZipFile(ROOT/'SANDBOX_PERSISTED_REPORT.fixture') as z:
        assert z.testzip() is None; z.extractall(tmp_path)
    m=json.loads((tmp_path/'MANIFEST.json').read_text());r=extract(tmp_path,m['identity'],REG);out=analyze(r,REG,scope=SCOPE,expected_projects=['datasets/synthetic@fixture'])['contrasts']
    assert len(r)==15 and len(out)==15 and all(x['holm_p']==1 and not x['confirmatory_claim'] for x in out)
    assert all(len(x['paired_projects'])==1 for x in out[:12])
    assert all(x['reason']=='H3_FEWER_THAN_TWO_PAIRED_BLOCKS' for x in r[12:])
    assert r[6]['n_repetitions']==30 and r[7]['n_repetitions']==1
    assert r[6]['n_common']==32 and r[6]['reference_fr']==1.
    print('SAP_PERSISTED_FIXTURE=PASS; 15 slots / 12 defined single-project pairs / 3 H3 unavailable / NO INFERENCE')
