"""Read only verified C1 fixture reports. No real IDs or production inference."""
import math, statistics
from pathlib import Path
from src.tcp_ci.pre_freeze.durable_project_candidate import table_read, verified_rows
from src.tcp_ci.pre_freeze.execution_storage_candidate import verify_run_complete, verify_archived_fixture
from src.tcp_ci.pre_freeze.sap_candidate import require
from src.tcp_ci.pre_freeze.final_report_evidence_candidate import h3_break_even

def extract(path, identity, reg, *, journal_path):
    manifest = verify_run_complete(path, identity, journal_path)
    return _rows(Path(path), identity, reg, manifest)


def extract_archive(path, identity, reg):
    manifest = verify_archived_fixture(path, identity)
    return _rows(Path(path), identity, reg, manifest)


def _rows(path, identity, reg, man):
    pid=identity['project_id']; schedule=identity['schedule']; cache={}
    def read(n):
        if n not in cache:
            meta = man['tables'][n]
            if n.endswith('__h2_build.jsonl.gz'):
                # Consume every verified row. SAP uses only static scalar evidence.
                keep = [(i, c) for i, c in enumerate(meta['columns']) if c != 'selected_test_ids']
                arm = meta['columns'].index('arm')
                cache[n] = [{c: row[i] for i, c in keep}
                            for row in verified_rows(path/n, meta) if row[arm] == 'static']
            else:
                cache[n] = table_read(path/n, meta).to_dict('records')
        return cache[n]
    def table(m,v,rho,t):return read(f'{m}__{v}__rho{rho}__{t}.jsonl.gz')
    def one(rows,**keys):
        a=[r for r in rows if all(r[k]==v for k,v in keys.items())];require(len(a)==1,'row identity/coverage mismatch '+str(keys));return a[0]
    def bybuild(rows,ids):
        d={r['build_index']:r for r in rows};require(len(d)==len(rows) and set(d)==set(ids),'build pair coverage mismatch');return d
    def ratio(n,d):return n/d if d else None
    def pooled(rows):return (ratio(sum(r['captured_failures'] for r in rows),sum(r['total_failures'] for r in rows)),ratio(sum(r['observed_selected_ms'] for r in rows),sum(r['observed_full_ms'] for r in rows)))
    def minus(a,b):return None if a is None or b is None else a-b
    out=[]
    for c in reg:
        cid=c['id'];rq=c['rq']; row=dict(project=pid,contrast_id=cid,pairs={m:(None,None) for m in c['metrics']},reason='UNDEFINED_COMPONENT')
        if rq=='RQ1':
            m=next(m for m in ('logistic_regression','random_forest','xgboost') if cid.startswith(m+'_'));v='isotonic' if '_isotonic_' in cid else 'platt'
            a=one(table(m,'uncalibrated',90,'rq1'),arm='static');b=one(table(m,v,90,'rq1'),arm='static')
            if any(x['status']!='AVAILABLE' or x['n_available_builds']!=len(schedule) or x['n_skipped_builds']!=0 for x in (a,b)):
                row['reason']='STATIC_COVERAGE_INCOMPLETE'
            else:
                require((a['rows'],a['failure_rows'])==(b['rows'],b['failure_rows']),'RQ1 denominator mismatch')
                hashes=[x.get('paired_row_sha256') for x in (a,b)]
                require(all(x.get('paired_row_schema')=='rq1-paired-row-identity-label-v1' for x in (a,b)) and all(isinstance(h,str) and len(h)==64 and all(k in '0123456789abcdef' for k in h) for h in hashes) and hashes[0]==hashes[1],'H1 paired-row digest missing/mismatch')
                row.update(pairs={'brier':(a['brier_score'],b['brier_score']),'ece':(a['ece'],b['ece'])},ap_delta=minus(b['average_precision'],a['average_precision']),auc_delta=minus(b['roc_auc'],a['roc_auc']),pair_evidence='EXACT_ROW_IDENTITY_LABEL_DIGEST',paired_row_sha256=hashes[0])
        elif rq=='RQ2':
            rho=95 if 'rho095' in cid else 99; name=cid.split('_vs_')[1]+'_matched_budget'; m='logistic_regression';v='platt'
            status=bybuild([r for r in table(m,v,rho,'status') if r['arm']=='static'],schedule);ids=[i for i in schedule if status[i]['h2_status']=='computed']
            if not ids:row['reason']='NO_H2_COMPUTED_TARGETS'
            else:
                h=[r for r in table(m,v,rho,'h2_build') if r['arm']=='static'];ref=bybuild([r for r in h if r['baseline']=='risk_density_reference' and r['comparison_role']=='reference' and r['repetition']==-1],ids)
                reps=list(range(30)) if name=='random_matched_budget' else [-1]; comp=[]
                selected=[r for r in h if r['baseline']==name and r['comparison_role']=='budget_comparator'];require(set(r['repetition'] for r in selected)==set(reps),'repetition inventory')
                for rep in reps:
                    rr=bybuild([r for r in selected if r['repetition']==rep],ids)
                    for i in ids:
                        a,b=ref[i],rr[i]
                        require(all(a[k]==b[k] for k in ('build_id','n_tests','total_failures','observed_full_ms','budget_cap_ms')),'H2 denominator/cap mismatch')
                        require(b['estimated_selected_ms']<=b['budget_cap_ms'],'H2 cap violated')
                    comp.append(pooled(list(rr.values())))
                a,b=pooled(list(ref.values())); means=[statistics.fmean(x[j] for x in comp) if all(x[j] is not None for x in comp) else None for j in (0,1)]
                row.update(pairs={'fr':(a,means[0]),'rtr':(means[1],b)},reference_fr=a,n_common=len(ids),n_repetitions=len(reps))
        else:
            m='logistic_regression';v='platt';arm=cid.split('_')[-3];require(arm in ('h5','h10','h20'),'H3 arm')
            s=one(table(m,v,95,'rq3'),arm=arm)
            if not all(s[k]==len(schedule) for k in ('n_scheduled','n_static_computed','n_periodic_computed','n_common')):row['reason']='H3_FULL_SCHEDULE_REQUIRED'
            elif s['n_paired_defined_complete_blocks']<2:row['reason']='H3_FEWER_THAN_TWO_PAIRED_BLOCKS'
            else:
                loss=lambda d:None if d is None else max(0.,-d)
                row.update(pairs={'decay_loss':(loss(s['fr_decay_static']),loss(s['fr_decay_periodic'])),'block_variance':(s['fr_block_sample_variance_static'],s['fr_block_sample_variance_periodic'])},fr_delta=s['fr_delta'])
                row.update(h3_break_even(read('physical.jsonl.gz'),table(m,v,95,'rq2'),schedule,arm,pid))
        out.append(row)
    return out
