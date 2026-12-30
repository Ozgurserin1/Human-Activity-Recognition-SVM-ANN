"""Paired participant inference; AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, json
import numpy as np
from scipy.stats import rankdata, wilcoxon
from participant_generalisation import ROOT, DATA, digest, MODELS
PAIRS=[(MODELS[0],MODELS[2]),(MODELS[1],MODELS[3]),(MODELS[0],MODELS[1]),(MODELS[2],MODELS[3])]
SUBJECTS={2,4,9,10,12,13,18,20,24}
def analyse(rows, subjects=SUBJECTS):
    scores={}
    for r in rows:
        key=(r['model'],int(r['participant'])); v=float(r['macro_f1'])
        if key in scores or not np.isfinite(v) or not 0<=v<=1 or int(r['classes_present'])!=6: raise ValueError('Invalid participant record or incomplete class coverage')
        scores[key]=v
    if set(scores)!={(m,s) for m in MODELS for s in subjects}: raise ValueError('Incomplete or unexpected paired records')
    rng=np.random.default_rng(42); indices=rng.integers(0,len(subjects),size=(10000,len(subjects)))
    results=[]
    for i,(a,b) in enumerate(PAIRS,1):
        d=np.round([scores[b,s]-scores[a,s] for s in sorted(subjects)],12)
        nz=d[d!=0]; ranks=rankdata(abs(nz)); effect=float(np.sum(ranks*np.sign(nz))/ranks.sum()) if len(nz) else 0.0
        # Enumerate all sign assignments: exact conditional null, including tied ranks.
        if len(nz):
            observed=abs(np.sum(ranks*np.sign(nz))); null=np.array([sum(r*(1 if mask>>j&1 else -1) for j,r in enumerate(ranks)) for mask in range(2**len(nz))]); p=float(np.mean(abs(null)>=observed-1e-12)); stat=float(wilcoxon(d,method='asymptotic').statistic)
        else: p=1.; stat=0.
        lo,hi=np.quantile(d[indices].mean(axis=1),[.025,.975])
        results.append(dict(comparison=f'ST{i:02}',model_a=a,model_b=b,n=len(d),nonzero_pairs=len(nz),mean_difference=float(d.mean()),median_difference=float(np.median(d)),ci_lower=float(lo),ci_upper=float(hi),wilcoxon_statistic=stat,p_raw=p,rank_biserial=effect))
    running=0.
    for rank,i in enumerate(sorted(range(len(results)),key=lambda i:results[i]['p_raw'])):
        running=max(running,min(1.,(len(results)-rank)*results[i]['p_raw'])); results[i].update(p_holm=running,reject_null=running<=.05)
    return results

def smoke():
    rows=[dict(model=m,participant=s,macro_f1=.5+i*.1,classes_present=6) for i,m in enumerate(MODELS) for s in SUBJECTS]
    r=analyse(rows); assert len(r)==4 and all(x['rank_biserial']==1 and x['p_raw']==2/512 and x['p_holm']==8/512 for x in r)
    for row in rows: row['macro_f1']=.5
    assert all(x['p_raw']==1 and x['rank_biserial']==0 for x in analyse(rows))
    for bad in (rows[:-1],rows+[rows[0]]):
        try: analyse(bad)
        except ValueError: pass
        else: raise AssertionError('Invalid pairing accepted')
    print('PASS: exact paired tests, tied ranks, zero differences, Holm, bootstrap, invalid pairing')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke: smoke(); return
    if not a.run: p.print_help(); return
    out=ROOT/'results'; meta=json.loads((out/'generalisation_results.json').read_text())
    if meta['dataset_sha256']!=digest(DATA): raise ValueError('Dataset hash mismatch')
    with (out/'participant_results.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    results=analyse(rows)
    path=out/'statistical_results.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    tmp.replace(path)
    for name,keys in [('confidence_intervals',['comparison','mean_difference','ci_lower','ci_upper']),('effect_sizes',['comparison','rank_biserial'])]:
        path=out/(name+'.json' if name=='confidence_intervals' else name+'.csv'); tmp=path.with_suffix('.tmp'); subset=[{k:r[k] for k in keys} for r in results]
        if name=='confidence_intervals': tmp.write_text(json.dumps(subset,indent=2))
        else:
            with tmp.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(subset)
        tmp.replace(path)
    print('Completed four paired statistical comparisons')
if __name__=='__main__': main()
