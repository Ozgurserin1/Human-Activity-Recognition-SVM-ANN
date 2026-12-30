"""EXP06: paired Gaussian feature corruption. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, json
import numpy as np
import joblib, sklearn
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from independent_test import ROOT, DATA, LABELS, digest, load_test, read_json
LEVELS=(0.,.01,.05,.10,.20)
NAMES=('svm_baseline','svm_optimised','ann_baseline','ann_optimised')

def corrupt(x, sigma, repetition):
    rng=np.random.default_rng(np.random.SeedSequence([42,repetition]))
    return x + sigma*rng.standard_normal(x.shape) if sigma else x.copy()

def evaluate(x,y,models,levels=LEVELS,repeats=10):
    rows=[]
    with threadpool_limits(limits=1):
        for sigma in levels:
            for rep in range(1 if sigma==0 else repeats):
                noisy=corrupt(x,sigma,rep)
                for name,model in models.items():
                    score=f1_score(y,model.predict(noisy),labels=LABELS,average='macro',zero_division=0)
                    rows.append(dict(model=name,sigma=sigma,repetition=rep,macro_f1=float(score)))
                print(f'Noise {sigma:.2f}, repetition {rep+1}: {len(rows)} evaluations',flush=True)
    return rows

def summarise(rows):
    result={}
    for name in sorted({r['model'] for r in rows}):
        points=[]
        for sigma in sorted({r['sigma'] for r in rows}):
            scores=[r['macro_f1'] for r in rows if r['model']==name and r['sigma']==sigma]
            points.append(dict(sigma=sigma,mean=float(np.mean(scores)),std=float(np.std(scores)),n=len(scores)))
        clean=points[0]['mean']
        for p in points:
            p.update(degradation=clean-p['mean'],retention_percent=100*p['mean']/clean if clean else None)
        width=points[-1]['sigma']-points[0]['sigma']
        result[name]=dict(levels=points,normalised_aurc=float(np.trapezoid([p['mean'] for p in points],[p['sigma'] for p in points])/width) if width else None)
    return result

def smoke():
    class Dummy:
        def predict(self,x): return np.where(x[:,0]>0,1,2)
    x=np.array([[1.,0.],[-1.,0.]]*6); y=np.array([1,2]*6); original=x.copy()
    assert np.array_equal(corrupt(x,.1,0),corrupt(x,.1,0))
    assert not np.array_equal(corrupt(x,.1,0),corrupt(x,.1,1))
    assert np.array_equal(corrupt(x,0,0),x)
    rows=evaluate(x,y,{n:Dummy() for n in NAMES},levels=(0.,.1),repeats=2)
    assert len(rows)==12 and np.array_equal(x,original)
    s=summarise(rows); assert len(s)==4 and all(0<=v['normalised_aurc']<=1 for v in s.values())
    print('PASS: deterministic paired noise, unchanged input, evaluation counts, summary')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke: smoke(); return
    if not a.run: p.print_help(); return
    independent=read_json('independent_test_results.json'); sha=digest(DATA)
    if independent['dataset_sha256']!=sha or independent['sklearn']!=sklearn.__version__: raise ValueError('Dataset or sklearn mismatch')
    models={}
    for name in NAMES:
        path=ROOT/'models'/f'{name}_model.joblib'
        if digest(path)!=independent['models'][name]['model_sha256']: raise ValueError('Model hash mismatch: '+name)
        models[name]=joblib.load(path)
    x,y,_=load_test(); rows=evaluate(x,y,models)
    assert len(rows)==164
    for r in rows:
        if r['sigma']==0 and not np.isclose(r['macro_f1'],independent['models'][r['model']]['macro_f1'],atol=1e-12,rtol=0): raise ValueError('Clean score mismatch')
    out=ROOT/'results'; path=out/'noise_results.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)
    path=out/'noise_summary.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(dataset_sha256=sha,sklearn=sklearn.__version__,seed=42,evaluations=len(rows),model_hashes={n:independent['models'][n]['model_sha256'] for n in NAMES},models=summarise(rows)),indent=2,allow_nan=False)); tmp.replace(path)
    print('Completed EXP06:',len(rows),'evaluations')
if __name__=='__main__': main()
