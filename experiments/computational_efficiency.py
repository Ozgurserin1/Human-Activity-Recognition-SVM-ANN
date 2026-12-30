"""EXP07: controlled computational benchmark. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, json, platform, sys, time, warnings, tracemalloc
import numpy as np
import joblib, sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits, threadpool_info
from independent_test import ROOT, DATA, digest, load_test, load_training, read_json
NAMES=('svm_baseline','svm_optimised','ann_baseline','ann_optimised')

def benchmark(models,x,y,xt,training=5,inference=30,warmup=5):
    rows=[]
    with threadpool_limits(limits=1):
        for name,model in models.items():
            for i in range(training):
                fresh=clone(model)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    t=time.perf_counter(); fresh.fit(x,y); elapsed=time.perf_counter()-t
                rows.append(dict(model=name,operation='training',repetition=i+1,seconds=elapsed,samples=len(y),convergence_warnings=sum(issubclass(w.category,ConvergenceWarning) for w in caught)))
            for _ in range(warmup): model.predict(xt)
            for i in range(inference):
                t=time.perf_counter(); model.predict(xt); elapsed=time.perf_counter()-t
                rows.append(dict(model=name,operation='inference',repetition=i+1,seconds=elapsed,samples=len(xt),convergence_warnings=0))
            print(f'{name}: {training} training and {inference} inference measurements',flush=True)
    return rows

def summary(rows):
    out={}
    for name in sorted({r['model'] for r in rows}):
        out[name]={}
        for op in ('training','inference'):
            subset=[r for r in rows if r['model']==name and r['operation']==op]
            times=[r['seconds'] for r in subset]
            out[name][op]=dict(mean_seconds=float(np.mean(times)),std_seconds=float(np.std(times)),median_seconds=float(np.median(times)),n=len(times),convergence_warnings=sum(r['convergence_warnings'] for r in subset))
            if op=='inference':
                total=sum(times); count=sum(r['samples'] for r in subset)
                out[name][op].update(samples_per_second=count/total,amortised_ms_per_sample=1000*total/count)
    return out

def memory_probe(model,x,y,xt):
    # Python-traced allocation peak, NOT whole-process RSS. Separate from timing.
    out={}
    with threadpool_limits(limits=1):
        for op in ('training','inference'):
            fresh=clone(model) if op=='training' else model
            tracemalloc.start()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',ConvergenceWarning)
                    if op=='training': fresh.fit(x,y)
                    else: fresh.predict(xt)
                out[op+'_python_traced_peak_bytes']=tracemalloc.get_traced_memory()[1]
            finally: tracemalloc.stop()
    return out

def smoke():
    from sklearn.linear_model import LogisticRegression
    x=np.arange(48,dtype=float).reshape(24,2); y=np.tile([1,2],12)
    m=LogisticRegression().fit(x,y)
    rows=benchmark({'dummy':m},x,y,x[:6],training=2,inference=3,warmup=1)
    s=summary(rows)['dummy']; assert len(rows)==5 and s['training']['n']==2 and s['inference']['n']==3
    assert s['inference']['samples_per_second']>0 and all(r['seconds']>0 for r in rows)
    assert all(v>0 for v in memory_probe(m,x,y,x[:6]).values())
    print('PASS: repeated timings, aggregation, throughput, traced allocation probe')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke: smoke(); return
    if not a.run: p.print_help(); return
    independent=read_json('independent_test_results.json'); sha=digest(DATA)
    if independent['dataset_sha256']!=sha or independent['sklearn']!=sklearn.__version__: raise ValueError('Dataset or sklearn mismatch')
    models={}; sizes={}
    for name in NAMES:
        path=ROOT/'models'/f'{name}_model.joblib'
        if digest(path)!=independent['models'][name]['model_sha256']: raise ValueError('Model hash mismatch: '+name)
        models[name]=joblib.load(path); sizes[name]=path.stat().st_size
    x,y,_=load_training(DATA); xt,_,_=load_test()
    rows=benchmark(models,x,y,xt); assert len(rows)==140
    s=summary(rows)
    for name,model in models.items():
        s[name].update(model_bytes=sizes[name],memory=memory_probe(model,x,y,xt))
    out=ROOT/'results'; path=out/'efficiency_results.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)
    path=out/'efficiency_summary.json'; tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(dataset_sha256=sha,sklearn=sklearn.__version__,python=sys.version,platform=platform.platform(),processor=platform.processor(),numpy=np.__version__,threadpools=threadpool_info(),threads_during_benchmark=1,training_repetitions=5,inference_repetitions=30,warmups=5,memory_method='tracemalloc; Python-traced allocations, not total RSS',model_hashes={n:independent['models'][n]['model_sha256'] for n in NAMES},models=s),indent=2,allow_nan=False)); tmp.replace(path)
    print('Completed EXP07:',len(rows),'timed measurements')
if __name__=='__main__': main()
