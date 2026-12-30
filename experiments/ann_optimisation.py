"""EXP04: resumable group-aware random search. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, hashlib, json, sys, time, warnings
from sklearn.exceptions import ConvergenceWarning
from pathlib import Path
import numpy as np
import scipy, sklearn, joblib
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ann_baseline import load_training, build_model, make_folds, SEED, LABELS

def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='One fold only; no production outputs')
    a = p.parse_args()
    dataset = ROOT/'data'/'UCI_HAR_Feature_Names_Fixed (2).zip'
    with dataset.open('rb') as f: digest = hashlib.file_digest(f,'sha256').hexdigest()
    baseline = json.loads((ROOT/'results'/'ann_baseline_results.json').read_text())
    if digest != baseline['dataset_sha256']: raise ValueError('Dataset mismatch')
    x,y,g = load_training(dataset)
    folds = make_folds(x,y,g)
    for (tr,va), row in zip(folds,baseline['folds'],strict=True):
        if (len(tr),len(va),np.unique(g[va]).tolist()) != (row['training_samples'],row['validation_samples'],row['validation_participants']): raise ValueError('Fold mismatch')
    candidates = list(ParameterSampler({'model__hidden_layer_sizes': [(50,), (100,), (150,), (100,50), (128,64), (128,64,32)], 'model__activation':['relu','tanh'], 'model__alpha':loguniform(1e-6,1e-2), 'model__learning_rate_init':loguniform(1e-4,1e-2), 'model__batch_size':[32,64,128,200]},n_iter=40,random_state=SEED))
    candidates = json.loads(json.dumps(candidates))
    signature = dict(dataset_sha256=digest, candidates=candidates, sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__, seed=SEED, threads=1, code_sha256=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'src'/'ann_baseline.py').read_bytes()).hexdigest())
    print(f'{len(candidates)} candidates, {len(folds)} folds, {len(candidates)*len(folds)} fits',flush=True)
    if not (a.run or a.smoke): return
    checkpoint = ROOT/'checkpoints'/('ann_smoke.json' if a.smoke else 'ann_search.json')
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(signature=signature, records={})
    if state['signature'] != signature: raise ValueError('Checkpoint configuration mismatch; archive old checkpoint before restarting')
    records = state['records']; total = 1 if a.smoke else 200
    with threadpool_limits(limits=1):
        for i,params in enumerate(candidates):
            for j,(tr,va) in enumerate(folds):
                key=f'{i}:{j}'
                if key not in records:
                    model=build_model().set_params(**params)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", ConvergenceWarning)
                        start=time.perf_counter(); model.fit(x[tr],y[tr]); fit=time.perf_counter()-start
                    start=time.perf_counter(); pred=model.predict(x[va]); infer=time.perf_counter()-start
                    records[key]=dict(macro_f1=float(f1_score(y[va],pred,labels=LABELS,average='macro',zero_division=0)),training_seconds=fit,inference_seconds=infer,iterations=int(model["model"].n_iter_),convergence_warnings=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)])
                    save(checkpoint,state)
                remaining=(total-len(records))*sum(r['training_seconds']+r['inference_seconds'] for r in records.values())/len(records)
                print(f'{len(records)}/{total} ({len(records)/total:.1%}) ETA ~{remaining:.0f}s',flush=True)
                if a.smoke: return
        rows=[dict(params=params,mean_test_score=float(np.mean([records[f'{i}:{j}']['macro_f1'] for j in range(5)])),std_test_score=float(np.std([records[f'{i}:{j}']['macro_f1'] for j in range(5)]))) for i,params in enumerate(candidates)]
        best=int(np.argmax([r['mean_test_score'] for r in rows]))
        model=build_model().set_params(**candidates[best]); start=time.perf_counter(); model.fit(x,y); refit=time.perf_counter()-start
        path=ROOT/'models'/'ann_optimised_model.joblib'; tmp=path.with_suffix('.tmp'); joblib.dump(model,tmp,compress=0); tmp.replace(path)
        if not np.array_equal(model.predict(x),joblib.load(path).predict(x)): raise ValueError('Reload mismatch')
        save(ROOT/'results'/'ann_optimisation_results.json',dict(experiment='EXP04',executed=True,**signature,cv_fits=200,best_index=best,best_params=candidates[best],best_score=rows[best]['mean_test_score'],cv_results=rows,fold_records=records,refit_seconds=refit,model_path=str(path.relative_to(ROOT))))
if __name__=='__main__': main()
