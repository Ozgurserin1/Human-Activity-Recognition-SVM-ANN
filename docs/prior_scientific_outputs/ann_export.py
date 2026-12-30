"""AI-assisted (OpenAI ChatGPT), 2026. Export ANN baseline using training data only."""
import hashlib, json, platform, time, warnings
from pathlib import Path
import joblib, numpy as np, sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from ann_baseline import load_training, build_model

def main():
    root = Path(__file__).resolve().parent
    dataset = root / 'UCI_HAR_Feature_Names_Fixed (2).zip'
    output = root / 'ann_baseline_model.joblib'
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    previous = json.loads((root / 'ann_baseline_results.json').read_text())
    assert digest == previous['dataset_sha256']
    x,y,g = load_training(dataset)
    model = build_model()
    params = json.loads(json.dumps(model['model'].get_params()))
    assert params == previous['model_parameters']
    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always', ConvergenceWarning)
            t=time.perf_counter(); model.fit(x,y); fit=time.perf_counter()-t
        before=model.predict(x); probabilities=model.predict_proba(x)
        joblib.dump(model,output,compress=0)
        restored=joblib.load(output)
        after=restored.predict(x); restored_prob=restored.predict_proba(x)
    m=restored['model']; original=model['model']
    checks=dict(predictions=bool(np.array_equal(before,after)), probabilities=bool(np.array_equal(probabilities,restored_prob)), scaler_mean=bool(np.array_equal(model['scaler'].mean_,restored['scaler'].mean_)), scaler_scale=bool(np.array_equal(model['scaler'].scale_,restored['scaler'].scale_)), weights=all(np.array_equal(a,b) for a,b in zip(original.coefs_,m.coefs_)), biases=all(np.array_equal(a,b) for a,b in zip(original.intercepts_,m.intercepts_)), scaler_samples=bool(restored['scaler'].n_samples_seen_==len(y)), classes=bool(np.array_equal(m.classes_,np.arange(1,7))), finite_loss=bool(np.isfinite(m.loss_curve_).all()))
    assert all(checks.values()), checks
    result=dict(dataset_sha256=digest,python=platform.python_version(),sklearn=sklearn.__version__,joblib=joblib.__version__,numpy=np.__version__,training_samples=len(y),participants=len(set(g)),features=x.shape[1],classes=m.classes_.tolist(),training_seconds=fit,iterations=int(m.n_iter_),final_loss=float(m.loss_),convergence_warnings=[str(w.message) for w in captured if issubclass(w.category,ConvergenceWarning)],trainable_parameters=sum(a.size for a in m.coefs_+m.intercepts_),model_bytes=output.stat().st_size,prediction_matches=int(np.sum(before==after)),model_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),test_used=False,parameters=params,checks=checks)
    (root/'ann_export_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
