"""AI-assisted (OpenAI ChatGPT), 2026. Export baseline using training data only."""
import hashlib, json, platform, time
from pathlib import Path
import joblib, numpy as np, sklearn
from threadpoolctl import threadpool_limits
from svm_baseline import load_training, build_model

def main():
    root = Path(__file__).resolve().parent
    dataset = root / 'UCI_HAR_Feature_Names_Fixed (2).zip'
    output = root / 'svm_baseline_model.joblib'
    with dataset.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    previous = json.loads((root / 'svm_baseline_results.json').read_text())
    assert digest == previous['dataset_sha256'], 'Dataset hash mismatch'
    x,y,g = load_training(dataset)
    model = build_model()
    assert model['model'].get_params() == previous['model_parameters']
    with threadpool_limits(limits=1):
        t=time.perf_counter(); model.fit(x,y); fit=time.perf_counter()-t
        before=model.predict(x)
        joblib.dump(model,output,compress=0)
        restored=joblib.load(output)
        after=restored.predict(x)
    assert np.array_equal(before,after)
    assert np.array_equal(model['scaler'].mean_,restored['scaler'].mean_)
    assert np.array_equal(model['scaler'].scale_,restored['scaler'].scale_)
    assert np.array_equal(model['model'].support_vectors_,restored['model'].support_vectors_)
    assert restored['scaler'].n_samples_seen_ == len(y)
    assert restored['model'].fit_status_ == 0
    result=dict(dataset_sha256=digest,python=platform.python_version(),sklearn=sklearn.__version__,joblib=joblib.__version__,numpy=np.__version__,training_samples=len(y),participants=len(set(g)),features=x.shape[1],classes=restored.classes_.tolist(),training_seconds=fit,support_vectors=int(sum(restored['model'].n_support_)),support_by_class=restored['model'].n_support_.tolist(),model_bytes=output.stat().st_size,prediction_matches=int(np.sum(before==after)),model_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),test_used=False,parameters=model['model'].get_params())
    (root/'svm_export_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
