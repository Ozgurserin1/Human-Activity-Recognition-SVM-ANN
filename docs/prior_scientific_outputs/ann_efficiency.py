"""AI-assisted ANN efficiency benchmark; training data only."""
import io,json,hashlib,time,platform,warnings
from pathlib import Path
import numpy as np, joblib, sklearn
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
from ann_baseline import load_training,build_model,make_folds

def main():
 p=Path('UCI_HAR_Feature_Names_Fixed (2).zip'); a=json.loads(Path('ann_baseline_results.json').read_text()); s=json.loads(Path('svm_efficiency_results.json').read_text()); digest=hashlib.sha256(p.read_bytes()).hexdigest(); assert digest==a['dataset_sha256']==s['dataset_sha256']; x,y,g=load_training(p); rows=[]
 for i,(tr,va) in enumerate(make_folds(x,y,g)):
  old=a['folds'][i]; assert np.unique(g[va]).tolist()==old['validation_participants']; m=build_model()
  with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as w:
   warnings.simplefilter('always'); t=time.perf_counter(); m.fit(x[tr],y[tr]); train=time.perf_counter()-t; t=time.perf_counter(); pred=m.predict(x[va]); infer=time.perf_counter()-t
  assert np.array_equal(confusion_matrix(y[va],pred,labels=list(range(1,7))),old['confusion_matrix']); net=m['model']; params=sum(v.size for v in net.coefs_+net.intercepts_); assert params==56806; b=io.BytesIO(); joblib.dump(m,b,compress=0); size=b.tell(); assert np.array_equal(joblib.load(io.BytesIO(b.getvalue())).predict(x[va]),pred)
  r=dict(fold=i+1,samples=len(va),original_training_seconds=old['training_seconds'],original_inference_seconds=old['inference_seconds'],latency_ms=1000*old['inference_seconds']/len(va),throughput=len(va)/old['inference_seconds'],repeat_training_seconds=train,repeat_inference_seconds=infer,trainable_parameters=params,model_bytes=size,confusion_matrix_match=True,warnings=[str(v.message) for v in w]); rows.append(r); print(r,flush=True)
 result=dict(dataset_sha256=digest,threads=1,python=platform.python_version(),sklearn=sklearn.__version__,serialization='joblib compress=0, full pipeline',folds=rows,confusion_matrices_match=True); Path('ann_efficiency_results.json').write_text(json.dumps(result,indent=2)); print('means', {k:float(np.mean([r[k] for r in rows])) for k in ['model_bytes','repeat_training_seconds','repeat_inference_seconds']}); print('weighted latency',1000*sum(r['original_inference_seconds'] for r in rows)/sum(r['samples'] for r in rows)); print('throughput',sum(r['samples'] for r in rows)/sum(r['original_inference_seconds'] for r in rows)); print('svm size',np.mean([r['model_bytes'] for r in s['folds']]))
if __name__=='__main__': main()
