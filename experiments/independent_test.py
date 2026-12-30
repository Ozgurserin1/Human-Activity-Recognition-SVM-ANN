"""Independent evaluation of four frozen models. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
import joblib, sklearn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from svm_baseline import load_training
LABELS = [1,2,3,4,5,6]
DATA = ROOT/'data'/'UCI_HAR_Feature_Names_Fixed (2).zip'
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read_json(name): return json.loads((ROOT/'results'/name).read_text())
def metrics(y,p):
    precision,recall,f1,_ = precision_recall_fscore_support(y,p,labels=LABELS,average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(precision),macro_recall=float(recall),macro_f1=float(f1),confusion_matrix=confusion_matrix(y,p,labels=LABELS).tolist(),per_class=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0))
def load_test():
    with zipfile.ZipFile(DATA) as z:
        x,y,g=[np.loadtxt(z.open('UCI HAR Dataset/test/'+n+'_test.txt')) for n in ('X','y','subject')]
    if x.shape!=(2947,561) or y.shape!=(2947,) or g.shape!=(2947,) or not all(np.isfinite(a).all() for a in (x,y,g)): raise ValueError('Invalid test data')
    if not np.array_equal(y,y.astype(int)) or not np.array_equal(g,g.astype(int)) or set(y)!=set(LABELS) or len(set(g))!=9: raise ValueError('Invalid test labels/groups')
    return x,y.astype(int),g.astype(int)
def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run',action='store_true'); parser.add_argument('--smoke',action='store_true'); a=parser.parse_args()
    if a.smoke:
        x,y,g=load_training(DATA); assert metrics(y,y)['macro_f1']==1.0
        for family in ('svm','ann'):
            model=joblib.load(ROOT/'models'/f'{family}_baseline_model.joblib'); assert model.predict(x[:12]).shape==(12,)
        print('PASS: training-only metric and model prediction smoke tests'); return
    if not a.run: parser.print_help(); return
    sha=digest(DATA); models=[]
    for family in ('svm','ann'):
        base=read_json(f'{family}_baseline_results.json'); export=read_json(f'{family}_export_results.json'); opt=read_json(f'{family}_optimisation_results.json')
        if any(r['dataset_sha256']!=sha or r['sklearn']!=sklearn.__version__ for r in (base,export,opt)): raise ValueError('Dataset or sklearn version mismatch')
        if not base['trained'] or not opt['executed'] or opt['cv_fits']!=200 or len(opt['fold_records'])!=200: raise ValueError('Optimisation incomplete')
        for variant,cv in [('baseline',base['summary']['macro_f1']['mean']),('optimised',opt['best_score'])]:
            path=ROOT/'models'/f'{family}_{variant}_model.joblib'
            if variant=='baseline' and digest(path)!=export['model_sha256']: raise ValueError('Baseline model mismatch')
            model=joblib.load(path)
            if variant=='optimised' and any(json.dumps(model.get_params()[k])!=json.dumps(v) for k,v in opt['best_params'].items()): raise ValueError('Optimised parameters mismatch')
            models.append((f'{family}_{variant}',model,cv,digest(path)))
    x,y,g=load_test(); _,_,train_groups=load_training(DATA)
    if set(g)&set(train_groups): raise ValueError('Participant leakage')
    results={}; predictions=[]
    with threadpool_limits(limits=1):
        for name,model,cv,model_hash in models:
            p=model.predict(x); r=metrics(y,p); r.update(cv_macro_f1=cv,generalisation_gap=cv-r['macro_f1'],model_sha256=model_hash); results[name]=r
            predictions.extend((name,i,int(g[i]),int(y[i]),int(p[i])) for i in range(len(y)))
    path=ROOT/'results'/'independent_test_predictions.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['model','sample_index','participant','actual','predicted']); w.writerows(predictions)
    path=ROOT/'results'/'independent_test_results.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(dataset_sha256=sha,sklearn=sklearn.__version__,test_samples=len(y),models=results),indent=2,allow_nan=False)); tmp.replace(path)
    print('Completed independent evaluation:',len(predictions),'predictions')
if __name__=='__main__': main()
