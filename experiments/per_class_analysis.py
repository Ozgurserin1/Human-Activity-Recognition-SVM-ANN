"""Per-class analysis of frozen predictions. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, json
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from participant_generalisation import analyse, MODELS
from independent_test import ROOT, DATA, LABELS, digest, load_test, metrics
NAMES=['Walking','Walking Upstairs','Walking Downstairs','Sitting','Standing','Laying']

def calculate(rows,y,g):
    analyse(rows,y,g)
    classes,pairs,summary=[],[],{}
    for m in MODELS:
        p=np.array([int(r['predicted']) for r in sorted((r for r in rows if r['model']==m),key=lambda r:int(r['sample_index']))])
        cm=confusion_matrix(y,p,labels=LABELS)
        pr,re,f,s=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
        for i,label in enumerate(LABELS):
            classes.append(dict(model=m,label=int(label),activity=NAMES[i],precision=float(pr[i]),recall=float(re[i]),f1=float(f[i]),support=int(s[i])))
            for j,target in enumerate(LABELS):
                if i!=j: pairs.append(dict(model=m,actual=int(label),predicted=int(target),count=int(cm[i,j]),rate=float(cm[i,j]/s[i]) if s[i] else None))
        summary[m]=dict(macro_f1=float(f.mean()),confusion_matrix=cm.tolist(),dynamic_macro_f1=float(f[:3].mean()),static_macro_f1=float(f[3:].mean()),dynamic_to_static=int(cm[:3,3:].sum()),static_to_dynamic=int(cm[3:,:3].sum()),total_errors=int(cm.sum()-cm.trace()))
    return classes,pairs,summary

def smoke():
    y=np.array(LABELS); g=np.ones(len(y),dtype=int)
    rows=[dict(model=m,sample_index=i,actual=int(v),participant=1,predicted=int(4 if i==0 else v)) for m in MODELS for i,v in enumerate(y)]
    c,p,s=calculate(rows,y,g)
    assert len(c)==24 and len(p)==120
    assert all(v['total_errors']==1 and v['dynamic_to_static']==1 and v['static_to_dynamic']==0 for v in s.values())
    assert sum(r['count'] for r in p)==4
    print('PASS: 24 class records, 120 directed pairs, confusion counts and category errors')

def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('--run',action='store_true'); a.add_argument('--smoke',action='store_true'); args=a.parse_args()
    if args.smoke: smoke(); return
    if not args.run: a.print_help(); return
    out=ROOT/'results'; source=json.loads((out/'independent_test_results.json').read_text())
    if source['dataset_sha256']!=digest(DATA): raise ValueError('Dataset hash mismatch')
    _,y,g=load_test()
    with (out/'independent_test_predictions.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    c,p,s=calculate(rows,y,g)
    for m in MODELS:
        if not np.isclose(s[m]['macro_f1'],source['models'][m]['macro_f1'],rtol=0,atol=1e-12): raise ValueError('Macro F1 mismatch')
    for name,records in [('per_class_results.csv',c),('misclassification_pairs.csv',p)]:
        path=out/name; tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        tmp.replace(path)
    path=out/'classification_reports.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(dataset_sha256=source['dataset_sha256'],labels=list(LABELS),models=s),indent=2,allow_nan=False)); tmp.replace(path)
    print(f'Completed {len(c)} class records and {len(p)} directed error pairs')
if __name__=='__main__': main()
