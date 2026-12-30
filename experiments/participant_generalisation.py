"""Participant-level evaluation of frozen predictions. AI-assisted (OpenAI ChatGPT), 2026."""
import argparse, csv, json, tempfile
from pathlib import Path
import numpy as np
from independent_test import ROOT, DATA, LABELS, digest, load_test, metrics
MODELS = ('svm_baseline','svm_optimised','ann_baseline','ann_optimised')

def analyse(rows, y, groups, expected_models=MODELS):
    if set(r['model'] for r in rows) != set(expected_models):
        raise ValueError('Unexpected model set')
    records, summary = [], {}
    for model in expected_models:
        subset = sorted((r for r in rows if r['model']==model), key=lambda r:int(r['sample_index']))
        if [int(r['sample_index']) for r in subset] != list(range(len(y))):
            raise ValueError('Missing or duplicate sample indices')
        actual, subjects, pred = (np.array([int(r[k]) for r in subset]) for k in ('actual','participant','predicted'))
        if not np.array_equal(actual,y) or not np.array_equal(subjects,groups) or not set(pred)<=set(LABELS):
            raise ValueError('Prediction alignment or label error')
        model_records=[]
        for subject in sorted(set(groups)):
            mask=groups==subject
            m=metrics(y[mask],pred[mask])
            record=dict(model=model,participant=int(subject),samples=int(mask.sum()),classes_present=len(set(y[mask])),**{k:m[k] for k in ('accuracy','macro_precision','macro_recall','macro_f1')})
            model_records.append(record)
        records.extend(model_records)
        scores=np.array([r['macro_f1'] for r in model_records])
        summary[model]=dict(participants=len(scores),mean_macro_f1=float(scores.mean()),std_macro_f1=float(scores.std()),min_macro_f1=float(scores.min()),max_macro_f1=float(scores.max()),worst_participants=[r['participant'] for r in model_records if r['macro_f1']==scores.min()],best_participants=[r['participant'] for r in model_records if r['macro_f1']==scores.max()])
    return records,summary

def smoke():
    y=np.tile(LABELS,2); groups=np.repeat([101,102],6)
    rows=[dict(model=m,sample_index=i,participant=int(groups[i]),actual=int(v),predicted=int(v if m==MODELS[0] else 1)) for m in MODELS for i,v in enumerate(y)]
    records,s=analyse(rows,y,groups)
    assert len(records)==8 and s[MODELS[0]]['mean_macro_f1']==1 and s[MODELS[1]]['mean_macro_f1']<1
    for bad in (rows[:-1], rows+[rows[0]], [dict(r,actual=99) if i==0 else r for i,r in enumerate(rows)]):
        try: analyse(bad,y,groups)
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    print('PASS: synthetic participant metrics, missing/duplicate rows, label alignment')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',action='store_true'); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.smoke: smoke(); return
    if not a.run: p.print_help(); return
    out=ROOT/'results'; source=json.loads((out/'independent_test_results.json').read_text())
    if source['dataset_sha256']!=digest(DATA) or source['test_samples']!=2947 or set(source['models'])!=set(MODELS): raise ValueError('Invalid independent evaluation metadata')
    _,y,g=load_test()
    with (out/'independent_test_predictions.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    records,summary=analyse(rows,y,g)
    for m in MODELS:
        pred=np.array([int(r['predicted']) for r in sorted((r for r in rows if r['model']==m),key=lambda r:int(r['sample_index']))])
        if not np.isclose(metrics(y,pred)['macro_f1'],source['models'][m]['macro_f1'],rtol=0,atol=1e-12): raise ValueError('Prediction metrics mismatch')
        summary[m]['generalisation_gap']=source['models'][m]['generalisation_gap']
    path=out/'participant_results.csv'; tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    tmp.replace(path)
    path=out/'generalisation_results.json'; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(dataset_sha256=source['dataset_sha256'],macro_f1_labels=LABELS,models=summary),indent=2,allow_nan=False)); tmp.replace(path)
    print(f'Completed {len(records)} participant-model records')
if __name__=='__main__': main()
