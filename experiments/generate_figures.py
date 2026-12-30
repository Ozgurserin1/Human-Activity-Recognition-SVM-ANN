# Created with ChatGPT assistance. Only recorded results are plotted.
from pathlib import Path
import argparse,json,csv,hashlib,tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
NAMES=['svm_baseline','svm_optimised','ann_baseline','ann_optimised']
COLORS=['#0072B2','#56B4E9','#D55E00','#E69F00']
LABELS=['SVM baseline','SVM optimised','ANN baseline','ANN optimised']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':10,'axes.titlesize':12,'axes.labelsize':11,'figure.facecolor':'white','axes.grid':True,'grid.alpha':.2})
def generate(root):
    results=root/'results'; figures=root/'figures'; tables=root/'tables'
    figures.mkdir(exist_ok=True); tables.mkdir(exist_ok=True)
    manifest=[]; missing=[]
    def read(name):
        p=results/name
        if not p.exists(): missing.append(name); return None
        return json.loads(p.read_text()) if p.suffix=='.json' else pd.read_csv(p)
    def save(fig,name,source):
        fig.tight_layout()
        for ext in ['png','svg','pdf']:
            p=figures/f'{name}.{ext}'; fig.savefig(p,dpi=300); manifest.append(dict(file=p.name,source=source,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        plt.close(fig)
    def bars(values,name,title,ylabel,source,errors=None):
        fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(LABELS,values,color=COLORS,yerr=errors,capsize=3); ax.set(title=title,ylabel=ylabel);
        if name=="inference_time": ax.set_yscale("log"); ax.set_ylabel("Seconds (log scale)")
        save(fig,name,source)
    base=[read(f'{m}_baseline_results.json') for m in ['svm','ann']]
    if all(b is not None for b in base):
        assert base[0]['dataset_sha256']==base[1]['dataset_sha256']
        metrics=['accuracy','macro_precision','macro_recall','macro_f1']; rows=[]
        for m,b in zip(['SVM','ANN'],base):
            for k in metrics: rows.append(dict(model=m,metric=k,**b['summary'][k]))
        pd.DataFrame(rows).to_csv(tables/'baseline_metrics.csv',index=False)
        fig,ax=plt.subplots(figsize=(8,4.5))
        for m,b,c in zip(['SVM','ANN'],base,[COLORS[0],COLORS[2]]): ax.plot(range(1,6),[f['macro_f1']*100 for f in b['folds']],marker='o',label=m,color=c)
        ax.set(title='Baseline cross-validation performance',xlabel='Fold',ylabel='Macro F1 (%)',xticks=range(1,6)); ax.legend(); save(fig,'baseline_folds','svm_baseline_results.json; ann_baseline_results.json')
    for family in ['svm','ann']:
        name=f'{family}_optimisation_results.json'; d=read(name)
        if d is not None:
            if not d['executed'] or d['cv_fits']!=200: raise ValueError('Incomplete optimisation')
            df=pd.DataFrame(d['cv_results']); df.to_csv(tables/f'{family}_optimisation.csv',index=False)
            fig,ax=plt.subplots(figsize=(8,4.5)); ax.plot(np.arange(1,len(df)+1),df.mean_test_score*100,'o'); ax.set(title=f'{family.upper()} optimisation candidates',xlabel='Candidate',ylabel='Mean CV Macro F1 (%)'); save(fig,f'{family}_optimisation',name)
    name='independent_test_results.json'; d=read(name)
    if d is not None:
        rows=[dict(model=m,**{k:d['models'][m][k] for k in ['accuracy','macro_precision','macro_recall','macro_f1','generalisation_gap']}) for m in NAMES]; pd.DataFrame(rows).to_csv(tables/'independent_test.csv',index=False)
        bars([r['macro_f1']*100 for r in rows],'independent_f1','Independent test performance','Macro F1 (%)',name)
        bars([r['generalisation_gap']*100 for r in rows],'generalisation_gap','CV minus independent test','Difference (percentage points)',name)
        for m in NAMES:
            cm=np.array(d['models'][m]['confusion_matrix']); fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
            for i,j in np.ndindex(cm.shape): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
            ax.set(title=m.replace('_',' ').title(),xlabel='Predicted class',ylabel='Actual class',xticks=range(6),yticks=range(6),xticklabels=range(1,7),yticklabels=range(1,7)); ax.grid(False); save(fig,m+'_confusion',name)
    name='participant_results.csv'; df=read(name)
    if df is not None:
        df.to_csv(tables/name,index=False); fig,ax=plt.subplots(figsize=(8,4.5))
        for m,c,l in zip(NAMES,COLORS,LABELS):
            s=df[df.model==m].sort_values('participant'); ax.plot([f"P{int(p):02d}" for p in s.participant],s.macro_f1*100,marker='o',color=c,label=l)
        ax.set(title='Unseen participant performance',xlabel='Participant ID',ylabel='Macro F1 (%)'); ax.legend(); save(fig,'participant_performance',name)
    name='noise_summary.json'; d=read(name)
    if d is not None:
        rows=[]; fig,ax=plt.subplots(figsize=(8,4.5))
        for m,c,l in zip(NAMES,COLORS,LABELS):
            p=pd.DataFrame(d['models'][m]['levels']); ax.errorbar(p.sigma,p['mean']*100,yerr=p['std']*100,marker='o',color=c,label=l); rows.extend(dict(model=m,**r) for r in p.to_dict('records'))
        pd.DataFrame(rows).to_csv(tables/'noise_summary.csv',index=False); ax.set(title='Noise robustness',xlabel='Gaussian noise standard deviation',ylabel='Macro F1 (%)'); ax.legend(); save(fig,'noise_robustness',name)
    name='efficiency_summary.json'; d=read(name)
    if d is not None:
        for op in ['training','inference']:
            bars([d['models'][m][op]['mean_seconds'] for m in NAMES],op+'_time',op.title()+' time','Seconds',name,[d['models'][m][op]['std_seconds'] for m in NAMES])
    name='per_class_results.csv'; df=read(name)
    if df is not None:
        df.to_csv(tables/name,index=False); fig,ax=plt.subplots(figsize=(9,4.5)); x=np.arange(6)
        for i,(m,c,l) in enumerate(zip(NAMES,COLORS,LABELS)):
            s=df[df.model==m].sort_values('label'); ax.bar(x+(i-1.5)*.19,s.f1*100,.19,color=c,label=l)
        ax.set(title='Activity-specific performance',ylabel='F1 (%)',xticks=x,xticklabels=['Walk','Upstairs','Downstairs','Sit','Stand','Lay']); ax.legend(); save(fig,'per_class_f1',name)
    name='statistical_results.csv'; df=read(name)
    if df is not None:
        df.to_csv(tables/name,index=False); fig,ax=plt.subplots(figsize=(8,4.5)); y=np.arange(len(df)); ax.hlines(y,df.ci_lower*100,df.ci_upper*100); ax.plot(df.mean_difference*100,y,'o'); ax.axvline(0,color='grey'); ax.set(title='Paired differences with 95% bootstrap intervals',xlabel='Macro F1 difference (percentage points)',yticks=y,yticklabels=df.comparison); save(fig,'confidence_intervals',name)
    pd.DataFrame(manifest,columns=['file','source','sha256']).to_csv(tables/'generated_figure_manifest.csv',index=False)
    print(f'Generated {len(manifest)} figure files; pending inputs: {missing}')
    return manifest,missing
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); a=p.parse_args()
    if a.run: generate(ROOT)
