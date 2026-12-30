"""Master experiment runner. Developed with ChatGPT assistance."""
import argparse, hashlib, json, subprocess, sys, datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'UCI_HAR_Feature_Names_Fixed (2).zip'
SHA='6b7d13c6fd0bf1f4eba644444bb772e6a48bb7a7f1595ff8c1d40d216ed1e4a7'
STAGES=[('svm_optimisation',['svm_optimisation_results.json'],['svm_optimised_model.joblib']),('ann_optimisation',['ann_optimisation_results.json'],['ann_optimised_model.joblib']),('independent_test',['independent_test_results.json','independent_test_predictions.csv'],[]),('participant_generalisation',['generalisation_results.json','participant_results.csv'],[]),('noise_robustness',['noise_summary.json','noise_results.csv'],[]),('computational_efficiency',['efficiency_summary.json','efficiency_results.csv'],[]),('per_class_analysis',['classification_reports.json','per_class_results.csv','misclassification_pairs.csv'],[]),('statistical_analysis',['statistical_results.csv','confidence_intervals.json','effect_sizes.csv'],[]),('generate_figures',[],[])]
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def baseline_ok(f):
    try:
        b=read(ROOT/'results'/f'{f}_baseline_results.json'); e=read(ROOT/'results'/f'{f}_export_results.json')
        return b['trained'] and len(b['folds'])==5 and b['dataset_sha256']==e['dataset_sha256']==SHA and digest(ROOT/'models'/f'{f}_baseline_model.joblib')==e['model_sha256']
    except (OSError,ValueError,KeyError): return False
def complete(stage):
    name,results,models=stage
    if name=='generate_figures': return False # regenerate from current inputs
    try:
        for n in results:
            p=ROOT/'results'/n
            if not p.is_file() or not p.stat().st_size: return False
            if p.suffix=='.json':
                d=read(p)
                if isinstance(d,dict) and d.get('dataset_sha256',SHA)!=SHA: return False
                if name.endswith('_optimisation') and (not d['executed'] or d['cv_fits']!=200 or len(d['fold_records'])!=200): return False
        return all((ROOT/'models'/n).stat().st_size>0 for n in models)
    except (OSError,ValueError,KeyError,TypeError): return False
def plan(force=False):
    dirty=force; out=[]
    for s in STAGES:
        dirty=dirty or not complete(s)
        out.append((s,dirty))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    for flag in ('status','pending','all','dry-run'): g.add_argument('--'+flag,action='store_true')
    a=p.parse_args(); valid=digest(DATA)==SHA
    bases={f:baseline_ok(f) for f in ('svm','ann')}
    print('Dataset:', 'PASS' if valid else 'FAIL',flush=True)
    for f,ok in bases.items(): print(f'{f} baseline: '+('PASS' if ok else 'MISSING/INVALID'),flush=True)
    schedule=plan(a.all)
    for i,(s,run) in enumerate(schedule,1): print(f'{i}/{len(schedule)} {s[0]}: '+('RUN' if run else 'SKIP'),flush=True)
    if not valid or not all(bases.values()): return 2
    if a.status or a.dry_run: return 0
    (ROOT/'logs').mkdir(exist_ok=True)
    log=ROOT/'logs'/('runner_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')
    with log.open('w',encoding='utf-8') as f:
        for i,(s,run) in enumerate(schedule,1):
            if not run: continue
            cmd=[sys.executable,'-u',str(ROOT/'experiments'/f'{s[0]}.py'),'--run']
            print(f'[{i}/{len(schedule)}] {s[0]}',flush=True)
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as proc:
                try:
                    for line in proc.stdout: print(line,end='',flush=True); f.write(line); f.flush()
                    code=proc.wait()
                except KeyboardInterrupt:
                    proc.terminate(); proc.wait(); return 130
            if code or (s[0]!='generate_figures' and not complete(s)):
                print('STOP: failed or incomplete stage '+s[0],flush=True); return code or 1
    return 0
if __name__=='__main__': sys.exit(main())
