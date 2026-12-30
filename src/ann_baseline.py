"""HAR ANN baseline. AI-assisted source code (OpenAI ChatGPT), 2026.
Review and cite AI assistance in the assessment. Independent test data is not used.
"""
import argparse
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import warnings
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

SEED = 42
LABELS = list(range(1, 7))

def load_training(path):
    with zipfile.ZipFile(path) as archive:
        root = 'UCI HAR Dataset/'
        x = np.loadtxt(archive.open(root + 'train/X_train.txt'))
        y = np.loadtxt(archive.open(root + 'train/y_train.txt'))
        groups = np.loadtxt(archive.open(root + 'train/subject_train.txt'))
        names = [line.decode().strip().split(maxsplit=1)[1] for line in archive.open(root + 'features.txt') if line.strip()]
    if x.shape != (7352, 561) or y.shape != (7352,) or groups.shape != (7352,):
        raise ValueError('Unexpected dataset dimensions')
    if not all(np.isfinite(a).all() for a in (x, y, groups)):
        raise ValueError('Non-finite data')
    if not np.all(y == y.astype(int)) or not np.all(groups == groups.astype(int)):
        raise ValueError('Non-integer labels or groups')
    if set(y) != set(LABELS) or len(set(groups)) != 21 or len(names) != 561 or len(set(names)) != 561:
        raise ValueError('Unexpected labels, groups or feature names')
    return x, y.astype(int), groups.astype(int)

def build_model():
    return Pipeline([('scaler', StandardScaler()), ('model', MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', alpha=0.0001, batch_size='auto', learning_rate='constant', learning_rate_init=0.001, max_iter=200, random_state=SEED, early_stopping=False, shuffle=True, tol=0.0001, n_iter_no_change=10))])

def make_folds(x, y, groups):
    folds = list(GroupKFold(n_splits=5).split(x, y, groups))
    coverage = np.zeros(len(y), dtype=int)
    for tr, va in folds:
        if set(groups[tr]) & set(groups[va]) or set(y[tr]) != set(LABELS) or set(y[va]) != set(LABELS):
            raise ValueError('Invalid fold')
        coverage[va] += 1
    if not np.all(coverage == 1):
        raise ValueError('Invalid validation coverage')
    return folds

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('UCI_HAR_Feature_Names_Fixed (2).zip'))
    parser.add_argument('--output', type=Path, default=Path('ann_baseline_results.json'))
    parser.add_argument('--train', action='store_true', help='Run five-fold baseline training; otherwise validate configuration only')
    args = parser.parse_args()
    x, y, groups = load_training(args.dataset)
    model = build_model()
    folds = make_folds(x, y, groups)
    with args.dataset.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    result = {'experiment': 'EXP02', 'dataset_sha256': digest, 'python': platform.python_version(), 'platform': platform.platform(), 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'seed': SEED, 'threads': 1, 'model_parameters': model['model'].get_params(), 'folds': [], 'trained': args.train}
    for i, (tr, va) in enumerate(folds, 1):
        row = {'fold': i, 'training_samples': len(tr), 'validation_samples': len(va), 'validation_participants': np.unique(groups[va]).tolist()}
        if args.train:
            estimator = clone(model)
            with threadpool_limits(limits=1):
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always', ConvergenceWarning)
                    start = time.perf_counter(); estimator.fit(x[tr], y[tr]); row['training_seconds'] = time.perf_counter() - start
                fitted = estimator['model']
                row.update(iterations=int(fitted.n_iter_), loss_curve=[float(v) for v in fitted.loss_curve_], final_loss=float(fitted.loss_), convergence_warnings=[str(w.message) for w in captured if issubclass(w.category, ConvergenceWarning)])
                start = time.perf_counter(); pred = estimator.predict(x[va]); row['inference_seconds'] = time.perf_counter() - start
            row.update(accuracy=accuracy_score(y[va], pred), macro_precision=precision_score(y[va], pred, labels=LABELS, average='macro', zero_division=0), macro_recall=recall_score(y[va], pred, labels=LABELS, average='macro', zero_division=0), macro_f1=f1_score(y[va], pred, labels=LABELS, average='macro', zero_division=0), confusion_matrix=confusion_matrix(y[va], pred, labels=LABELS).tolist())
        result['folds'].append(row)
    if args.train:
        result['summary'] = {k: {'mean': float(np.mean([r[k] for r in result['folds']])), 'std': float(np.std([r[k] for r in result['folds']]))} for k in ('accuracy','macro_precision','macro_recall','macro_f1','training_seconds','inference_seconds')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
