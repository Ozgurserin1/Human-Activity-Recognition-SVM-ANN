"""Read-only release checks; AI-assisted (OpenAI ChatGPT), 2026."""
import csv
import hashlib
import json
import unittest
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'UCI_HAR_Feature_Names_Fixed (2).zip'
LABELS = list(range(1, 7))
MODELS = ('svm_baseline', 'svm_optimised', 'ann_baseline', 'ann_optimised')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class ReleaseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / 'results/independent_test_results.json').read_text())
        with zipfile.ZipFile(DATA) as z:
            cls.splits = {s: [np.loadtxt(z.open(f'UCI HAR Dataset/{s}/{n}_{s}.txt'))
                              for n in ('X', 'y', 'subject')] for s in ('train', 'test')}
        with (ROOT / 'results/independent_test_predictions.csv').open(newline='') as f:
            cls.rows = list(csv.DictReader(f))

    def test_dataset_hash(self):
        self.assertEqual(digest(DATA), self.report['dataset_sha256'])

    def test_dataset_shapes_and_values(self):
        for split, count in [('train', 7352), ('test', 2947)]:
            with self.subTest(split=split):
                x, y, g = self.splits[split]
                self.assertEqual(x.shape, (count, 561))
                self.assertEqual(y.shape, (count,))
                self.assertEqual(g.shape, (count,))
                self.assertTrue(all(np.isfinite(a).all() for a in (x, y, g)))
                self.assertEqual(set(y), set(LABELS))

    def test_participant_separation(self):
        train, test = (set(self.splits[s][2]) for s in ('train', 'test'))
        self.assertEqual((len(train), len(test)), (21, 9))
        self.assertFalse(train & test)

    def test_prediction_records(self):
        self.assertEqual(len(self.rows), 11788)
        self.assertEqual(set(r['model'] for r in self.rows), set(MODELS))
        _, y, g = self.splits['test']
        for name in MODELS:
            with self.subTest(model=name):
                rows = self.model_rows(name)
                self.assertEqual([int(r['sample_index']) for r in rows], list(range(2947)))
                np.testing.assert_array_equal([int(r['actual']) for r in rows], y)
                np.testing.assert_array_equal([int(r['participant']) for r in rows], g)
                self.assertTrue(set(int(r['predicted']) for r in rows) <= set(LABELS))

    def model_rows(self, name):
        return sorted((r for r in self.rows if r['model'] == name), key=lambda r: int(r['sample_index']))

    def test_saved_metrics(self):
        _, y, _ = self.splits['test']
        for name in MODELS:
            with self.subTest(model=name):
                p = [int(r['predicted']) for r in self.model_rows(name)]
                saved = self.report['models'][name]
                self.assertAlmostEqual(accuracy_score(y, p), saved['accuracy'], places=12)
                self.assertAlmostEqual(f1_score(y, p, labels=LABELS, average='macro'), saved['macro_f1'], places=12)
                np.testing.assert_array_equal(confusion_matrix(y, p, labels=LABELS), saved['confusion_matrix'])

    def test_model_hashes_and_predictions(self):
        x, _, _ = self.splits['test']
        for name in MODELS:
            with self.subTest(model=name):
                path = ROOT / 'models' / f'{name}_model.joblib'
                self.assertEqual(digest(path), self.report['models'][name]['model_sha256'])
                # Only load trusted, locally produced model artifacts after hash verification.
                with threadpool_limits(limits=1):
                    p = joblib.load(path).predict(x)
                np.testing.assert_array_equal(p, [int(r['predicted']) for r in self.model_rows(name)])

    def test_figure_manifest(self):
        with (ROOT / 'tables/generated_figure_manifest.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 45)
        self.assertEqual({r['file'] for r in rows}, {p.name for p in (ROOT / 'figures').iterdir() if p.is_file()})
        for row in rows:
            with self.subTest(file=row['file']):
                self.assertEqual(digest(ROOT / 'figures' / row['file']), row['sha256'])


if __name__ == '__main__':
    unittest.main()
