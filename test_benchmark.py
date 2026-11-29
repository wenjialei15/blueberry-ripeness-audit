import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from berries import Example, split
from evaluate import match


class BenchmarkTest(unittest.TestCase):
    def test_matching_credits_each_target_once(self):
        prediction = np.array([[0, 0, 4, 4], [0, 0, 4, 4], [10, 10, 13, 13]])
        target = np.array([[0, 0, 4, 4], [10, 10, 13, 13]])
        self.assertEqual(match(prediction, target).tolist(), [0, -1, 1])

    def test_source_and_neighbour_blocks_are_intact(self):
        labels = [Example(f'MSState_{i:04d}', Path(), i * 17, str(i), Path()) for i in range(1, 21)]
        labels.append(Example('MSU_Josh_Cropped_0001', Path(), 42, 'source', Path()))
        groups = split(labels)
        membership = {item.identifier: mode for mode, subsets in groups.items() for group in subsets for item in group}
        self.assertEqual(len(membership), len(labels))
        self.assertEqual(membership['MSState_0001'], membership['MSState_0005'])
        self.assertEqual(membership['MSU_Josh_Cropped_0001'], 'source_check')

    def test_public_tables_and_artifacts_reconcile(self):
        root = Path(__file__).parent
        report = json.loads((root / 'docs' / 'results.json').read_bytes())
        manifest = json.loads((root / 'split.json').read_bytes())
        self.assertEqual(Counter(item['split'] for item in manifest.values()),
                         {key: item['images'] for key, item in report['split'].items()})
        self.assertEqual(sum(item['fruits'] for item in report['split'].values()), 17955)
        self.assertEqual({item['id'] for item in report['images']},
                         {key for key, item in manifest.items() if item['split'] == 'test'})
        for method, metrics in report['summary'].items():
            errors = [abs(row[method]['error_pp']) for row in report['images'] if row[method]['error_pp'] is not None]
            self.assertAlmostEqual(metrics['mae_pp'], sum(errors) / len(errors))
            self.assertTrue(all(metrics['class_totals']))
        data = (root / 'docs' / 'data.js').read_text(encoding='utf-8').strip()
        self.assertEqual(json.loads(data.removeprefix('const STUDY_DATA = ').removesuffix(';')), report)
        self.assertTrue(all((root / 'docs' / case['file']).is_file() for case in report['cases']))
