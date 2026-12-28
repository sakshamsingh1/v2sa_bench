import tempfile
import unittest
from pathlib import Path

from v2sa.io import read_records
from v2sa.metrics import score, summarize


def record(metric='semantic_single', labels=('guitar',)):
    return {'vid': 'clip', 'metric': metric,
            'sources': [{'id': str(i), 'label': label,
                         'pred_classes': ['piano', 'cello', 'flute', 'drums', label]}
                        for i, label in enumerate(labels)]}


class SemanticScoring(unittest.TestCase):
    def test_top_five_and_equivalent_labels(self):
        row = record()
        row['sources'][0]['pred_classes'][-1] = 'bass guitar'
        self.assertEqual(score(row, {})['score'], 0)
        self.assertEqual(score(row, {'guitar': ['bass guitar']})['score'], 1)
        row['sources'][0]['pred_classes'].append('guitar')
        self.assertEqual(score(row, {})['score'], 0)

    def test_multi_source_is_averaged_within_clip(self):
        a = record('semantic_multi', ('guitar', 'violin'))
        a['sources'][1]['pred_classes'][-1] = 'trumpet'
        b = record('semantic_multi', ('guitar', 'violin', 'accordion'))
        b['vid'] = 'other'
        a, b = score(a, {}), score(b, {})
        self.assertEqual(a['score'], .5)
        self.assertEqual(summarize([a, b])[0]['score'], .75)

    def test_missing_or_duplicate_predictions_fail(self):
        row = record()
        row['sources'][0].pop('pred_classes')
        with self.assertRaises(KeyError):
            score(row, {})
        row['sources'][0]['pred_classes'] = ['guitar'] * 5
        with self.assertRaises(ValueError):
            score(row, {})

    def test_source_count_validation(self):
        with self.assertRaises(ValueError):
            score(record('semantic_multi'), {})
        with self.assertRaises(ValueError):
            score(record('semantic_single', ('guitar', 'violin')), {})

    def test_soundscape_top_three(self):
        row = {'vid': 'clip', 'metric': 'soundscape', 'scene': 'bus',
               'scene_predictions': ['park', 'airport', 'bus', 'metro', 'tram']}
        self.assertEqual(score(row, {})['score'], 1)
        row['scene_predictions'] = ['park', 'airport', 'metro', 'bus', 'tram']
        self.assertEqual(score(row, {})['score'], 0)

    def test_released_tsv_selection_and_replacement_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'metadata').mkdir()
            path = root / 'metadata/single_source.tsv'
            path.write_text('vid\tclass\tsem_class\na\tbaby laughter\t["laughing"]\nb\tdog barking\t["dog"]\n')
            rows = read_records(root, ['semantic_single'], root / 'predictions', ['a'])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['sources'][0]['label'], 'laughing')
            self.assertEqual(rows[0]['audio'], str((root / 'predictions/a.wav').resolve()))
            with self.assertRaises(ValueError):
                read_records(root, ['semantic_single'], sample=['absent'])


if __name__ == '__main__':
    unittest.main()
