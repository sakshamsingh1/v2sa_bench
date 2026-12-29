import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path

from v2sa.io import read_records, write_tsv
from v2sa.metrics import score, summarize
from v2sa.sync import window_starts
from v2sa.video import crop_box
from v2sa.models import separation_seed, seed_everything


def clip(vid, sources):
    return {'vid': vid, 'metric': 'temporal_multi', 'sources': [
        {'id': str(i), 'label': 'guitar', 'pred_classes': ['guitar', 'piano', 'flute', 'cello', 'drums'], 'desync_s': offset}
        for i, offset in enumerate(sources)]}


class TemporalScoring(unittest.TestCase):
    def test_source_seed_controls_candidate_noise_and_reranker_random_crops(self):
        import random
        import numpy as np
        import torch
        seed = separation_seed(42, ['gt', 'clip', '0'], 'playing guitar')
        seed_everything(seed)
        expected = (random.random(), np.random.randint(0, 1921, size=4).tolist(), torch.rand(4).tolist())
        seed_everything(123)
        random.random(); np.random.rand(100); torch.rand(100)
        seed_everything(seed)
        actual = (random.random(), np.random.randint(0, 1921, size=4).tolist(), torch.rand(4).tolist())
        self.assertEqual(actual, expected)

    def test_separation_seed_is_per_source_and_keeps_reference_namespace(self):
        import hashlib
        key = ['gt', 'clip', 'guitar']
        expected = int.from_bytes(hashlib.sha256(b'gt|clip|guitar|playing guitar').digest()[:4], 'little')
        self.assertEqual(separation_seed(42, key, 'playing guitar'), expected)
        self.assertNotEqual(separation_seed(43, key, 'playing guitar'), expected)
        self.assertNotEqual(separation_seed(42, ['gt', 'other', 'guitar'], 'playing guitar'), expected)

    def test_dash_ids_and_input_errors_do_not_receive_scores(self):
        from v2sa.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'metadata').mkdir()
            (root / 'metadata/single_source.tsv').write_text('vid\tsem_class\n-a\t["guitar"]\n-b\t["guitar"]\n')
            config, output = root / 'models.json', root / 'results'
            config.write_text('{}')
            argv = ['evaluate_2ch.py', '--data-root', str(root), '--metrics', 'semantic_single',
                    '--model-config', str(config), '--output', str(output), '--sample=-a', '--sample=-b']
            with patch('sys.argv', argv), self.assertRaises(SystemExit):
                main()
            self.assertEqual(json.loads((output / 'run.json').read_text())['selected_clips'], 2)
            self.assertTrue((output / 'failures.tsv').is_file())
            self.assertFalse((output / 'summary.tsv').exists())

    def test_semantic_miss_is_not_an_execution_error(self):
        row = clip('a', [.2, .1])
        row['sources'][1]['pred_classes'][0] = 'trumpet'
        row['sources'][1].pop('desync_s')
        self.assertEqual(score(row, {})['score'], .5)
        row['sources'][0].pop('desync_s')
        with self.assertRaises(ValueError):
            score(row, {})

    def test_threshold_and_nonfinite_offsets(self):
        self.assertEqual(score(clip('a', [.7, .70000001]), {})['score'], 1)
        self.assertEqual(score(clip('a', [.8, .9]), {})['score'], 0)
        for offset in (-.1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                score(clip('a', [offset, .2]), {})

    def test_video_weighting_and_conditional_diagnostic(self):
        a, b = score(clip('a', [.1, .8]), {}), score(clip('b', [.1, .1, .1]), {})
        row = summarize([a, b])[0]
        self.assertEqual(row['score'], .75)
        self.assertEqual(row['conditional_sync_percent'], 75)

    def test_padding_and_boundary_windows(self):
        self.assertEqual(window_starts(2), [0.])
        self.assertEqual(window_starts(4.8), [0.])
        self.assertEqual(window_starts(10), [0., 5.2])
        for duration in (0, -1, float('nan')):
            with self.assertRaises(ValueError):
                window_starts(duration)

    def test_crop_includes_both_margins_and_even_dimensions(self):
        self.assertEqual(crop_box((20, 20, 30, 30), (100, 100)), (15, 15, 35, 35))
        box = crop_box((0, 0, 17, 15), (20, 20))
        self.assertEqual((box[2] - box[0]) % 2, 0)
        self.assertEqual((box[3] - box[1]) % 2, 0)

    def test_temporal_mapping_and_replacement_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'temporal'
            (root / 'metadata').mkdir(parents=True)
            row = {'vid': 'a', 'class': '["acoustic guitar", "violin"]',
                   'sem_class': '["guitar", "violin"]', 'mask_class': '["guitar", "violin"]'}
            # Dataset TSV uses unquoted JSON cells, as in semantics.
            (root / 'metadata/multi_source.tsv').write_text('\t'.join(row) + '\n' + '\t'.join(row.values()) + '\n')
            record = read_records(root, ['temporal_multi'], root / 'predictions')[0]
            self.assertEqual(record['sources'][0]['id'], 'guitar')
            self.assertEqual(record['sources'][1]['mask'], str((root / 'metadata/masks/a.zip').resolve()))
            self.assertEqual(record['sources'][1]['mask_prefix'], 'violin')
            self.assertEqual(record['audio_origin'], 'replacement')
            row['mask_class'] = '["guitar"]'
            (root / 'metadata/multi_source.tsv').write_text('\t'.join(row) + '\n' + '\t'.join(row.values()) + '\n')
            with self.assertRaises(ValueError):
                read_records(root, ['temporal_multi'])

    def test_mixed_dimension_outputs_and_all_miss_condition(self):
        row = clip('a', [.2, .3])
        for source in row['sources']:
            source['pred_classes'][0] = 'trumpet'
        result = summarize([score(row, {})])[0]
        self.assertEqual(result['score'], 0)
        self.assertIsNone(result['conditional_sync_percent'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.tsv'
            write_tsv(path, [{'metric': 'semantic_single', 'score': 1}, result])
            self.assertIn('conditional_sync_percent', path.read_text().splitlines()[0])


if __name__ == '__main__':
    unittest.main()
