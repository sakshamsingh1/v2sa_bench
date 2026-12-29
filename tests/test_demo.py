import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from demo import SampleDemo, run_sample


class DemoSeedCache(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / 'temporal'
        for folder in ('metadata/masks', 'media/videos', 'media/audios/gt'):
            (self.data / folder).mkdir(parents=True)
        (self.data / 'metadata/sustained.tsv').write_text(
            'vid\tsem_class\nclip\t["guitar"]\nother\t["guitar"]\n')
        for vid in ('clip', 'other'):
            (self.data / 'media/videos' / f'{vid}.mp4').write_bytes(b'identical video')
            (self.data / 'metadata/masks' / f'{vid}.zip').write_bytes(b'identical masks')
            sf.write(self.data / 'media/audios/gt' / f'{vid}.wav', np.zeros((100, 2)), 16000)
        self.config = self.root / 'models.json'
        self.config.write_text('{}')
        self.engine = self.engine_for('clip')

    def engine_for(self, vid):
        return SampleDemo(self.data, self.config, self.root / 'cache', sample=vid,
                          task='sustained', dimension='temporal')

    @staticmethod
    def infer(records, output, config, seed):
        for record in records:
            for source in record['sources']:
                source.update(pred_classes=['guitar', 'piano', 'flute', 'cello', 'drums'], desync_s=.2)

    def evaluate(self, seed=None, engine=None):
        engine = engine or self.engine
        return engine.evaluate(str(engine.video), str(engine.audio), engine.labels, seed=seed)

    def test_seed_reaches_evaluator_and_has_separate_cache(self):
        with patch('v2sa.inference.infer', side_effect=self.infer) as infer:
            first, cached = self.evaluate()
            self.assertFalse(cached)
            self.assertEqual(infer.call_args.args[-1], 42)
            self.assertTrue(self.evaluate(42)[1])
            changed, cached = self.evaluate(43)
            self.assertFalse(cached)
            self.assertEqual(infer.call_args.args[-1], 43)
            self.assertNotEqual(first['cache_key'], changed['cache_key'])
            self.assertTrue(self.evaluate(42)[1])
            self.assertEqual(infer.call_count, 2)
            self.assertEqual(self.engine.seed, 42)
            summary, _ = run_sample(self.engine, str(self.engine.video), str(self.engine.audio), self.engine.labels, 43)
            self.assertIn('Seed 43', summary)
            self.assertIn('Cached', summary)

    def test_identical_media_with_different_source_seed_keys_cannot_share_cache(self):
        with patch('v2sa.inference.infer', side_effect=self.infer) as infer:
            first, _ = self.evaluate()
            other, cached = self.evaluate(engine=self.engine_for('other'))
            self.assertFalse(cached)
            self.assertNotEqual(first['cache_key'], other['cache_key'])
            self.assertEqual(infer.call_count, 2)

    def test_invalid_seed_does_not_start_inference(self):
        with patch('v2sa.inference.infer') as infer:
            for seed in (-1, .5, float('nan'), float('inf'), 2**32, True):
                with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, 'Seed must'):
                    self.evaluate(seed)
            infer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
