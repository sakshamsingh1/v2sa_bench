import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from v2sa.io import read_records
from v2sa.inference import infer
from v2sa.metrics import dimension, reverb_class, score, summarize


def record(vid='clip', rt60=.6, target='high', hit=True):
    return {'vid': vid, 'metric': 'acoustics_reverb', 'reverb_class': target,
            'sources': [{'id': '0', 'label': 'man speaking', 'rt60_s': rt60,
                         'pred_classes': ['guitar', 'piano', 'flute', 'cello', 'man speaking' if hit else 'drums']}]}


class Reverberation(unittest.TestCase):
    def test_strict_boundaries_and_invalid_estimates(self):
        for value, expected in [(0, 'dry'), (.299999, 'dry'), (.3, 'uncertain'),
                                (.4, 'uncertain'), (.5, 'uncertain'), (.500001, 'high')]:
            self.assertEqual(reverb_class(value), expected)
        for value in (-.1, float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError): reverb_class(value)

    def test_semantics_gates_joint_but_not_raw_reverberation(self):
        results = [score(record('pass'), {}), score(record('miss', hit=False), {}),
                   score(record('uncertain', rt60=.4), {})]
        self.assertEqual([r['score'] for r in results], [1, 0, 0])
        row = summarize(results)[0]
        self.assertAlmostEqual(row['percent'], 100/3)
        self.assertAlmostEqual(row['reverb_percent'], 200/3)
        self.assertAlmostEqual(row['semantic_percent'], 200/3)
        self.assertEqual(row['conditional_reverb_percent'], 50)
        self.assertIsNone(summarize([score(record(hit=False), {})])[0]['conditional_reverb_percent'])
        with self.assertRaises(ValueError): score(record(target='uncertain'), {})

    def test_metadata_routes_acoustics_and_retains_fixed_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'acoustics'; (root/'metadata').mkdir(parents=True)
            path = root/'metadata/reverberation.tsv'
            path.write_text('vid\tsem_class\treverb_class\nclip\t["man speaking"]\tdry\n')
            row = read_records(Path(tmp), ['acoustics_reverb'], Path(tmp)/'pred')[0]
            self.assertEqual(dimension(row['metric']), 'acoustics')
            self.assertEqual(row['reverb_class'], 'dry')
            self.assertEqual(row['audio'], str(Path(tmp)/'pred/clip.wav'))
            self.assertNotIn('mask', row['sources'][0])
            path.write_text(path.read_text().replace('\tdry\n', '\tuncertain\n'))
            with self.assertRaises(ValueError): read_records(root, ['acoustics_reverb'])

    def test_inference_has_no_separation_and_berp_receives_native_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path = root/'input.wav'
            sf.write(path, np.column_stack([np.ones(100)*.6, np.ones(100)*.2]), 16000, subtype='FLOAT')
            row = record(); row.update(audio=str(path), video='clip.mp4')
            requests = []
            def worker(task, items, config, output, seed):
                if not items: return []
                requests.append(task)
                if task == 'semantic':
                    audio, _ = sf.read(items[0]['audio']); np.testing.assert_allclose(audio, .4)
                    return [{'pred_classes': row['sources'][0].get('pred_classes', []) or ['man speaking', 'guitar', 'piano', 'flute', 'cello']}]
                self.assertEqual(task, 'reverb'); self.assertEqual(items, [{'audio': str(path)}])
                return [{'rt60_s': .6}]
            with patch('v2sa.inference.run_model', side_effect=worker): infer([row], root/'run', {}, 42)
            self.assertEqual(requests, ['semantic', 'reverb'])
            self.assertNotIn('source_audio', row['sources'][0])
            self.assertEqual(row['sources'][0]['rt60_s'], .6)

    def test_berp_normalizes_before_twenty_second_truncation_and_rejects_silence(self):
        import torch
        from v2sa.reverb import ReverberationEstimator
        engine = ReverberationEstimator.__new__(ReverberationEstimator)
        engine.device = 'cpu'
        captured = []
        engine.mfcc = lambda audio: (captured.append(audio.clone()) or audio[None])
        engine.model = lambda features: {'tr_hat': torch.tensor([.2, .4])}
        audio = torch.ones((2, 320016))*.4
        audio[:, -1] = 2
        with patch('torchaudio.load', return_value=(audio, 16000)):
            self.assertAlmostEqual(engine({'audio': 'native.wav'})['rt60_s'], .3, places=6)
        self.assertEqual(captured[0].shape, (320000,))
        self.assertTrue(torch.allclose(captured[0], torch.full((320000,), .2)))
        with patch('torchaudio.load', return_value=(torch.zeros((1, 100)), 16000)):
            with self.assertRaisesRegex(ValueError, 'non-silent'): engine({'audio': 'silent.wav'})

    def test_demo_target_is_fixed_and_separates_cache_entries(self):
        from demo import SampleDemo
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'acoustics'
            for folder in ('metadata', 'media/videos', 'media/audios/gt'): (root/folder).mkdir(parents=True)
            meta = root/'metadata/reverberation.tsv'
            meta.write_text('vid\tsem_class\treverb_class\nclip\t["man speaking"]\thigh\n')
            (root/'media/videos/clip.mp4').write_bytes(b'video')
            sf.write(root/'media/audios/gt/clip.wav', np.ones((100, 2))*.2, 16000)
            def engine(): return SampleDemo(root, None, Path(tmp)/'cache', sample='clip', task='reverberation', dimension='acoustics')
            def worker(rows, *args): rows[0]['sources'][0].update(record()['sources'][0])
            first = engine()
            with patch('v2sa.inference.infer', side_effect=worker):
                a, cached = first.evaluate(str(first.video), str(first.audio), first.labels)
                self.assertFalse(cached)
                self.assertTrue(first.evaluate(str(first.video), str(first.audio), first.labels)[1])
                meta.write_text(meta.read_text().replace('\thigh\n', '\tdry\n'))
                second = engine()
                b, cached = second.evaluate(str(second.video), str(second.audio), second.labels)
                self.assertFalse(cached); self.assertNotEqual(a['cache_key'], b['cache_key'])
                self.assertEqual(b['result']['score'], 0)

    def test_view_has_one_shared_player_and_clip_level_thresholds(self):
        from demo import reverb_view
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'audio.wav'; sf.write(path, np.ones((100, 2))*.2, 100)
            row = record(rt60=.4); row.update(audio=str(path), video='video.mp4')
            before = copy.deepcopy(row)
            class Video:
                streams = SimpleNamespace(video=[SimpleNamespace(duration=1, time_base=1)])
                def __enter__(self): return self
                def __exit__(self, *args): pass
            with patch('av.open', return_value=Video()): rendered = reverb_view(row, score(row, {}))
            self.assertEqual(rendered.count('<audio '), 1)
            self.assertEqual(rendered.count('<video '), 1)
            self.assertIn('video muted playsinline', rendered)
            self.assertIn('Uncertain 0.3–0.5 s', rendered)
            self.assertIn('One RT60 estimate describes the clip', rendered)
            self.assertIn('data-spatial-seek', rendered)
            self.assertEqual(row, before)


if __name__ == '__main__': unittest.main()
