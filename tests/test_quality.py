import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from v2sa.inference import infer
from v2sa.io import read_records
from v2sa.metrics import dimension, score, summarize
from v2sa.models import predict_items
from v2sa.quality import QualityEstimator


def record(vid='clip', pq=6.3):
    return {'vid': vid, 'metric': 'perceptual_quality', 'pq': pq, 'sources': []}


class Quality(unittest.TestCase):
    def test_raw_scores_and_mixed_summaries_have_correct_units(self):
        a, b = score(record('a', 8.2), {}), score(record('b', 3.8), {})
        scene = {'vid': 'scene', 'metric': 'soundscape', 'score': 1, 'sources': []}
        rows = {r['metric']: r for r in summarize([a, b, scene])}
        self.assertEqual(rows['perceptual_quality'], {'metric': 'perceptual_quality', 'clips': 2, 'score': 6., 'unit': 'PQ'})
        self.assertEqual(rows['soundscape']['percent'], 100)
        for value in (float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError): score(record(pq=value), {})

    def test_id_only_metadata_and_prediction_audio_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'perceptual_quality'; (root/'metadata').mkdir(parents=True)
            (root/'metadata/quality.tsv').write_text('vid\n-clip\nother\n')
            row = read_records(Path(tmp), ['perceptual_quality'], Path(tmp)/'pred', sample=['-clip'])[0]
            self.assertEqual(dimension(row['metric']), 'perceptual_quality')
            self.assertEqual(row['sources'], [])
            self.assertEqual(row['audio'], str(Path(tmp)/'pred/-clip.wav'))
            with self.assertRaises(ValueError): read_records(root, ['perceptual_quality'], sample=['missing'])

    def test_inference_uses_only_quality_and_retains_native_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); path = root/'native.wav'
            sf.write(path, np.ones((100, 2))*.2, 16000)
            row = record(); row.update(audio=str(path), video='clip.mp4')
            requests = []
            def worker(task, items, config, output, seed):
                if not items: return []
                requests.append(task)
                self.assertEqual(items, [{'audio': str(path)}])
                return [{'pq': 6.3}]
            with patch('v2sa.inference.run_model', side_effect=worker): infer([row], root/'run', {'quality': {}}, 42)
            self.assertEqual(requests, ['quality'])
            self.assertEqual(row['audio_format'], '2ch')
            self.assertEqual(row['pq'], 6.3)
            self.assertFalse(list((root/'run').rglob('*.wav')))

    def test_historical_batches_are_sorted_and_restored_to_input_order(self):
        items = [{'audio': f'{i:02d}.wav'} for i in reversed(range(10))]
        groups = []
        def predict(group):
            groups.append([r['audio'] for r in group])
            return [{'pq': float(Path(r['audio']).stem)} for r in group]
        results = list(predict_items('quality', items, predict))[-1]
        self.assertEqual([len(g) for g in groups], [8, 2])
        self.assertEqual(sum(groups, []), [f'{i:02d}.wav' for i in range(10)])
        self.assertEqual([r['pq'] for r in results], list(reversed(range(10))))
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): list(predict_items('quality', items, predict, invalid))

    def test_other_workers_keep_single_item_order_and_batch_errors_are_explicit(self):
        items = [{'audio': 'b.wav'}, {'audio': 'a.wav'}]
        calls = []
        def semantic(item): calls.append(item['audio']); return {'pred_classes': ['guitar']}
        self.assertEqual(len(list(predict_items('semantic', items, semantic))[-1]), 2)
        self.assertEqual(calls, ['b.wav', 'a.wav'])
        failed = list(predict_items('quality', items, lambda group: []))[-1]
        self.assertTrue(all('incomplete batch' in r['error'] for r in failed))

    def test_adapter_keeps_only_pq_and_checks_complete_finite_results(self):
        engine = QualityEstimator.__new__(QualityEstimator)
        paths = []
        def forward(items): paths.extend(items); return [{'PQ': 6.3, 'CE': 8}]
        engine.predictor = SimpleNamespace(forward=forward)
        self.assertEqual(engine([{'audio': 'native.wav'}]), [{'pq': 6.3}])
        self.assertEqual(paths, [{'path': 'native.wav'}])
        engine.predictor.forward = lambda items: []
        with self.assertRaises(RuntimeError): engine([{'audio': 'native.wav'}])
        engine.predictor.forward = lambda items: [{'PQ': float('nan')}]
        with self.assertRaises(ValueError): engine([{'audio': 'native.wav'}])

    def test_cli_selects_one_dash_id_and_needs_only_quality_config(self):
        from v2sa.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'perceptual_quality'
            for folder in ('metadata', 'media/videos', 'media/audios/gt'): (root/folder).mkdir(parents=True)
            (root/'metadata/quality.tsv').write_text('vid\n-clip\nother\n')
            (root/'media/videos/-clip.mp4').write_bytes(b'video')
            sf.write(root/'media/audios/gt/-clip.wav', np.zeros(100), 16000)
            config = Path(tmp)/'models.json'; config.write_text('{"quality": {}, "semantic": {}}')
            output = Path(tmp)/'results'
            def worker(rows, output, settings, seed):
                self.assertEqual(set(settings), {'quality'}); self.assertEqual(len(rows), 1)
                rows[0]['pq'] = 6.3
            argv = ['evaluate_2ch.py', '--data-root', str(root), '--model-config', str(config),
                    '--output', str(output), '--sample=-clip']
            with patch('sys.argv', argv), patch('v2sa.inference.infer', side_effect=worker): main()
            with (output/'summary.tsv').open() as f: row = next(csv.DictReader(f, delimiter='\t'))
            self.assertEqual(row['score'], '6.3'); self.assertEqual(row['unit'], 'PQ'); self.assertNotIn('percent', row)
            self.assertFalse((output/'per_source.tsv').exists())

    def test_demo_no_labels_and_uploaded_audio_have_independent_caches(self):
        from demo import SampleDemo, run_sample
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'perceptual_quality'
            for folder in ('metadata', 'media/videos', 'media/audios/gt'): (root/folder).mkdir(parents=True)
            (root/'metadata/quality.tsv').write_text('vid\nclip\n')
            (root/'media/videos/clip.mp4').write_bytes(b'video')
            audio = root/'media/audios/gt/clip.wav'; sf.write(audio, np.ones((100, 2))*.2, 16000)
            replacement = Path(tmp)/'replacement.wav'; sf.write(replacement, np.ones((100, 1))*.4, 16000)
            config = Path(tmp)/'models.json'; config.write_text('{"quality": {}, "semantic": {}}')
            engine = SampleDemo(root, config, Path(tmp)/'cache', sample='clip', task='quality', dimension='perceptual_quality')
            self.assertEqual(engine.labels, []); self.assertEqual(set(engine.config), {'quality'})
            def worker(rows, *args): rows[0]['pq'] = 8 if rows[0]['audio'] == str(audio) else 4
            with patch('v2sa.inference.infer', side_effect=worker):
                first, cached = engine.evaluate(str(engine.video), str(audio), [])
                self.assertFalse(cached)
                self.assertTrue(engine.evaluate(str(engine.video), str(audio), [])[1])
                second, cached = engine.evaluate(str(engine.video), str(replacement), [])
                self.assertFalse(cached); self.assertNotEqual(first['cache_key'], second['cache_key'])
                self.assertEqual(second['result']['score'], 4)
                summary, _ = run_sample(engine, str(engine.video), str(audio), [])
                self.assertIn('8.000 PQ', summary); self.assertNotIn('%', summary)

    def test_view_shares_player_and_displays_clip_pq_without_alignment_checks(self):
        from demo import clip_view
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'audio.wav'; sf.write(path, np.ones((100, 2))*.2, 100)
            row = record(pq=8.2); row.update(audio=str(path), video='video.mp4')
            before = copy.deepcopy(row)
            class Video:
                streams = SimpleNamespace(video=[SimpleNamespace(duration=1, time_base=1)])
                def __enter__(self): return self
                def __exit__(self, *args): pass
            with patch('av.open', return_value=Video()): rendered = clip_view(row, score(row, {}))
            self.assertEqual(rendered.count('<audio '), 1); self.assertEqual(rendered.count('<video '), 1)
            self.assertIn('video muted playsinline', rendered)
            self.assertIn('8.200 PQ', rendered); self.assertIn('one score per clip', rendered)
            self.assertNotIn('Top-5', rendered); self.assertNotIn('RT60', rendered)
            self.assertEqual(row, before)


if __name__ == '__main__': unittest.main()
