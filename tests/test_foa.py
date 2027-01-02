import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from v2sa.audio import semantic_mono
from v2sa.inference import infer
from v2sa.io import read_records


class FOASemantics(unittest.TestCase):
    def test_directional_channels_do_not_enter_semantic_audio(self):
        audio = np.array([[.1, .8, -.3, .9], [.2, -.6, .7, -.1]])
        mono, description = semantic_mono(audio, {'track': '360'})
        np.testing.assert_array_equal(mono, audio[:, 0])
        self.assertIn('no channel averaging', description)
        self.assertFalse(np.allclose(mono, audio.mean(1)))
        np.testing.assert_array_equal(semantic_mono(audio[:, :2], {})[0], audio[:, :2].mean(1))

    def test_foa_rejects_stereo_and_nonfinite_input(self):
        for audio in (np.ones((4, 2)), np.ones((4, 1)), np.empty((0, 4)), np.full((4, 4), np.nan)):
            with self.subTest(shape=audio.shape), self.assertRaises(ValueError):
                semantic_mono(audio, {'track': '360'})

    def test_track_and_selection_survive_metadata_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'metadata').mkdir()
            (root / 'metadata/multi_source.tsv').write_text('vid\tsem_class\na\t["guitar", "violin"]\nb\t["piano", "flute"]\n')
            rows = read_records(root, ['semantic_multi'], root / 'pred', ['b'], track='360')
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['track'], '360')
            self.assertEqual(rows[0]['audio_origin'], 'replacement')
            with self.assertRaises(ValueError):
                read_records(root, ['spatial_multi'], track='360')

    def test_multi_source_extracts_each_source_from_w_with_stable_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = np.tile([.1, .8, -.4, .9], (160, 1))
            sf.write(root / 'foa.wav', audio, 16000, subtype='FLOAT')
            record = {'track': '360', 'vid': 'clip', 'metric': 'semantic_multi', 'audio': str(root / 'foa.wav'),
                      'sources': [{'id': '0', 'label': 'guitar'}, {'id': '1', 'label': 'violin'}]}
            requests = []
            def worker(task, items, config, output, seed):
                requests.append((task, items))
                if task == 'separate':
                    for item in items:
                        samples, rate = sf.read(item['audio'])
                        np.testing.assert_allclose(samples, .1)
                        sf.write(item['output_audio'], samples, rate, subtype='FLOAT')
                    return [{'source_audio': item['output_audio']} for item in items]
                return [{'pred_classes': ['guitar', 'violin', 'piano', 'flute', 'cello']} for item in items]
            with patch('v2sa.inference.run_model', side_effect=worker):
                infer([record], root / 'run', {}, 42)
            separation = next(items for task, items in requests if task == 'separate')
            self.assertEqual([item['seed_key'] for item in separation], [['gt', 'clip', '0'], ['gt', 'clip', '1']])
            semantic = next(items for task, items in requests if task == 'semantic')
            self.assertEqual([Path(item['audio']).name for item in semantic], ['source-0.wav', 'source-1.wav'])
            self.assertIn('FOA W', record['provenance']['semantic_audio'])


    def test_demo_listens_to_w_and_keeps_native_foa_waveforms(self):
        from demo import SampleDemo, foa_view
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / '360/semantics'
            for folder in ('metadata', 'media/videos', 'media/audios/gt'):
                (root / folder).mkdir(parents=True)
            (root / 'metadata/single_source.tsv').write_text('vid\tsem_class\nclip\t["guitar"]\n')
            (root / 'media/videos/clip.mp4').write_bytes(b'video')
            native = root / 'media/audios/gt/clip.wav'
            sf.write(native, np.tile([.1, .8, -.4, .9], (160, 1)), 16000, subtype='FLOAT')
            engine = SampleDemo(root, None, Path(tmp) / 'cache', task='single_source', track='360')
            self.assertEqual(engine.record['track'], '360')
            view = foa_view(engine, str(engine.video), str(engine.audio))
            listening = next((engine.cache_dir / 'listening').glob('*.wav'))
            samples, rate = sf.read(listening)
            np.testing.assert_allclose(samples, .1)
            self.assertEqual(sf.info(native).channels, 4)
            self.assertEqual(view.count('data-waveform'), 4)
            self.assertIn('360-degree video', view)
            self.assertIn('W-channel listening', view)
            self.assertNotIn('src="/gradio_api/file=' + str(native), view)


if __name__ == '__main__':
    unittest.main()
