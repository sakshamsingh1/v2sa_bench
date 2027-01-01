import copy
import csv
import json
import tempfile
import html
import re
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from v2sa.depth import observe, transitions
from v2sa.io import read_records
from v2sa.inference import infer
from v2sa.metrics import score, summarize


class DepthScoring(unittest.TestCase):
    @staticmethod
    def record(vid='clip', hit=True, depths=(4, 3, 2), energies=(1, 2, 1)):
        labels = list('abcdefghij')
        labels[9] = 'car' if hit else 'other'
        return {'vid': vid, 'metric': 'spatial_depth', 'sources': [
            {'id': '0', 'label': 'car', 'pred_classes': labels,
             'depth_windows': [{'index': i, 'depth_m': d, 'rms': e} for i, (d, e) in enumerate(zip(depths, energies))]}]}

    def test_top_ten_gate_and_zero_change(self):
        row = self.record(depths=(4, 3, 3), energies=(1, 2, 3))
        result = score(row, {})
        self.assertEqual(result['sources'][0]['semantic'], 1)
        self.assertEqual(result['score'], .5)
        row['sources'][0]['pred_classes'][-1] = 'truck'
        self.assertEqual(score(row, {})['score'], 0)
        self.assertEqual(score(row, {'car': ['truck']})['score'], .5)
        row['sources'][0]['pred_classes'] = list('abcde')
        with self.assertRaises(ValueError): score(row, {})

    def test_missing_windows_match_original_dropna_and_expose_gaps(self):
        windows = self.record(depths=(4, None, 2), energies=(1, 9, 3))['sources'][0]['depth_windows']
        self.assertEqual(transitions(windows), [{'start': 0, 'end': 2, 'depth_delta': -2, 'rms_delta': 2, 'aligned': 1}])
        windows[-1]['depth_m'] = None
        with self.assertRaises(ValueError): transitions(windows)

    def test_joint_transition_weighting_and_conditional_clip_weighting(self):
        first = score(self.record('short', depths=(3, 2), energies=(1, 2)), {})
        second = score(self.record('long', depths=(4, 3, 2, 1), energies=(4, 3, 2, 1)), {})
        missed = score(self.record('missed', hit=False, depths=(3, 2), energies=(1, 2)), {})
        summary = summarize([first, second, missed])[0]
        self.assertEqual(summary['transitions'], 5)
        self.assertEqual(summary['percent'], 20)
        self.assertEqual(summary['conditional_depth_percent'], 50)
        self.assertEqual(summary['depth_percent'], 40)

    def test_rms_uses_channel_mean_and_final_partial_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.wav'
            audio = np.column_stack([np.ones(25)*.6, np.ones(25)*.2])
            sf.write(path, audio, 10, subtype='FLOAT')
            record = {'audio': str(path), 'sources': [{'source_audio': 'unused-extract.wav', 'depth_m': [5, 4, 3, 2]}]}
            observe(record)
            windows = record['sources'][0]['depth_windows']
            self.assertEqual(len(windows), 3)
            np.testing.assert_allclose([w['rms'] for w in windows], .4, atol=1e-7)

    def test_tsv_targets_do_not_require_extraction_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'spatial'; (root/'metadata').mkdir(parents=True)
            path = root/'metadata/depth_loudness.tsv'
            def write(depth):
                path.write_text('vid\tsem_class\tdepth_m\nclip\t["car"]\t'+json.dumps(depth)+'\n')
            write([None, 4, 3])
            row = read_records(root, ['spatial_depth'], sample=['clip'])[0]
            self.assertEqual(row['sources'][0]['depth_m'], [None, 4, 3])
            self.assertNotIn('mask', row['sources'][0])
            write([None, 0, 3])
            with self.assertRaises(ValueError): read_records(root, ['spatial_depth'])

    def test_inference_uses_input_audio_without_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'input.wav'; sf.write(path,np.ones((20,2))*.25,10,subtype='FLOAT')
            record={'vid':'clip','metric':'spatial_depth','audio':str(path),'video':'clip.mp4',
                    'sources':[{'id':'0','label':'car','source_audio':'stale-extract.wav','source_seed':123,'depth_m':[2,1]}]}
            requests=[]
            def worker(task, items, config, output, seed):
                if not items:return []
                requests.append((task, copy.deepcopy(items)))
                self.assertEqual(task,'semantic')
                return [{'pred_classes':list('abcdefghi')+['car']} for _ in items]
            with patch('v2sa.inference.run_model',side_effect=worker): infer([record],root/'run',{},42)
            self.assertEqual(len(requests),1)
            mono,rate=sf.read(requests[0][1][0]['audio'])
            np.testing.assert_allclose(mono,.25)
            self.assertNotIn('source_audio',record['sources'][0])
            self.assertNotIn('source_seed',record['sources'][0])
            np.testing.assert_allclose([w['rms'] for w in record['sources'][0]['depth_windows']],.25)
            self.assertEqual(len(record['sources'][0]['depth_windows']),2)

    def test_view_shares_clock_and_shows_exact_gap_transitions_without_mutation(self):
        from demo import depth_view
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'stereo.wav'; sf.write(path,np.ones((30,2))*.2,10,subtype='FLOAT')
            record=self.record(depths=(4,None,2),energies=(1,2,3))
            record.update(audio=str(path),video='video.mp4')
            record['sources'][0].update(source_audio=str(path),depth_m=[4,None,2])
            result=score(record,{})
            before=copy.deepcopy(record)
            class Video:
                streams=SimpleNamespace(video=[SimpleNamespace(duration=3,time_base=1)])
                def __enter__(self):return self
                def __exit__(self,*args):pass
            with patch('av.open',return_value=Video()): rendered=depth_view(record,result)
            trace=json.loads(html.unescape(re.search(r'data-trace="([^"]+)"',rendered).group(1)))
            self.assertEqual(trace['transitions'],result['transitions'])
            self.assertEqual(trace['duration'],3)
            self.assertEqual(rendered.count('<audio '),1)
            self.assertEqual(rendered.count('<video '),1)
            self.assertIn('Dashed transitions span missing windows',rendered)
            self.assertIn('data-spatial-seek',rendered)
            self.assertIn('original input audio, averaged across channels',rendered)
            self.assertNotIn('· extracted',rendered)
            self.assertEqual(record,before)


if __name__ == '__main__': unittest.main()
