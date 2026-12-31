"""Diagnostics preserve scored windows and actual mask timestamps."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from demo import spatial_timeline, spatial_view


class SpatialTimeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.audio = Path(self.tmp.name)/'stereo.wav'
        sf.write(self.audio, np.ones((32000,2))*.1, 16000, subtype='FLOAT')
        self.source = {'id':'guitar','label':'guitar','mask':'masks.zip','source_audio':str(self.audio),
                       'visual_x':.8,'audio_x':.3,'spatial_windows':[
                           {'index':0,'visual_x':.12,'audio_x':.18,'visual_lcr':'L','audio_lcr':'L'}]}
        class Masks:
            def __init__(self,*args):self.paths=['mask_0000.png','mask_0002.png']
            def read(self,index):
                mask=np.zeros((5,11),dtype=np.uint8);mask[2,1 if index==0 else 9]=255;return mask
            def close(self):pass
        class Video:
            streams=SimpleNamespace(video=[SimpleNamespace(average_rate=2,duration=4,time_base=.5)])
            def __enter__(self):return self
            def __exit__(self,*args):pass
        self.video=Video()
        self.patches=[patch('av.open',return_value=self.video),patch('v2sa.video.MaskSequence',Masks),
                      patch('v2sa.spatial.relative_position',return_value=.4)]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def record(self,metric):
        return {'metric':metric,'video':'video.mp4','audio':str(self.audio),'fov_deg':90,
                'sources':[copy.deepcopy(self.source)]}

    def test_moving_uses_exact_scored_values_and_leaves_excluded_windows_unscored(self):
        record=self.record('spatial_moving');before=copy.deepcopy(record)
        trace=spatial_timeline(record);windows=trace['sources'][0]['windows']
        self.assertEqual(windows[0]['visual_x'],.12)
        self.assertEqual(windows[0]['audio_x'],.18)
        self.assertTrue(windows[0]['scored']);self.assertTrue(windows[0]['match'])
        self.assertFalse(windows[1]['scored']);self.assertIsNone(windows[1]['match'])
        self.assertEqual([f[0] for f in trace['sources'][0]['frames']],[0,1])
        self.assertEqual(record,before)

    def test_multi_diagnostics_do_not_replace_whole_clip_positions(self):
        record=self.record('spatial_multi');before=copy.deepcopy(record)
        trace=spatial_timeline(record)
        self.assertEqual([w['visual_x'] for w in trace['sources'][0]['windows']],[.1,.9])
        self.assertEqual([w['audio_x'] for w in trace['sources'][0]['windows']],[.4,.4])
        self.assertTrue(all(not w['scored'] for w in trace['sources'][0]['windows']))
        self.assertEqual(record,before)

    def test_silence_has_no_diagnostic_audio_position(self):
        sf.write(self.audio,np.zeros((32000,2)),16000)
        trace=spatial_timeline(self.record('spatial_static'))
        self.assertTrue(all(w['audio_x'] is None for w in trace['sources'][0]['windows']))
        self.assertTrue(all(frame[1] is None and frame[2]==0 for frame in trace['sources'][0]['energy']))

    def test_energy_ridge_preserves_relative_level_and_silent_gap(self):
        samples=np.zeros((32000,2),dtype=np.float32)
        samples[:8000]=.1;samples[16000:]=.2
        sf.write(self.audio,samples,16000,subtype='FLOAT')
        trace=spatial_timeline(self.record('spatial_moving'))
        frames={round(f[0],2):f for f in trace['sources'][0]['energy']}
        self.assertAlmostEqual(frames[.1][2],.5)
        self.assertEqual(frames[.75][2],0.)
        self.assertIsNone(frames[.75][1])
        self.assertAlmostEqual(frames[1.5][2],1.)
        self.assertAlmostEqual(frames[1.5][1],.5)

    def test_mux_rounding_tail_does_not_create_extra_window(self):
        sf.write(self.audio,np.ones((160016,2))*.1,16000)
        self.video.streams.video[0].duration=20.002
        trace=spatial_timeline(self.record('spatial_static'))
        self.assertEqual(len(trace['sources'][0]['windows']),10)
        self.assertAlmostEqual(trace['sources'][0]['windows'][-1]['end'],10.001)

    def test_readout_and_explanation_are_in_view(self):
        record=self.record('spatial_moving');trace=spatial_timeline(record)
        result={'score':0.,'sources':[{'semantic':0}]}
        before=copy.deepcopy(trace)
        rendered=spatial_view(record,result,trace)
        self.assertEqual(trace,before)
        for text in ['data-spatial-seek','data-spatial-current','data-position-timeline','Scored window values','semantic match is also required']:
            self.assertIn(text,rendered)
        self.assertIn('&quot;semantic&quot;: false',rendered)
        self.assertIn('data-gt-line',rendered)
        self.assertIn('data-energy-map',rendered)

    def test_preview_has_shared_player_without_stale_positions(self):
        rendered=spatial_view(self.record('spatial_moving'))
        self.assertEqual(rendered.count('<video '),1)
        self.assertEqual(rendered.count('<audio '),1)
        self.assertIn('data-spatial-play',rendered)
        self.assertIn('data-spatial-seek',rendered)
        self.assertNotIn('data-estimate=',rendered)
        self.assertNotIn('Score ',rendered)

    def test_multi_player_keeps_mix_and_stereo_sources_in_same_card(self):
        record=self.record('spatial_multi')
        other=copy.deepcopy(record['sources'][0]);other.update(id='piano',label='piano',visual_x=.1,audio_x=.2)
        record['sources'].append(other)
        trace=spatial_timeline(record)
        result={'score':1.,'sources':[{'semantic':1},{'semantic':1}],
                'pairs':[{'source_a':'guitar','source_b':'piano','semantic':True,'spatial':True,'score':1}]}
        rendered=spatial_view(record,result,trace)
        self.assertEqual(rendered.count('<video '),1)
        self.assertEqual(rendered.count('<audio '),3)
        self.assertEqual(rendered.count('aria-label="Left waveform"'),3)
        self.assertEqual(rendered.count('aria-label="Right waveform"'),3)
        self.assertIn('data-listen="2"',rendered)
        self.assertNotIn('<details open',rendered)
        self.assertLess(rendered.index('<video '),rendered.index('<audio '))
        self.assertLess(rendered.rindex('<audio '),rendered.index('<details>'))
        self.assertIn('not calibrated screen coordinates',rendered)


if __name__=='__main__':unittest.main()
