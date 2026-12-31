import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from v2sa.io import read_records
from v2sa.inference import infer
from v2sa.metrics import score, summarize
from v2sa.spatial import lcr, moving_targets, relative_position, stereo_position


class SpatialScoring(unittest.TestCase):
    @staticmethod
    def source(name, visual, audio, hit=True):
        return {'id': name, 'label': name, 'visual_x': visual, 'audio_x': audio,
                'pred_classes': [name if hit else 'other', 'a', 'b', 'c', 'd']}

    def test_energy_renderer_and_channel_swap(self):
        mono = np.sin(np.arange(48000) * .13)
        for angle in (-40, 0, 40):
            lateral = np.sin(np.radians(angle))
            audio = np.column_stack([mono * (1+lateral), mono * (1-lateral)])
            result = stereo_position(audio, 90)
            self.assertEqual(result['azimuth_deg'], angle)
            swapped = stereo_position(audio[:, ::-1], 90)
            self.assertEqual(swapped['azimuth_deg'], -angle)
        self.assertEqual([lcr(x) for x in (.4499, .45, .5499, .55)], ['L', 'C', 'C', 'R'])

    def test_moving_windows_interpolate_and_drop_majority_invisible(self):
        centers = np.array([.1, .1, np.nan, .3, np.nan, np.nan, np.nan, .7, .8, np.nan, .8, .8])
        rows = moving_targets(centers, 4, 3)
        self.assertEqual([r['index'] for r in rows], [0, 2])
        self.assertEqual([r['visual_lcr'] for r in rows], ['L', 'R'])

    def test_pair_requires_both_semantics_and_strict_order(self):
        sources = [self.source('guitar', .1, .2), self.source('piano', .9, .8)]
        row = {'vid': 'clip', 'metric': 'spatial_multi', 'sources': sources}
        self.assertEqual(score(row, {})['score'], 1)
        sources[1]['audio_x'] = .2
        self.assertEqual(score(row, {})['score'], 0)  # a tie is not an ordering
        sources[1]['audio_x'] = .8
        sources[1]['pred_classes'][0] = 'other'
        self.assertEqual(score(row, {})['score'], 0)

    def test_multi_aggregate_is_over_pairs_not_clips(self):
        first = {'metric': 'spatial_multi', 'vid': 'two', 'score': 1., 'sources': [],
                 'pairs': [{'score': 1., 'semantic': 1, 'spatial': 1}]}
        second = {'metric': 'spatial_multi', 'vid': 'three', 'score': 0., 'sources': [],
                  'pairs': [{'score': 0., 'semantic': 1, 'spatial': 0}] * 3}
        result = summarize([first, second])[0]
        self.assertEqual(result['percent'], 25.)
        self.assertEqual(result['pairs'], 4)

    def test_relative_cues_follow_channel_energy(self):
        signal = np.random.default_rng(3).normal(size=32000)
        left = np.column_stack([2*signal, .2*signal])
        self.assertLess(relative_position(left, 16000), .5)
        self.assertGreater(relative_position(left[:, ::-1], 16000), .5)

    def test_subset_keeps_global_source_seed_offsets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'spatial'; (root/'metadata').mkdir(parents=True)
            with (root/'metadata/multi_source.tsv').open('w',newline='') as handle:
                writer = csv.DictWriter(handle, ['vid','sem_class','mask_class'],delimiter='\t',quoting=csv.QUOTE_NONE,quotechar=None)
                writer.writeheader()
                for vid, labels in [('first',['guitar','piano','drums']),('second',['guitar','piano'])]:
                    writer.writerow({'vid':vid,'sem_class':json.dumps(labels),'mask_class':json.dumps(labels)})
            all_rows = read_records(root,['spatial_multi'])
            subset = read_records(root,['spatial_multi'],sample=['second'])
            self.assertEqual(subset[0]['sources'], all_rows[1]['sources'])
            self.assertEqual([s['seed_offset'] for s in subset[0]['sources']], [3,4])

    def test_historical_seeds_survive_reordering_and_subsets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'spatial'; (root/'metadata').mkdir(parents=True)
            rows = [{'vid':v,'sem_class':'["guitar", "piano"]','mask_class':'["guitar", "piano"]',
                     'separation_seed':json.dumps(seeds)} for v,seeds in [('second',[44,45]),('first',[123,124])]]
            path = root/'metadata/multi_source.tsv'
            def write():
                with path.open('w',newline='') as f:
                    w=csv.DictWriter(f,rows[0].keys(),delimiter='\t',quoting=csv.QUOTE_NONE,quotechar=None)
                    w.writeheader();w.writerows(rows)
            write()
            expected = read_records(root,['spatial_multi'],sample=['second'])[0]['sources']
            self.assertEqual([42+s['seed_offset'] for s in expected],[44,45])
            rows.reverse();write()
            self.assertEqual(read_records(root,['spatial_multi'],sample=['second'])[0]['sources'],expected)
            rows[1]['separation_seed']='[44, true]';write()
            with self.assertRaisesRegex(ValueError,'Invalid separation_seed'):
                read_records(root,['spatial_multi'])

    def test_inference_preserves_channels_for_spatial_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); path=root/'input.wav'
            original=np.column_stack([np.ones(2000)*.2,np.ones(2000)*.4])
            sf.write(path,original,16000,subtype='FLOAT')
            row={'vid':'clip','metric':'spatial_multi','audio':str(path),'sources':[
                {'id':str(i),'label':name,'seed_offset':i} for i,name in enumerate(['guitar','piano'])]}
            requests=[]
            def worker(task,items,config,output,seed):
                if task=='separate':
                    requests.extend(copy.deepcopy(items))
                    for item in items: sf.write(item['output_audio'],original,16000,subtype='FLOAT')
                    return [{'source_audio':i['output_audio']} for i in items]
                if task=='semantic': return [{'pred_classes':['guitar','piano','a','b','c']} for _ in items]
                return []
            with patch('v2sa.inference.run_model',side_effect=worker), patch('v2sa.spatial.observe'):
                infer([row],root/'output',{},42)
            self.assertEqual(len(requests),2)
            for item in requests:
                self.assertTrue(item['independent_channels'])
                self.assertEqual(item['precision'],'fp32')
                self.assertEqual(sf.info(item['audio']).channels,2)
            self.assertFalse(list((root/'output').rglob('mixture-mono.wav')))


if __name__ == '__main__':
    unittest.main()
