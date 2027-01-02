"""Fresh observations using isolated model environments."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .audio import semantic_mono

import numpy as np
import soundfile as sf


def run_model(task, items, config, output, seed):
    if not items:
        return []
    settings = config.get(task, {})
    request = output / f'{task}-request.json'
    response = output / f'{task}-response.json'
    request.write_text(json.dumps({'items': items, 'config': settings, 'seed': seed}) + '\n')
    command = [settings.get('python', sys.executable), '-m', 'v2sa.models',
               '--task', task, '--input', str(request), '--output', str(response)]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env['PYTHONNOUSERSITE'] = '1'
    env['LD_LIBRARY_PATH'] = str(Path(command[0]).resolve().parent.parent / 'lib') + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    if task == 'soundscape':
        env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    response.unlink(missing_ok=True)
    print(f'Inference: {task}, {len(items)} requests', flush=True)
    with (output / f'{task}.log').open('w') as log:
        process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f'{task} failed; see {output / (task + ".log")}')
    predictions = json.loads(response.read_text())
    if len(predictions) != len(items):
        raise RuntimeError(f'{task} returned an incomplete batch')
    if errors := [p['error'] for p in predictions if 'error' in p]:
        raise RuntimeError(f'{task}: {len(errors)} request errors; first: {errors[0]}. See {response}')
    return predictions


def infer(records, output, config, seed):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths, separation, sources = {}, [], []
    for record in records:
        key = hashlib.sha256((record['metric'] + '\0' + record['vid']).encode()).hexdigest()[:16]
        directory = output / key
        audio, rate = sf.read(record['audio'], always_2d=True)
        mono, reduction = semantic_mono(audio, record)
        if record['metric'].startswith('spatial_') and record['metric'] != 'spatial_depth' and audio.shape[1] != 2:
            raise ValueError('Spatial evaluation requires exactly two audio channels.')
        record['audio_format'] = 'mono' if audio.shape[1] == 1 else f'{audio.shape[1]}ch'
        record['provenance'] = {'model_config': config, 'seed': seed, 'observations': 'Fresh model inference'}
        if record.get('track') == '360':
            record['audio_format'] = 'FOA (W first)'
            record['provenance']['semantic_audio'] = reduction
        if record['metric'] == 'perceptual_quality':
            record.pop('pq', None)
            continue
        directory.mkdir(exist_ok=True)
        mono_path = directory / 'mixture-mono.wav'
        if record['metric'] == 'spatial_multi':
            mono_path = Path(record['audio'])
        else:
            sf.write(mono_path, mono, rate, subtype='FLOAT')
        paths[id(record)] = str(mono_path)
        if record['metric'] == 'spatial_multi':
            record['provenance']['spatial_extraction'] = {'precision': 'fp32', 'channels': 'independent', 'seed': 'base seed + canonical source offset'}
        if record['metric'] == 'spatial_depth':
            record['provenance']['depth_audio'] = {'input': 'original audio', 'channel_reduction': 'mean',
                'window_seconds': 1, 'visual_reference': 'released one-second Depth Pro targets'}
        for field in ('scene_predictions', 'scene_reason', 'scene_seed', 'scene_attempts'):
            record.pop(field, None)
        for index, source in enumerate(record['sources']):
            for field in ('pred_classes', 'source_audio', 'source_seed', 'desync_s', 'desync_windows', 'masked_video', 'spatial_windows', 'visual_x', 'audio_x', 'depth_windows', 'rt60_s'):
                source.pop(field, None)
            if record['metric'] in {'semantic_multi', 'spatial_multi'} or record['metric'].startswith('temporal_'):
                item = {'audio': str(mono_path), 'label': source['label'],
                        'output_audio': str(directory / f'source-{index}.wav')}
                if record['metric'].startswith('temporal_') or record.get('track') == '360':
                    # Keep the research GT namespace for every input. Selection,
                    # request order, and audio file location must not change RNG.
                    item['seed_key'] = ['gt', record['vid'], source['id']]
                if record['metric'] == 'spatial_multi':
                    item.update(independent_channels=True, precision='fp32', seed_offset=source['seed_offset'])
                separation.append(item)
                sources.append(source)
    if separation:
        for source, prediction in zip(sources, run_model('separate', separation, config, output, seed)):
            source.update(prediction)
    items, sources = [], []
    for record in records:
        for source in record['sources']:
            single = record['metric'] in {'semantic_single', 'temporal_sustained', 'temporal_transient', 'spatial_static', 'spatial_moving', 'spatial_depth', 'acoustics_reverb'}
            items.append({'audio': paths[id(record)] if single else source['source_audio']})
            sources.append(source)
    for source, prediction in zip(sources, run_model('semantic', items, config, output, seed)):
        source.update(prediction)
    quality = [record for record in records if record['metric'] == 'perceptual_quality']
    for record, prediction in zip(quality, run_model('quality', [{'audio': r['audio']} for r in quality], config, output, seed)):
        record.update(prediction)
        record['provenance']['quality_audio'] = {'input': 'original audio', 'preprocessing': 'AudioBox channel mean, 16 kHz, duration-weighted 10 s windows'}
    reverb = [record for record in records if record['metric'] == 'acoustics_reverb']
    for record, prediction in zip(reverb, run_model('reverb', [{'audio': r['audio']} for r in reverb], config, output, seed)):
        record['sources'][0].update(prediction)
        record['provenance']['reverb_audio'] = {'input': 'original audio', 'channel_reduction': 'mean',
            'sample_rate': 16000, 'normalization': 'peak before truncation', 'max_seconds': 20}
    scenes = [record for record in records if record['metric'] == 'soundscape']
    items = [{'vid': record['vid'], 'audio': paths[id(record)]} for record in scenes]
    for record, prediction in zip(scenes, run_model('soundscape', items, config, output, seed)):
        record.update(prediction)
    items, sources = [], []
    for record in records:
        if not record['metric'].startswith('temporal_'):
            continue
        for index, source in enumerate(record['sources']):
            directory = Path(source['source_audio']).parent
            items.append({'video': record['video'], 'audio': source['source_audio'], 'masks': source['mask'],
                          'mask_prefix': source.get('mask_prefix', ''),
                          'crop': record['metric'] == 'temporal_multi',
                          'output_video': str(directory / f'masked-{index}.mp4')})
            sources.append(source)
    for source, prediction in zip(sources, run_model('temporal', items, config, output, seed)):
        source.update(prediction)
    from .spatial import observe
    for record in records:
        if record['metric'] == 'spatial_depth':
            from .depth import observe as observe_depth
            observe_depth(record)
        elif record['metric'].startswith('spatial_'):
            observe(record)
    # The final observations contain these responses; keep only stage logs/audio.
    for pattern in ('*-request.json', '*-response.json'):
        for path in output.glob(pattern):
            path.unlink()
