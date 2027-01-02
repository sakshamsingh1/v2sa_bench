"""Read the released TSV metadata and save evaluation results."""
import csv
import json
import math
from pathlib import Path

from .metrics import METRICS, dimension


def metric_root(root, metric):
    root = Path(root).resolve()
    group = dimension(metric)
    if root.name in {'semantics', 'temporal', 'spatial', 'acoustics', 'perceptual_quality'}:
        if root.name != group:
            raise ValueError(f'{metric} needs a {group} data root')
        return root
    return root / group


def component(value):
    if not value or Path(value).name != value or value in {'.', '..'}:
        raise ValueError(f'Invalid media ID: {value!r}')
    return value


def read_records(data_root, metrics, pred_dir=None, sample=None, track='pov'):
    if track not in {'pov', '360'}:
        raise ValueError(f'Unknown track: {track}')
    if track == '360' and any(dimension(metric) != 'semantics' for metric in metrics):
        raise ValueError('The 360 track currently supports semantics only.')
    selected = set(sample or [])
    records = []
    for metric in metrics:
        # Retain support for a single dimension's metadata directory.
        base = Path(data_root).resolve()
        root = base if (base / 'metadata').is_dir() and base.name not in {'semantics', 'temporal', 'spatial', 'acoustics', 'perceptual_quality'} else metric_root(base, metric)
        audio_root = Path(pred_dir).resolve() if pred_dir else root / 'media/audios/gt'
        with (root / 'metadata' / f'{METRICS[metric]}.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
        ids = [row['vid'] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate video IDs in {metric} metadata')
        offset = 0
        for row in rows:
            source_offset = offset
            if metric == 'spatial_multi':
                offset += len(json.loads(row['sem_class']))
            vid = component(row['vid'])
            if selected and vid not in selected:
                continue
            record = {'vid': vid, 'metric': metric, 'audio_origin': 'replacement' if pred_dir else 'gt',
                      'audio': str(audio_root / f'{vid}.wav'),
                      'video': str(root / 'media/videos' / f'{vid}.mp4'), 'sources': []}
            if track == '360':
                record['track'] = track
            if metric == 'soundscape':
                record['scene'] = row['scene']
            elif metric != 'perceptual_quality':
                labels = json.loads(row['sem_class'])
                if (not isinstance(labels, list) or not labels or
                        not all(isinstance(label, str) and label for label in labels) or len(labels) != len(set(labels))):
                    raise ValueError(f'Invalid sem_class for {vid}')
                multi = metric in {'semantic_multi', 'temporal_multi', 'spatial_multi'}
                if (not multi and len(labels) != 1) or (multi and len(labels) < 2):
                    raise ValueError(f'Wrong source count for {metric}/{vid}')
                record['sources'] = [{'id': str(i), 'label': label} for i, label in enumerate(labels)]
                if metric.startswith(('temporal_', 'spatial_')) and metric != 'spatial_depth':
                    names = json.loads(row['mask_class']) if multi else [None]
                    if len(names) != len(labels) or len(names) != len(set(names)):
                        raise ValueError(f'Invalid mask_class mapping for {vid}')
                    seeds = json.loads(row['separation_seed']) if metric == 'spatial_multi' and row.get('separation_seed') else None
                    if seeds is not None and (not isinstance(seeds, list) or len(seeds) != len(labels) or
                                              any(type(x) is not int or not 0 <= x < 2**32 for x in seeds)):
                        raise ValueError(f'Invalid separation_seed for {vid}')
                    for source_index, (source, name) in enumerate(zip(record['sources'], names)):
                        masks = root / 'metadata/masks' / f'{vid}.zip'
                        if multi:
                            source['id'] = component(name)
                        source['mask_prefix'] = name if multi else ''
                        source['mask'] = str(masks)
                        if metric == 'spatial_multi':
                            source['seed_offset'] = seeds[source_index] - 42 if seeds is not None else source_offset + source_index
            if metric in {'spatial_static', 'spatial_moving'}:
                record['fov_deg'] = float(row['fov_deg'])
                if metric == 'spatial_static':
                    record['visual_lcr'] = row['visual_lcr']
                    if record['visual_lcr'] not in {'L', 'C', 'R'}:
                        raise ValueError(f'Invalid visual_lcr for {vid}')
            if metric == 'acoustics_reverb':
                record['reverb_class'] = row['reverb_class']
                if record['reverb_class'] not in {'dry', 'high'}:
                    raise ValueError(f'Invalid reverb_class for {vid}')
            if metric == 'spatial_depth':
                depths = json.loads(row['depth_m'])
                if (not isinstance(depths, list) or sum(x is not None for x in depths) < 2 or
                        any(x is not None and (type(x) not in (int, float) or not math.isfinite(x) or x <= 0) for x in depths)):
                    raise ValueError(f'Invalid depth_m for {vid}')
                record['sources'][0]['depth_m'] = depths
            records.append(record)
    if missing := selected - {row['vid'] for row in records}:
        raise ValueError(f'Sample IDs absent from selected tasks: {sorted(missing)}')
    if not records:
        raise ValueError('No samples selected')
    return records


def write_jsonl(path, records):
    Path(path).write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in records))


def write_tsv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
