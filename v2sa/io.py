"""Read the released TSV metadata and save evaluation results."""
import csv
import json
from pathlib import Path

from .metrics import METRICS, dimension


def metric_root(root, metric):
    root = Path(root).resolve()
    group = dimension(metric)
    if root.name in {'semantics', 'temporal'}:
        if root.name != group:
            raise ValueError(f'{metric} needs a {group} data root')
        return root
    return root / group


def component(value):
    if not value or Path(value).name != value or value in {'.', '..'}:
        raise ValueError(f'Invalid media ID: {value!r}')
    return value


def read_records(data_root, metrics, pred_dir=None, sample=None):
    selected = set(sample or [])
    records = []
    for metric in metrics:
        # Retain support for a single dimension's metadata directory.
        base = Path(data_root).resolve()
        root = base if (base / 'metadata').is_dir() and base.name not in {'semantics', 'temporal'} else metric_root(base, metric)
        audio_root = Path(pred_dir).resolve() if pred_dir else root / 'media/audios/gt'
        with (root / 'metadata' / f'{METRICS[metric]}.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
        ids = [row['vid'] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate video IDs in {metric} metadata')
        for row in rows:
            vid = component(row['vid'])
            if selected and vid not in selected:
                continue
            record = {'vid': vid, 'metric': metric, 'audio_origin': 'replacement' if pred_dir else 'gt',
                      'audio': str(audio_root / f'{vid}.wav'),
                      'video': str(root / 'media/videos' / f'{vid}.mp4'), 'sources': []}
            if metric == 'soundscape':
                record['scene'] = row['scene']
            else:
                labels = json.loads(row['sem_class'])
                if (not isinstance(labels, list) or not labels or
                        not all(isinstance(label, str) and label for label in labels) or len(labels) != len(set(labels))):
                    raise ValueError(f'Invalid sem_class for {vid}')
                multi = metric in {'semantic_multi', 'temporal_multi'}
                if (not multi and len(labels) != 1) or (multi and len(labels) < 2):
                    raise ValueError(f'Wrong source count for {metric}/{vid}')
                record['sources'] = [{'id': str(i), 'label': label} for i, label in enumerate(labels)]
                if metric.startswith('temporal_'):
                    names = json.loads(row['mask_class']) if multi else [None]
                    if len(names) != len(labels) or len(names) != len(set(names)):
                        raise ValueError(f'Invalid mask_class mapping for {vid}')
                    for source, name in zip(record['sources'], names):
                        masks = root / 'metadata/masks' / f'{vid}.zip'
                        if multi:
                            source['id'] = component(name)
                        source['mask_prefix'] = name if multi else ''
                        source['mask'] = str(masks)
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
