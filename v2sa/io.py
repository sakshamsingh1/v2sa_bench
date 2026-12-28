"""Read the released TSV metadata and save evaluation results."""
import csv
import json
from pathlib import Path

from .metrics import METRICS


def read_records(data_root, metrics, pred_dir=None, sample=None):
    root = Path(data_root).resolve()
    audio_root = Path(pred_dir).resolve() if pred_dir else root / 'media/audios/gt'
    selected = set(sample or [])
    records = []
    for metric in metrics:
        with (root / 'metadata' / f'{METRICS[metric]}.tsv').open(newline='') as handle:
            rows = list(csv.DictReader(handle, delimiter='\t', quoting=csv.QUOTE_NONE))
        ids = [row['vid'] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate video IDs in {metric} metadata')
        for row in rows:
            vid = row['vid']
            if selected and vid not in selected:
                continue
            record = {'vid': vid, 'metric': metric, 'audio_format': '2ch',
                      'audio': str(audio_root / f'{vid}.wav'),
                      'video': str(root / 'media/videos' / f'{vid}.mp4'), 'sources': []}
            if metric == 'soundscape':
                record['scene'] = row['scene']
            else:
                labels = json.loads(row['sem_class'])
                if (not isinstance(labels, list) or not labels or
                        not all(isinstance(label, str) and label for label in labels) or len(labels) != len(set(labels))):
                    raise ValueError(f'Invalid sem_class for {vid}')
                if (metric == 'semantic_single' and len(labels) != 1) or (metric == 'semantic_multi' and len(labels) < 2):
                    raise ValueError(f'Wrong source count for {metric}/{vid}')
                record['sources'] = [{'id': str(i), 'label': label} for i, label in enumerate(labels)]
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
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
