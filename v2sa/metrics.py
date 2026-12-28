"""Source-wise event semantics and scene-level soundscape accuracy."""
import statistics

METRICS = {'semantic_single': 'single_source', 'semantic_multi': 'multi_source', 'soundscape': 'soundscape'}
THRESHOLDS = {'semantic_top_k': 5, 'soundscape_top_k': 3}


def score(record, equivalents):
    metric = record['metric']
    if metric not in METRICS:
        raise ValueError(f'Unknown semantic metric: {metric}')
    result = {'vid': record['vid'], 'metric': metric, 'sources': []}
    if metric == 'soundscape':
        predictions = record['scene_predictions']
        if len(predictions) < 3 or len(set(predictions)) != len(predictions):
            raise ValueError('Soundscape requires distinct ranked scene predictions')
        result['score'] = float(record['scene'] in predictions[:3])
        return result
    sources = record['sources']
    if (metric == 'semantic_single' and len(sources) != 1) or (metric == 'semantic_multi' and len(sources) < 2):
        raise ValueError('Expected one source for single-source, at least two for multi-source')
    for source in sources:
        predictions = source['pred_classes']
        if not isinstance(predictions, list) or len(predictions) < 5 or len(set(predictions)) != len(predictions):
            raise ValueError('Expected at least five distinct ranked semantic predictions')
        label = source['label']
        accepted = set(equivalents.get(label, [])) | {label}
        result['sources'].append({'source_id': source['id'], 'label': label,
                                  'semantic': int(bool(accepted.intersection(predictions[:5])))})
    result['score'] = statistics.fmean(source['semantic'] for source in result['sources'])
    return result


def summarize(results):
    summary = []
    for metric in METRICS:
        clips = [row for row in results if row['metric'] == metric]
        if clips:
            value = statistics.fmean(row['score'] for row in clips)
            summary.append({'metric': metric, 'clips': len(clips), 'score': value, 'percent': value * 100})
    return summary
