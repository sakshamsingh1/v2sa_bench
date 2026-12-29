"""Semantic, soundscape, and source-wise temporal scoring."""
import statistics
import math

METRICS = {'semantic_single': 'single_source', 'semantic_multi': 'multi_source', 'soundscape': 'soundscape'}
METRICS.update(temporal_sustained='sustained', temporal_transient='transient', temporal_multi='multi_source')
THRESHOLDS = {'semantic_top_k': 5, 'soundscape_top_k': 3, 'temporal_seconds': .7}


def dimension(metric):
    return 'temporal' if metric.startswith('temporal_') else 'semantics'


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
    multi = metric in {'semantic_multi', 'temporal_multi'}
    if (not multi and len(sources) != 1) or (multi and len(sources) < 2):
        raise ValueError('Expected one source for single-source, at least two for multi-source')
    for source in sources:
        predictions = source['pred_classes']
        if not isinstance(predictions, list) or len(predictions) < 5 or len(set(predictions)) != len(predictions):
            raise ValueError('Expected at least five distinct ranked semantic predictions')
        label = source['label']
        accepted = set(equivalents.get(label, [])) | {label}
        hit = int(bool(accepted.intersection(predictions[:5])))
        item = {'source_id': source['id'], 'label': label, 'semantic': hit}
        if metric.startswith('temporal_'):
            offset = source.get('desync_s')
            if offset is not None:
                if not isinstance(offset, (float, int)) or not math.isfinite(offset) or offset < 0:
                    raise ValueError('DeSync must be a finite, nonnegative offset in seconds')
                item.update(desync_s=offset, synchronized=int(offset <= THRESHOLDS['temporal_seconds'] + 1e-6))
            elif hit:
                raise ValueError('Missing DeSync for a semantically present source')
            item['score'] = float(hit and item.get('synchronized', 0))
        result['sources'].append(item)
    result['score'] = statistics.fmean(source.get('score', source['semantic']) for source in result['sources'])
    return result


def summarize(results):
    summary = []
    for metric in METRICS:
        clips = [row for row in results if row['metric'] == metric]
        if clips:
            value = statistics.fmean(row['score'] for row in clips)
            row = {'metric': metric, 'clips': len(clips), 'score': value, 'percent': value * 100}
            if metric.startswith('temporal_'):
                row['semantic_percent'] = 100 * statistics.fmean(statistics.fmean(s['semantic'] for s in c['sources']) for c in clips)
                # Each semantically detected video contributes equally to this diagnostic.
                valid = [[s['synchronized'] for s in c['sources'] if s['semantic']] for c in clips]
                valid = [hits for hits in valid if hits]
                row['conditional_sync_percent'] = 100 * statistics.fmean(statistics.fmean(hits) for hits in valid) if valid else None
            summary.append(row)
    return summary
