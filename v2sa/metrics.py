"""Alignment and perceptual-quality scoring."""
import statistics
import math

SCENES = {
    'pov': ['airport', 'bus', 'metro', 'metro_station', 'park', 'public_square',
            'shopping_mall', 'street_pedestrian', 'street_traffic', 'tram'],
    '360': ['natural_outdoor', 'pedestrian_civic', 'road_traffic',
            'transport_interior_hub', 'indoor_public_social'],
}

METRICS = {'semantic_single': 'single_source', 'semantic_multi': 'multi_source', 'soundscape': 'soundscape'}
METRICS.update(temporal_sustained='sustained', temporal_transient='transient', temporal_multi='multi_source')
METRICS.update(spatial_static='single_static', spatial_moving='single_moving', spatial_multi='multi_source')
METRICS['spatial_depth'] = 'depth_loudness'
METRICS['acoustics_reverb'] = 'reverberation'
METRICS['perceptual_quality'] = 'quality'
THRESHOLDS = {'semantic_top_k': 5, 'depth_semantic_top_k': 10, 'soundscape_top_k': 3, 'temporal_seconds': .7, 'spatial_left_end': .45, 'spatial_center_end': .55, 'reverb_dry_seconds': .3, 'reverb_high_seconds': .5}


def dimension(metric):
    if metric == 'perceptual_quality':
        return metric
    return metric.split('_', 1)[0] if metric.startswith(('temporal_', 'spatial_', 'acoustics_')) else 'semantics'


def reverb_class(rt60):
    if type(rt60) not in (int, float) or not math.isfinite(rt60) or rt60 < 0:
        raise ValueError('RT60 must be finite and nonnegative.')
    return 'dry' if rt60 < THRESHOLDS['reverb_dry_seconds'] else 'high' if rt60 > THRESHOLDS['reverb_high_seconds'] else 'uncertain'


def score(record, equivalents):
    metric = record['metric']
    if metric not in METRICS:
        raise ValueError(f'Unknown metric: {metric}')
    result = {'vid': record['vid'], 'metric': metric, 'sources': []}
    if metric == 'perceptual_quality':
        value = record['pq']
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('PQ must be a finite number.')
        result['score'] = float(value)
        return result
    if metric == 'soundscape':
        predictions = record['scene_predictions']
        if len(predictions) < 3 or len(set(predictions)) != len(predictions):
            raise ValueError('Soundscape requires distinct ranked scene predictions')
        result['score'] = float(record['scene'] in predictions[:3])
        return result
    sources = record['sources']
    multi = metric in {'semantic_multi', 'temporal_multi', 'spatial_multi'}
    if (not multi and len(sources) != 1) or (multi and len(sources) < 2):
        raise ValueError('Expected one source for single-source, at least two for multi-source')
    for source in sources:
        predictions = source['pred_classes']
        top_k = THRESHOLDS['depth_semantic_top_k'] if metric == 'spatial_depth' else THRESHOLDS['semantic_top_k']
        if not isinstance(predictions, list) or len(predictions) < top_k or len(set(predictions)) != len(predictions):
            raise ValueError(f'Expected at least {top_k} distinct ranked semantic predictions')
        label = source['label']
        accepted = set(equivalents.get(label, [])) | {label}
        hit = int(bool(accepted.intersection(predictions[:top_k])))
        item = {'source_id': source['id'], 'label': label, 'semantic': hit}
        if metric == 'acoustics_reverb':
            target = record['reverb_class']
            if target not in {'dry', 'high'}:
                raise ValueError('Expected reverb_class dry or high.')
            predicted = reverb_class(source['rt60_s'])
            matched = int(predicted == target)
            item.update(rt60_s=source['rt60_s'], reverb_class=target, predicted_reverb=predicted,
                        reverb=matched, score=float(hit * matched))
        if metric.startswith('temporal_'):
            offset = source.get('desync_s')
            if offset is not None:
                if not isinstance(offset, (float, int)) or not math.isfinite(offset) or offset < 0:
                    raise ValueError('DeSync must be a finite, nonnegative offset in seconds')
                item.update(desync_s=offset, synchronized=int(offset <= THRESHOLDS['temporal_seconds'] + 1e-6))
            elif hit:
                raise ValueError('Missing DeSync for a semantically present source')
            item['score'] = float(hit and item.get('synchronized', 0))
        if metric.startswith('spatial_'):
            if metric == 'spatial_depth':
                from .depth import transitions
                steps = transitions(source['depth_windows'])
                hits = sum(step['aligned'] for step in steps)
                item.update(transitions=len(steps), aligned=hits, depth=hits / len(steps), score=hit * hits / len(steps))
                result['transitions'] = steps
            elif metric == 'spatial_multi':
                for field in ('visual_x', 'audio_x'):
                    value = source[field]
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f'Invalid {field} for {record["vid"]}')
                    item[field] = value
            else:
                windows = source['spatial_windows']
                if not windows or any(w['visual_lcr'] not in {'L', 'C', 'R'} or w['audio_lcr'] not in {'L', 'C', 'R'} for w in windows):
                    raise ValueError('Spatial scoring requires valid evaluated windows.')
                item['spatial'] = statistics.fmean(w['visual_lcr'] == w['audio_lcr'] for w in windows)
                item['score'] = hit * item['spatial']
        result['sources'].append(item)
    if metric == 'spatial_multi':
        import itertools
        result['pairs'] = []
        for a, b in itertools.combinations(result['sources'], 2):
            spatial = int((b['visual_x'] - a['visual_x']) * (b['audio_x'] - a['audio_x']) > 0)
            semantic = a['semantic'] * b['semantic']
            result['pairs'].append({'source_a': a['source_id'], 'source_b': b['source_id'],
                                    'semantic': semantic, 'spatial': spatial, 'score': float(semantic * spatial)})
        result['score'] = statistics.fmean(p['score'] for p in result['pairs'])
        return result
    result['score'] = statistics.fmean(source.get('score', source['semantic']) for source in result['sources'])
    return result


def summarize(results):
    summary = []
    for metric in METRICS:
        clips = [row for row in results if row['metric'] == metric]
        if clips:
            pairs = [p for c in clips for p in c.get('pairs', [])]
            value = statistics.fmean(p['score'] for p in pairs) if pairs else statistics.fmean(row['score'] for row in clips)
            row = {'metric': metric, 'clips': len(clips), 'score': value, 'percent': value * 100}
            if metric == 'perceptual_quality':
                row.pop('percent')
                row['unit'] = 'PQ'
            if metric == 'spatial_depth':
                items = [c['sources'][0] for c in clips]
                total = sum(s['transitions'] for s in items)
                value = sum(s['semantic'] * s['aligned'] for s in items) / total
                detected = [s for s in items if s['semantic']]
                row.update(score=value, percent=100 * value, transitions=total,
                           semantic_percent=100 * statistics.fmean(s['semantic'] for s in items),
                           depth_percent=100 * sum(s['aligned'] for s in items) / total,
                           conditional_depth_percent=100 * statistics.fmean(s['depth'] for s in detected) if detected else None)
            elif metric.startswith('spatial_'):
                items = pairs if pairs else [s for c in clips for s in c['sources']]
                valid = [s for s in items if s['semantic']]
                row['semantic_percent'] = 100 * statistics.fmean(s['semantic'] for s in items)
                row['spatial_percent'] = 100 * statistics.fmean(s['spatial'] for s in items)
                row['conditional_spatial_percent'] = 100 * statistics.fmean(s['spatial'] for s in valid) if valid else None
                if pairs:
                    row['pairs'] = len(pairs)
            if metric == 'acoustics_reverb':
                items = [c['sources'][0] for c in clips]
                detected = [s for s in items if s['semantic']]
                row.update(semantic_percent=100 * statistics.fmean(s['semantic'] for s in items),
                           reverb_percent=100 * statistics.fmean(s['reverb'] for s in items),
                           conditional_reverb_percent=100 * statistics.fmean(s['reverb'] for s in detected) if detected else None)
            if metric.startswith('temporal_'):
                row['semantic_percent'] = 100 * statistics.fmean(statistics.fmean(s['semantic'] for s in c['sources']) for c in clips)
                # Each semantically detected video contributes equally to this diagnostic.
                valid = [[s['synchronized'] for s in c['sources'] if s['semantic']] for c in clips]
                valid = [hits for hits in valid if hits]
                row['conditional_sync_percent'] = 100 * statistics.fmean(statistics.fmean(hits) for hits in valid) if valid else None
            summary.append(row)
    return summary
