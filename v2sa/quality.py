"""AudioBox Production Quality using the upstream waveform preprocessing."""
import math
import sys
from pathlib import Path


class QualityEstimator:
    def __init__(self, config):
        if config.get('source_root'):
            sys.path.insert(0, str(Path(config['source_root']).expanduser() / 'src'))
        from audiobox_aesthetics.infer import initialize_predictor
        self.predictor = initialize_predictor(config.get('checkpoint'))

    def __call__(self, items):
        predictions = self.predictor.forward([{'path': item['audio']} for item in items])
        if len(predictions) != len(items):
            raise RuntimeError('AudioBox returned an incomplete batch.')
        results = [{'pq': float(prediction['PQ'])} for prediction in predictions]
        if any(not math.isfinite(result['pq']) for result in results):
            raise ValueError('AudioBox returned a non-finite PQ score.')
        return results
