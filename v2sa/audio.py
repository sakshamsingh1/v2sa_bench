"""Validated semantic inputs for PoV and first-order Ambisonics."""
import numpy as np


def semantic_mono(audio, record):
    if audio.ndim != 2 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Audio must contain finite samples in a frames-by-channels array.')
    if record.get('track', 'pov') == '360':
        if audio.shape[1] != 4:
            raise ValueError('360 evaluation requires four-channel FOA audio (W first).')
        return audio[:, 0], 'FOA W (channel 0); no channel averaging or gain change'
    if audio.shape[1] not in (1, 2):
        raise ValueError('PoV evaluation requires one or two audio channels.')
    return audio.mean(1), 'channel mean'
