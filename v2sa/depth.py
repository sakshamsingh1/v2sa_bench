"""One-second source depth and original-input loudness observations."""
import math

import numpy as np
import soundfile as sf


def transitions(windows):
    """Match the original evaluator: drop missing windows, then take differences."""
    valid = []
    previous = -1
    for window in windows:
        index, depth, rms = window['index'], window['depth_m'], window['rms']
        if type(index) is not int or index <= previous:
            raise ValueError('Depth windows must have increasing integer indices.')
        previous = index
        if depth is None or rms is None:
            continue
        if not all(type(x) in (int, float) and math.isfinite(x) for x in (depth, rms)) or depth <= 0 or rms < 0:
            raise ValueError('Depth must be positive and RMS nonnegative, both finite.')
        valid.append(window)
    if len(valid) < 2:
        raise ValueError('Depth scoring needs at least two valid source windows.')
    return [{'start': a['index'], 'end': b['index'],
             'depth_delta': b['depth_m'] - a['depth_m'], 'rms_delta': b['rms'] - a['rms'],
             'aligned': int((b['depth_m'] - a['depth_m']) * (b['rms'] - a['rms']) < 0)}
            for a, b in zip(valid, valid[1:])]


def observe(record):
    source = record['sources'][0]
    audio, rate = sf.read(record['audio'], dtype='float32', always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Empty or non-finite depth input audio.')
    mono = audio.mean(axis=1)
    energies = [float(np.sqrt(np.mean(mono[start:start + rate] ** 2))) for start in range(0, len(mono), rate)]
    source['depth_windows'] = [{'index': index, 'depth_m': depth, 'rms': energies[index]}
                               for index, depth in enumerate(source['depth_m']) if index < len(energies)]
