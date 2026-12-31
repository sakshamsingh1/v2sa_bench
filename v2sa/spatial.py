"""Stereo localization and visual targets for PoV spatial evaluation."""
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .metrics import THRESHOLDS


def lcr(x):
    return 'L' if x < THRESHOLDS['spatial_left_end'] else 'C' if x < THRESHOLDS['spatial_center_end'] else 'R'


def stereo_position(audio, fov):
    if not 0 < fov < 180:
        raise ValueError('Horizontal FOV must be between 0 and 180 degrees.')
    energy = np.sum(audio ** 2, axis=0)
    cue = (energy[0] - energy[1]) / energy.sum() if energy.sum() > 1e-18 else 0.
    angles = np.arange(-90, 91, 2)
    lateral = np.sin(np.radians(angles))
    azimuth = int(angles[np.argmin(np.abs(2 * lateral / (1 + lateral ** 2) - cue))])
    x = .5 - math.tan(math.radians(azimuth)) / (2 * math.tan(math.radians(fov) / 2))
    return {'azimuth_deg': azimuth, 'audio_x': x, 'audio_lcr': lcr(x)}


def relative_position(audio, rate):
    from scipy.signal import stft
    frequency, _, spectrum = stft(audio, rate, nperseg=4096, noverlap=3072, axis=0)
    magnitude = np.abs(spectrum)
    low = (frequency >= 50) & (frequency <= 620)
    high = (frequency >= 1700) & (frequency <= 4600)
    if not low.any() or not high.any():
        raise ValueError('Audio sample rate does not cover the spatial cue bands.')
    phase = np.angle(spectrum[low, 0]) - np.angle(spectrum[low, 1])
    delays = np.angle(np.exp(1j * phase)) / (2 * np.pi * frequency[low, None])
    histogram, edges = np.histogram(delays, 400, (-.00088, .00088),
                                    weights=magnitude[low, 0] + magnitude[low, 1])
    peak = int(histogram.argmax())
    itd = (edges[peak] + edges[peak + 1]) / 2 / .00086
    levels = 20 * np.log10((magnitude[high, 0] + 1e-12) / (magnitude[high, 1] + 1e-12))
    histogram, edges = np.histogram(levels, 400, (-24, 24),
                                    weights=magnitude[high, 0] + magnitude[high, 1])
    peak = int(histogram.argmax())
    ild = (edges[peak] + edges[peak + 1]) / 2 / 24
    return float((1 - np.clip((itd + ild) / 2, -1, 1)) / 2)


def mask_centers(source, contiguous=True):
    from .video import MaskSequence
    masks = MaskSequence(source['mask'], source.get('mask_prefix', ''))
    try:
        if not masks.paths:
            raise ValueError(f'No source masks: {source["mask"]}')
        if contiguous and [Path(p).name for p in masks.paths] != [f'mask_{i:04d}.png' for i in range(len(masks.paths))]:
            raise ValueError('Source masks must be a contiguous frame sequence.')
        centers = []
        for index in range(len(masks.paths)):
            mask = masks.read(index)
            if mask.shape[1] < 2:
                raise ValueError('Source mask width must be at least two pixels.')
            x = np.nonzero(mask)[1]
            centers.append(float(np.median(x) / (mask.shape[1] - 1)) if len(x) else np.nan)
        return np.asarray(centers)
    finally:
        masks.close()


def moving_targets(centers, fps, duration):
    valid = np.isfinite(centers)
    if not valid.any():
        raise ValueError('No visible source masks.')
    interpolated = np.interp(np.arange(len(centers)), np.flatnonzero(valid), centers[valid])
    windows = []
    for index in range(round(duration)):
        start, end = round(index * fps), min(round((index + 1) * fps), len(centers))
        visible = valid[start:end]
        if not len(visible) or 2 * np.count_nonzero(~visible) > len(visible):
            continue
        x = float(np.median(interpolated[start:end]))
        windows.append({'index': index, 'visual_x': x, 'visual_lcr': lcr(x)})
    if not windows:
        raise ValueError('No valid one-second source windows.')
    return windows


def observe(record):
    """Attach fresh localization observations; never read cached scores."""
    multi = record['metric'] == 'spatial_multi'
    if record['metric'] == 'spatial_moving':
        import av
        with av.open(record['video']) as video:
            stream = video.streams.video[0]
            fps = float(stream.average_rate)
            duration = float(stream.duration * stream.time_base) if stream.duration is not None else video.duration / 1e6
        targets = moving_targets(mask_centers(record['sources'][0]), fps, duration)
    for source in record['sources']:
        audio, rate = sf.read(source['source_audio'] if multi else record['audio'], always_2d=True)
        if audio.shape[1] != 2 or len(audio) < 2 or not np.isfinite(audio).all():
            raise ValueError('Spatial evaluation requires finite, two-channel audio.')
        if multi:
            centers = mask_centers(source, contiguous=False)
            if not np.isfinite(centers).all():
                raise ValueError('Multi-source spatial masks must be visible in every frame.')
            source['visual_x'] = float(np.median(centers))
            source['audio_x'] = relative_position(audio, rate)
        else:
            windows = [{'index': 0, 'visual_lcr': record['visual_lcr']}] if record['metric'] == 'spatial_static' else targets
            source['spatial_windows'] = []
            for target in windows:
                segment = audio if record['metric'] == 'spatial_static' else audio[round(target['index'] * rate):round((target['index'] + 1) * rate)]
                if len(segment) < 2:
                    raise ValueError('Audio does not cover an evaluated spatial window.')
                source['spatial_windows'].append({**target, **stereo_position(segment, record['fov_deg'])})
