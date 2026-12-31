import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def observations(source, metadata, utc):
    keys = [(item['role'], item['wire_index']) for item in metadata['model_sensor_keys']]
    if len(set(keys)) != 10 or len(keys) != 10 or any(role != 'l' for role, wire in keys[5:]):
        raise ValueError('Expected FGP ten-sensor layout')
    rows = {key: {} for key in keys}
    invalid = unsynced = 0
    with Path(source).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get('k') != 'i':
                continue
            if event.get('s') != 1:
                unsynced += 1
                continue
            for sample in event['i']:
                if not isinstance(sample, list) or len(sample) < 11:
                    invalid += 1
                    continue
                key = event.get('r'), sample[0]
                if key not in rows:
                    continue
                if not isinstance(sample[3], int):
                    invalid += 1
                    continue
                values = np.asarray(sample[4:11], dtype=float)
                if not np.isfinite(values).all() or values[3:] @ values[3:] < 1e-12:
                    invalid += 1
                    continue
                rows[key][sample[3]] = values[3:]
    gaps = np.full((len(utc), 10), np.inf)
    rates = np.full_like(gaps, np.nan)
    for index, samples in enumerate(rows.values()):
        if len(samples) < 2:
            continue
        times = np.array(sorted(samples), dtype=np.int64)
        quats = np.array([samples[tick] for tick in times])
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        duration = np.diff(times) * 1e-9
        speed = 2 * np.arccos(np.clip(abs((quats[1:] * quats[:-1]).sum(1)), 0, 1)) / duration
        right = np.searchsorted(times, utc).clip(1, len(times) - 1)
        inside = (utc >= times[0]) & (utc <= times[-1])
        exact = (utc == times[right]) | (utc == times[right - 1])
        gaps[inside, index] = np.where(exact, 0., duration[right - 1])[inside]
        good = inside & (duration[right - 1] <= .08)
        rates[good, index] = speed[right[good] - 1]
    return gaps, rates, dict(invalid=invalid, unsynced=unsynced, samples=[len(row) for row in rows.values()])


def events(rates):
    peaks = []
    for side in range(2):
        speed = rates[:, side + 5]
        for start, stop in runs(np.isfinite(speed)):
            filtered = gaussian_filter1d(speed[start:stop], 1.5)
            indices = find_peaks(filtered, height=1.1, prominence=.65, distance=10)[0]
            peaks.extend((int(start + index), side) for index in indices)
    return sorted(peaks)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
