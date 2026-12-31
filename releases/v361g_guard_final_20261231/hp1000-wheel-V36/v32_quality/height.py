import numpy as np

from motion import blocks


def assess(track, samples, holdout=False):
    count = len(track['tracking_valid'])
    native = track['native_camera'][:, 1, 3]
    leveled = track['before_support'][:, 1, 3]
    posture = track['relative_height']
    plane = np.full(count, np.nan)
    if samples is not None:
        indices = samples[:, 0].astype(int)
        np.testing.assert_array_equal(samples[:, 2], leveled[indices])
        np.testing.assert_array_equal(samples[:, 3], posture[indices])
        plane[indices] = samples[:, 1]
    prediction = np.full(count, np.nan)
    stable = np.zeros(count, bool)
    source = np.full(count, 'UNTRACKED', dtype='U20')
    residual = np.full((count, 3), np.nan)
    missing = (track['gap_seconds'][:, 5:] > .2).any(1)
    for block in blocks(track):
        rows = np.arange(block.start, block.stop)
        source[rows] = 'NO_DEPTH_SUPPORT'
        anchors = rows[np.isfinite(plane[block])]
        if holdout:
            anchors = anchors[(anchors - block.start) % 30 == 0]
        if not len(anchors):
            continue
        offsets = leveled[anchors] - plane[anchors]
        left = np.searchsorted(anchors, rows - 90)
        right = np.searchsorted(anchors, rows + 90, side='right')
        bounds, inverse = np.unique(np.stack([left, right], axis=1), axis=0, return_inverse=True)
        for slot, (start, stop) in enumerate(bounds):
            if stop - start < 3:
                continue
            values = offsets[start:stop]
            bias = np.median(values)
            current = rows[inverse.ravel() == slot]
            current = current[(current >= anchors[start]) & (current <= anchors[stop-1])]
            source[current] = 'UNSTABLE_DEPTH'
            if np.median(abs(values - bias)) > .08:
                continue
            stable[current] = True
            prediction[current] = leveled[current] - bias
    for column, series in enumerate((native, leveled, posture)):
        residual[:, column] = abs(series - prediction)
    camera_ok = residual[:, 0] <= .08
    posture_ok = (residual[:, 2] <= .08) & ~missing
    source[stable] = 'CONFLICT'
    source[stable & camera_ok] = 'NATIVE_ONLY'
    source[stable & posture_ok] = 'POSTURE_ONLY'
    source[stable & camera_ok & posture_ok] = 'AGREE'
    return dict(height_m=prediction, evidence=source, residual_m=residual, leg_gap=missing,
                plane_m=plane, timestamps_utc_ns=track['timestamps_utc_ns'])
