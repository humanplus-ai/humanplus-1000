import argparse
import json
from pathlib import Path
import re

import numpy as np


def compare(reference, candidate):
    fields = 0
    for name in ('prepare/base.npz', 'final/smplh.npz', 'height/height.npz'):
        with np.load(reference / name) as expected, np.load(candidate / name) as actual:
            if set(expected.files) != set(actual.files):
                raise ValueError(f'{candidate / name}: different schema')
            for key in expected.files:
                if key in ('support_seconds', 'contact_seconds', 'fit_seconds'):
                    continue
                np.testing.assert_array_equal(expected[key], actual[key], strict=True, err_msg=f'{candidate / name}: {key}')
                fields += 1
    reports = []
    for folder in (reference, candidate):
        events = json.loads((folder / 'audit/events.json').read_text())
        events.pop('final_sha256', None)
        reports.append(events)
    if reports[0] != reports[1]:
        raise ValueError(f'{candidate}: different review events')
    return fields


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare identical upstream runs without timing fields')
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('sessions', nargs='+')
    args = parser.parse_args()
    for session in args.sessions:
        if not re.fullmatch(r'session_[0-9]{8}_[0-9]{6}', session):
            parser.error('Invalid session name')
        count = compare(args.reference / session, args.candidate / session)
        print(session, count, 'arrays and review events identical')
