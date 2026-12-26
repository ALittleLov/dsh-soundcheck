"""Opt-in comparison of two externally identified F0 series on one declared clock.

Rows are [absolute_seconds, Hz, optional_text]. A missing row, null and zero
have different representations. No audio analysis or automatic part assignment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median, quantiles


_NS = 10**9
_MAX_FRAMES = 100_000
_EPS = 1e-8  # cents, only for inclusive numeric boundary decisions
_STATES = ('no_row', 'null', 'zero', 'positive')


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _number(value, name):
    _check(type(value) in (int, float, str, Decimal), name)
    raw = str(value)
    _check(len(raw) <= 64 and re.fullmatch(
        r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?', raw), name)
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(name) from exc


def _time(value, name, *, step=False):
    if type(value) is str and re.fullmatch('[0-9]{1,32}/[0-9]{1,32}', value):
        a, b = map(int, value.split('/'))
        _check(b, name)
        ns = Fraction(a, b) * _NS
    else:
        ns = Fraction(_number(value, name)) * _NS
    _check(0 <= ns < 2**63, name)
    if step:
        _check(ns >= 1, 'hop must be at least one nanosecond')
        return ns
    _check(ns.denominator == 1, 'sub-nanosecond ' + name)
    return int(ns)


def _text(value):
    return isinstance(value, str) and value and value == value.strip() and value.isprintable()


def _metadata(track):
    keys = ('recording', 'id', 'label', 'kind', 'ref')
    _check(isinstance(track, dict) and set(track) == {*keys, 'rows'}
           and all(_text(track[k]) for k in keys)
           and track['kind'] in ('annotation', 'estimate')
           and isinstance(track['rows'], (list, tuple)), 'source metadata or rows')
    return {k: track[k] for k in keys}


def _read(rows, ticks, side):
    by_time, previous = {}, -1
    for i, row in enumerate(rows):
        name = f'{side} row {i}'
        _check(isinstance(row, (list, tuple)) and len(row) in (2, 3)
               and (len(row) == 2 or isinstance(row[2], str)), name)
        t = _time(row[0], name)
        _check(t > previous, name + ' duplicate or unordered')
        _check(t in ticks, name + ' outside window or off grid')
        previous = t
        hz, status = None, 'null'
        if row[1] is not None:
            value = _number(row[1], name + ' Hz')
            hz = float(value)
            _check(value >= 0 and math.isfinite(hz) and (hz or value == 0), name + ' Hz')
            status = 'positive' if hz else 'zero'
        # Keep original numeric tokens as strings, including rational timestamps.
        raw = [str(row[0]), None if row[1] is None else str(row[1]), *row[2:]]
        by_time[t] = dict(state=status, row_index=i, raw=raw, hz=hz)
    return by_time


def _distribution(values, tolerance):
    n = len(values)
    q = quantiles(values, n=10, method='inclusive') if n > 1 else values
    near = [sum(abs(x - center) <= tolerance + _EPS for x in values)
            for center in (0, 1200, -1200)]
    return dict(n=n, min_cents=min(values, default=None), max_cents=max(values, default=None),
                p10_cents=q[0] if n else None, p90_cents=q[-1] if n else None,
                median_cents=median(values) if n else None, near_unison=near[0],
                near_positive_octave=near[1], near_negative_octave=near[2],
                other=n - sum(near))


def _segments(frames, jump, tolerance):
    """Partition every grid index once. Never measure a step over a gap."""
    segments = []
    first, reason, delta = 0, 'window_start', None
    for i in range(1, len(frames) + 1):
        prev = frames[i-1]['cents']
        this = frames[i]['cents'] if i < len(frames) else None
        diff = None
        if i < len(frames):
            if this is None and prev is None:
                continue
            if this is not None and prev is not None:
                diff = this - prev
                if abs(diff) + _EPS < jump:
                    continue
                next_reason = 'candidate_jump'
            else:
                next_reason = 'pair_lost' if this is None else 'pair_resumed'
        segment = dict(kind='gap' if prev is None else 'paired',
                       first_index=first, last_index=i-1, count=i-first,
                       first_ns=frames[first]['time_ns'], last_ns=frames[i-1]['time_ns'],
                       reason=reason, adjacent_delta_cents=delta)
        if prev is not None:
            segment['distribution'] = _distribution([r['cents'] for r in frames[first:i]], tolerance)
        else:
            segment['states'] = dict(Counter(
                r['left']['state'] + '/' + r['right']['state'] for r in frames[first:i]))
        segments.append(segment)
        if i < len(frames):
            first, reason, delta = i, next_reason, diff
    return segments


def review(left, right, *, start_s, end_s, hop_s, origin_s=0, jump_cents=100, tolerance_cents=50):
    """Compare two window-local row lists. Times are seconds on the recording clock.

    Each track has recording, id, label, ref, kind (annotation/estimate), rows.
    Use decimal strings or exact p/q strings for times. Grid times truncate to
    integer ns. Every supplied row must match an expected time exactly.
    """
    a, b = _metadata(left), _metadata(right)
    _check(a['recording'] == b['recording'] and a['id'] != b['id'],
           'same recording and distinct source ids required')
    start, end = _time(start_s, 'start_s'), _time(end_s, 'end_s')
    origin = _time(origin_s, 'origin_s')
    hop = _time(hop_s, 'hop_s', step=True)
    _check(origin <= start < end, 'invalid origin/window')
    jump = float(_number(jump_cents, 'jump_cents'))
    tol = float(_number(tolerance_cents, 'tolerance_cents'))
    _check(math.isfinite(jump) and jump > _EPS and 0 <= tol < 600 - _EPS, 'invalid thresholds')
    lo, hi = (math.ceil((t-origin) / hop) for t in (start, end))
    _check(1 <= hi-lo <= _MAX_FRAMES, 'expected 1 to 100000 grid points')
    ticks = {origin + k*hop.numerator//hop.denominator: k for k in range(lo, hi)}
    tracks = [_read(src['rows'], ticks, side) for src, side in ((left, 'left'), (right, 'right'))]
    frames, values = [], []
    for t, k in ticks.items():
        x, y = (d.get(t, dict(state='no_row', row_index=None, raw=None, hz=None)) for d in tracks)
        cents = None
        if x['state'] == y['state'] == 'positive':
            cents = 1200 * (math.log2(y['hz']) - math.log2(x['hz']))
            values.append(cents)
        frames.append(dict(time_ns=t, grid_index=k, left=x, right=y, cents=cents))
    counts = dict(ticks=len(frames), paired=len(values), unpaired=len(frames)-len(values))
    for side in ('left', 'right'):
        states = Counter(r[side]['state'] for r in frames)
        counts[side] = {s: states[s] for s in _STATES}
    return dict(format='pair_pitch_review.1', sources=dict(left=a, right=b),
                policy=dict(window_ns=[start, end], interval='[start,end)', origin_ns=origin,
                            hop_s=str(hop / _NS), grid='origin_ns + floor(k * hop_s * 1e9)',
                            pairing='exact positive Hz', cents='1200 log2(right / left)',
                            tolerance_cents=tol, jump_cents=jump, inclusive_epsilon_cents=_EPS,
                            split='unpaired or absolute adjacent delta >= jump_cents',
                            quantiles='inclusive linear, index (n-1)*p', segment_indices='inclusive'),
                counts=counts, distribution=_distribution(values, tol),
                segments=_segments(frames, jump, tol), frames=frames,
                limits=['Source identities and clock supplied externally, unverified.',
                        'Gaps describe absent paired evidence. No inference of silence.',
                        'Samples and candidate splits cannot establish notes, onsets or slides.'])


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='JSON object of review keyword arguments')
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding='utf-8'), parse_float=Decimal,
                          object_pairs_hook=_unique)
        result = review(**data)
        print(json.dumps(result, allow_nan=False, separators=(',', ':')))
    except (TypeError, ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
