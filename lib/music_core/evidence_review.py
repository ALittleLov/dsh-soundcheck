"""Optional review of P31 half-second observations. No audio, models or truth lookup.

Supply signal measurements separately. These checks establish
internal consistency of the caller's data, never authenticity or part identity.
"""
from __future__ import annotations

from itertools import combinations, groupby
from math import log2
import re
from statistics import median

from .bridge import MusicBridge
from .context_packet import assemble_context, MAX_OBSERVATIONS
from .evidence_validation import number, require, validate_bundle

LABELS = ('bass', 'drums', 'guitar', 'vocals')
TRACKS = tuple(sorted((*LABELS, 'other', 'piano')))
PAIRS = tuple(combinations(TRACKS, 2))
THRESHOLD, OFFSET, OVERLAP = -50, 6, 0.25
CENTS = 50
METHODS = ('basic_pitch', 'dettato')


def _digest(x):
    return isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x) is not None


def _grid(bundles):
    require(isinstance(bundles, list) and 1 <= len(bundles) <= 2
            and all(isinstance(b, dict) for b in bundles), 'mix and optional classes')
    mix = bundles[0]
    ref = mix.get('media_ref')
    require(isinstance(ref, str) and ref.startswith('pcm-sha256:') and _digest(ref[11:]), 'PCM ref')
    bins, digest = {}, None
    sources = ('engine_measurement', 'model_estimate')
    for b, source in zip(bundles, sources):
        validate_bundle(b, {source})
        obs = b['observations']
        end = b['coverage']['end']
        require(b['schema_version'] == '1.2' and b.get('timebase') == 'seconds'
                and b['granularity'] == {'kind': 'frame', 'resolution_ms': 500}
                and b['coverage']['start'] == 0 and number(end) and 0 < end <= MAX_OBSERVATIONS / 2
                and end == len(mix['observations']) / 2, 'complete half-second clock')
        require(b.get('media_ref') == ref and b['derived_from'] == [ref], 'shared PCM provenance')
        require(len(obs) == (1 if b is mix else len(LABELS)) * len(mix['observations'])
                and len({o['observation_id'] for o in obs}) == len(obs), 'observation count and IDs')
        for o in obs:
            t = o.get('time_start')
            require(o.get('source_type', source) == source and number(t) and 0 <= t < end
                    and t * 2 == int(t * 2) and o.get('time_end') == t + .5, 'source and grid')
            val = o['value']
            if b is mix:
                label = 'mix'
                require(o['observation_type'] == 'rms_frame' and o.get('target') == 'full_mix'
                        and number(val) and ((o.get('unit') == 'dBFS' and val <= 0) or
                                             (o.get('unit') == 'normalized_amplitude' and val == 0)),
                        'full mix RMS')
            else:
                require(o['observation_type'] == 'layer_activity' and o.get('target') == 'musical_layers'
                        and isinstance(val, dict) and val.get('class_estimate') in LABELS, 'class activity')
                label, level, flag = val['class_estimate'], val.get('rms_dbfs'), val.get('above_threshold')
                # A31 compares before rounding to six decimals.
                require(number(level) and level >= -120 and val.get('threshold_dbfs') == THRESHOLD
                        and type(flag) is bool and (level == THRESHOLD or (level > THRESHOLD) == flag),
                        'class RMS or threshold')
                raw = o.get('raw_ref')
                require(isinstance(raw, str) and raw.startswith('npz-sha256:') and _digest(raw[11:75])
                        and raw[75:] == '#' + label and digest in (None, raw[11:75]), 'class signal ref')
                digest = raw[11:75]
            require((label, t) not in bins, 'duplicate bin')
            bins[label, t] = o
    require(sum(len(b['observations']) for b in bundles) <= MAX_OBSERVATIONS, 'observation limit')
    require(len(bundles) == 1 or mix['bundle_id'] != bundles[1]['bundle_id'], 'bundle IDs')
    return bins, digest


def _check_signal(sig, ref, digest, n, bins):
    require(digest and isinstance(sig, dict) and sig.get('format') == 'A32.signal.1'
            and sig.get('source_type') == 'model_estimate' and sig.get('media_ref') == ref
            and sig.get('npz_sha256') == digest and _digest(sig.get('vocals_pcm_sha256'))
            and type(sig.get('clipped_samples')) is int and 0 <= sig['clipped_samples'] <= n * 44100,
            'class and pitch signal linkage')
    require(isinstance(sig.get('rows'), list) and len(sig['rows']) == n, 'signal count')
    for i, row in enumerate(sig['rows']):
        require(isinstance(row, dict) and number(row.get('start_s')) and row['start_s'] == i / 2,
                'signal grid')
        levels, cos = row.get('dbfs'), row.get('cos')
        require(isinstance(levels, dict) and set(levels) == set(TRACKS)
                and all(number(x) and x >= -120 for x in levels.values()), 'signal levels')
        require(isinstance(cos, dict) and set(cos) == {'/'.join(p) for p in PAIRS}
                and all(x is None or (number(x) and abs(x) <= 1) for x in cos.values()), 'cosines')
        for label in LABELS:
            value = bins[label, i / 2]['value']
            require(round(levels[label], 6) == value['rms_dbfs']
                    and (levels[label] >= THRESHOLD) == value['above_threshold'], 'signal RMS mismatch')


def _windows(active):
    for on, chunk in groupby(range(len(active)), key=active.__getitem__):
        if on:
            ix = list(chunk)
            yield ix[0], ix[-1] + 1


def _first(active, count):
    return next((a / 2 for a, b in _windows(active) if b - a >= count), None)


def _overlaps(row, label):
    out = []
    for other in TRACKS:
        if other == label:
            continue
        cosine = row['cos']['/'.join(sorted((label, other)))]
        delta = row['dbfs'][other] - row['dbfs'][label]
        if delta >= OFFSET and cosine is not None and abs(cosine) >= OVERLAP:
            out.append(other)
    return out


def _activity(bins, label, n, signal):
    cells = []
    for i in range(n):
        ob = bins[label, i / 2]
        v = ob['value']
        x = v['rms_dbfs']
        overlap = None if signal is None else _overlaps(signal['rows'][i], label)
        cells.append(dict(start_s=i / 2, observation_id=ob['observation_id'], rms_dbfs=x,
                          active=v['above_threshold'], overlap_with=overlap,
                          threshold_sensitive=THRESHOLD - OFFSET <= x < THRESHOLD + OFFSET))
    active = [x['active'] for x in cells]
    runs = [dict(start_s=a / 2, end_s=b / 2, cells=b-a,
                 review_span_s=[max(0, a-1) / 2, min(b, a+2) / 2])
            for a, b in _windows(active)]
    pairs = [r for r in runs if r['cells'] >= 2]
    first = _first(active, 2)
    weaker, stronger = (_first([x['rms_dbfs'] >= threshold for x in cells], 2)
                        for threshold in (THRESHOLD - OFFSET, THRESHOLD + OFFSET))
    flags, common = [], None
    if first is None:
        flags.append('no_pair_in_clip')
    else:
        if first == 0:
            flags.append('left_censored')
        if pairs[0]['cells'] == 2:
            flags.append('right_censored_at_pair' if pairs[0]['end_s'] == n / 2
                         else 'interrupted_after_pair')
        if len(pairs) > 1:
            flags.append('later_pair_run')
        if signal is not None:
            j = int(first * 2)
            common = sorted(set(cells[j]['overlap_with']).intersection(cells[j+1]['overlap_with']))
            if common:
                flags.append('same_stronger_overlap')
    if weaker != first or stronger != first:
        flags.append('threshold_sensitive')
    return dict(first_pair_s=first, first_flags=flags, common_overlap=common,
                sensitivity=dict(first_pair_at_minus56_s=weaker, first_pair_at_minus44_s=stronger,
                                 first_three_s=_first(active, 3)), runs=runs, cells=cells)


def _check_pitch(pitch, ref, signal, n):
    require(isinstance(pitch, dict) and set(pitch) in ({'mix'}, {'mix', 'vocals'}), 'pitch roles')
    model_ids = {}
    for role, data in pitch.items():
        require(isinstance(data, dict) and data.get('format') == 'A31.1' and data.get('role') == role
                and data.get('source_type') == 'model_estimate' and data.get('columns') ==
                ['relative_seconds', 'basic_pitch_top3_hz', 'dettato_top3_hz'], 'pitch schema')
        versions, models = data.get('versions'), data.get('model_sha256')
        require(isinstance(versions, dict) and _digest(versions.get('model_sha256'))
                and _digest(data.get('engine_polyphonic_sha256')) and isinstance(models, dict)
                and _digest(models.get('hcqt.onnx')) and _digest(models.get('lanenet_body.onnx')),
                'pitch method provenance')
        model_ids[role] = {'basic_pitch': versions['model_sha256'],
                           'dettato_code': data['engine_polyphonic_sha256'],
                           'hcqt': models['hcqt.onnx'], 'lanenet': models['lanenet_body.onnx']}
        digest = data.get('input_pcm_sha256')
        if role == 'mix':
            require(digest == ref[11:], 'mixture PCM')
        else:
            require(signal is not None and _digest(models.get('htdemucs_6s_fp16weights.onnx'))
                    and digest == signal['vocals_pcm_sha256']
                    and type(data.get('estimated_vocal_samples_clipped')) is int
                    and data['estimated_vocal_samples_clipped'] == signal['clipped_samples'],
                    'vocals need signal-linked PCM')
        rows = data.get('frames')
        require(isinstance(rows, list) and len(rows) == n * 25, 'pitch count')
        for i, row in enumerate(rows):
            require(isinstance(row, list) and len(row) == 3 and number(row[0])
                    and row[0] == (2*i + 1) / 100, 'pitch clock')
            for hz in row[1:]:
                require(isinstance(hz, list) and len(hz) <= 3
                        and all(number(f) and 0 < f <= 22050 for f in hz)
                        and len(set(hz)) == len(hz), 'ranked pitch frequencies')
    require(all(x == model_ids['mix'] for x in model_ids.values()), 'pitch methods must match across roles')
    return model_ids['mix']


def _delta(a, b):
    return 12 * (log2(b) - log2(a)) if a is not None and b is not None else None


def _matching(a, b):
    return abs(_delta(a, b)) * 100 <= CENTS + 1e-8


def _compare(left, right, levels):
    paired = [(a, b) for a, b in zip(left, right) if a and b]
    agree = sum(_matching(a[0], b[0]) for a, b in paired)
    shared = sum(any(_matching(f, g) for f in a for g in b) for a, b in paired)
    diff = _delta(*levels)
    flags = []
    if len(paired) * 2 < len(left):
        flags.append('sparse_overlap')
    if agree * 2 < len(paired):
        flags.append('top1_majority_differs')
    if diff is not None and abs(diff) * 100 > CENTS + 1e-8:
        flags.append('medians_differ')
    return dict(paired=len(paired), top1_agree=agree, top3_intersect=shared,
                median_delta_cents=None if diff is None else round(diff * 100, 4), flags=flags)


def _pitch(pitch, n, pair):
    tracks = {f'{role}.{m}': [r[j] for r in pitch[role]['frames']]
              for role in sorted(pitch) for j, m in enumerate(METHODS, 1)}
    comparisons = [(f'{r}.basic_pitch', f'{r}.dettato') for r in sorted(pitch)]
    if 'vocals' in pitch:
        comparisons.extend((f'mix.{m}', f'vocals.{m}') for m in METHODS)

    def window(a, b):
        start, stop = round(a * 50), round(b * 50)
        values = {k: v[start:stop] for k, v in tracks.items()}
        top = {k: [row[0] for row in v if row] for k, v in values.items()}
        levels = {k: median(hz) if 2 * len(hz) >= stop - start else None for k, hz in top.items()}
        return dict(span_s=[a, b], centers=stop-start, available={k: len(v) for k, v in top.items()},
                    median_hz=levels, comparisons={l + '/' + r: _compare(values[l], values[r],
                                                (levels[l], levels[r])) for l, r in comparisons})

    out = dict(source_type='model_estimate', cells=[window(i/2, (i+1)/2) for i in range(n)])
    if pair is not None:
        require(isinstance(pair, (list, tuple)) and len(pair) == 4
                and all(number(t) and 0 <= t <= n/2 and round(t * 50) / 50 == t for t in pair)
                and pair[0] < pair[1] <= pair[2] < pair[3],
                'two ordered, non-overlapping spans at 20 ms boundaries')
        spans = [window(*pair[:2]), window(*pair[2:])]
        change = {k: _delta(*(w['median_hz'][k] for w in spans)) for k in tracks}
        agreement = {}
        for l, r in comparisons:
            if change[l] is None or change[r] is None:
                status = 'not_compared'
            else:
                status = ('different' if abs(change[r] - change[l]) * 100 > CENTS + 1e-8
                          else 'within_tolerance')
            agreement[l + '/' + r] = status
        out['pair'] = dict(windows=spans, movement_semitones=change, movement_comparison=agreement)
    return out


def diagnose(evidence_bundles, *, pitch=None, signal=None, pair=None):
    """Summarize a clip, preserving model provenance and all threshold runs.

    Inputs are P31 mix, optional classes in that order, plus optional role-keyed
    A31.1 pitch and A32.signal.1 numeric data. pair=(a,b,c,d) uses clip seconds.
    """
    bins, digest = _grid(evidence_bundles)
    mix = evidence_bundles[0]
    ref, n = mix['media_ref'], len(mix['observations'])
    if signal is not None:
        _check_signal(signal, ref, digest, n, bins)
    methods = None
    if pitch is not None:
        methods = _check_pitch(pitch, ref, signal, n)
    else:
        require(pair is None, 'pitch required for pair')
    out = dict(format='A32.review.1', clock='clip_relative_seconds', media_ref=ref,
               mix_bundle_id=mix['bundle_id'], class_bundle_id=None, activity=None, pitch=None,
               source_type='model_estimate', claim_conclusion='not_assessed',
               provenance=dict(npz_sha256=digest, signal_supplied=signal is not None,
                               pitch_methods_sha256=methods,
                               pitch_pcm_sha256={r: p['input_pcm_sha256'] for r, p in (pitch or {}).items()},
                               vocals_samples_clipped=None if signal is None else signal['clipped_samples']),
               parameters=dict(cell_ms=500, activity_dbfs=THRESHOLD, first_run_min_cells=2,
                               sensitivity_db=OFFSET, stronger_by_db=OFFSET, abs_cos_min=OVERLAP,
                               pitch_center_ms=20, min_median_coverage=.5, tolerance_cents=CENTS),
               limits=[
                   'Retain all model runs. Review each cue against audio or independent stems before use. '
                   'An unflagged cue still needs verification. Thresholds cannot establish onset or silence.',
                   'Overlap measures shared waveform with a stronger estimate. Leakage, direction and '
                   'musical role remain unresolved. Declared media and PCM links are not authentication.',
                   'Pitch sparsity never negates activity. Mix and estimated vocals can carry different lines. '
                   'Same-input methods are dependent. No octave folding or independent confirmation.',
                   'Class aggregates cannot resolve performers, counts, doubling, written notes or cause.'])
    if digest:
        out['class_bundle_id'] = evidence_bundles[1]['bundle_id']
        out['activity'] = {k: _activity(bins, k, n, signal) for k in LABELS}
    if pitch is not None:
        out['pitch'] = _pitch(pitch, n, pair)
    return out


def review_context(core, question, evidence_bundles=None, *, pitch=None, signal=None, pair=None):
    """Opt-in topic routing, unchanged Core packet and separate descriptive diagnostics."""
    from .question_topics import route_topics
    route = route_topics(core, question)
    ids = route['knowledge_ids']
    if evidence_bundles is None:
        require(pitch is None and signal is None and pair is None, 'evidence for diagnostics')
        return dict(route=route, context=None, diagnostics=None)
    diagnostics = diagnose(evidence_bundles, pitch=pitch, signal=signal, pair=pair)
    packet = assemble_context(MusicBridge(core), ids, evidence_bundles) if ids else None
    return dict(route=route, context=packet, diagnostics=diagnostics)
