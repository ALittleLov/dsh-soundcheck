"""Optional P33 comparison of two vocal estimates and one tagger. Standard library only."""
from __future__ import annotations

import hashlib
import json
import math
from .evidence_review import _digest, _windows, diagnose, THRESHOLD
from .evidence_validation import number, require

RULES = '8549dfb97e8da093d92a94e86cbb4033b67ff18ddf6eb732f136b38e3517826e'
MODELS = {
    'htdemucs_6s_fp16weights.onnx': '7ce55792e2231c93fbf92de95f5fd5b3a5e6c89f7db690dfd693e8f1dce56869',
    'vocals.fp16.onnx': '24cef84aedcd1fe87c0b743ef3370ad34dc1fabf6c9014d6128a75a538c7b668',
    'accompaniment.fp16.onnx': 'd14cea55793cc531a5875f5f4da08207d1c5ab9292e8e0099a104eecb014fcc0',
    'musicnn.onnx': 'a4d64c1dac195bdb118e789ddd38115c68028d26ad692448f5a8748e39490df6'}
TAGS = (
    'guitar', 'classical', 'slow', 'techno', 'strings', 'drums', 'electronic', 'rock',
    'fast', 'piano', 'ambient', 'beat', 'violin', 'vocal', 'synth', 'female', 'indian',
    'opera', 'male', 'singing', 'vocals', 'no vocals', 'harpsichord', 'loud', 'quiet',
    'flute', 'woman', 'male vocal', 'no vocal', 'pop', 'soft', 'sitar', 'solo', 'man',
    'classic', 'choir', 'voice', 'new age', 'dance', 'male voice', 'female vocal',
    'beats', 'harp', 'cello', 'no voice', 'weird', 'country', 'metal', 'female voice', 'choral')
POS = ('vocal', 'vocals', 'singing', 'voice')
NEG = ('no vocal', 'no vocals', 'no voice')
ROLES = ('mix', 'ht_vocals', 'ht_residual', 'sp_vocals', 'sp_residual')
STEMS = ('vocals', 'accompaniment', 'band_mix')
PARAMS = dict(sample_rate_hz=44100, channels=2, cell_seconds=.5, threshold_dbfs=THRESHOLD,
              min_run_cells=2, large_gap_db=12, low_abs_cosine=.25, tag_window_seconds=3,
              tag_hop_seconds=.5, display_cutoff=.15, positive_tags=list(POS), negative_tags=list(NEG))
LEVELS = ('ht_dbfs', 'sp_dbfs', 'accompaniment_dbfs', 'band_error_dbfs', 'full_error_dbfs')


def digest_json(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def validate_inputs(bundles):
    """Validate the P31 contract and retain the previous class diagnostics."""
    previous = diagnose(bundles)
    require(len(bundles) == 2, 'mixture and classes required')
    mix, classes = bundles
    require(mix['producer'] == dict(name='P30 offline mix analysis', version='1.0')
            and classes['producer'] == dict(name='P31 class RMS from demucs-onnx 0.3.5 htdemucs_6s',
                                             version='1.0'), 'producers')
    n = len(mix['observations'])
    require(6 <= n <= 120, '3 to 60 seconds')
    for row in mix['observations']:
        a = int(44100 * row['time_start'])
        require(row.get('raw_ref') == mix['media_ref'] + f'#frames={a}-{a+22050}', 'PCM frame ref')
    return previous


def _validate(m, original, bundles):
    n = len(bundles[0]['observations'])
    require(isinstance(m, dict) and m.get('format') == 'A33.sources.1'
            and m.get('clock') == 'clip_relative_seconds' and m.get('source_type') == 'model_estimate'
            and m.get('media_ref') == original['media_ref']
            and m.get('bundle_sha256') == list(map(digest_json, bundles))
            and m.get('npz_sha256') == original['provenance']['npz_sha256'], 'measurement linkage')
    require(m.get('rules_sha256') == RULES and m.get('models_sha256') == MODELS
            and m.get('parameters') == PARAMS and m.get('tag_order') == list(TAGS)
            and m.get('roles') == list(ROLES) and m.get('frames') == n * 22050, 'method and clock')
    versions = m.get('versions')
    require(isinstance(versions, dict) and set(versions) == {'numpy','librosa','soxr','onnxruntime','scipy'}
            and all(isinstance(v, str) and v.strip() for v in versions.values()), 'runtime versions')
    for field, keys in [('signals_f64le_sha256', ROLES), ('spleeter_f64le_sha256', STEMS)]:
        d = m.get(field)
        require(isinstance(d, dict) and set(d) == set(keys) and all(map(_digest, d.values())), field)
    require(m['signals_f64le_sha256']['sp_vocals'] == m['spleeter_f64le_sha256']['vocals'],
            'shared Spleeter output')
    require(m.get('payload_sha256') == digest_json({k: v for k, v in m.items() if k != 'payload_sha256'}),
            'numeric payload digest')
    require(isinstance(m.get('cells'), list) and len(m['cells']) == n
            and isinstance(m.get('windows'), list) and len(m['windows']) == n-5, 'measurement counts')
    for i, row in enumerate(m['cells']):
        require(isinstance(row, dict) and set(row) == {*LEVELS, 'start_s', 'cosine'}
                and number(row['start_s']) and row['start_s'] == i/2
                and all(number(row[k]) and -120 <= row[k] <= 120 for k in LEVELS), 'signal cell')
        ht = original['activity']['vocals']['cells'][i]
        require(round(row['ht_dbfs'], 6) == ht['rms_dbfs']
                and (row['ht_dbfs'] >= THRESHOLD) == ht['active'], 'HTDemucs level')
        c = row['cosine']
        require((c is None and min(row['ht_dbfs'], row['sp_dbfs']) == -120)
                or (number(c) and abs(c) <= 1), 'cosine')
    for i, row in enumerate(m['windows']):
        require(isinstance(row, dict) and number(row.get('start_s')) and row['start_s'] == i/2
                and number(row.get('end_s')) and row['end_s'] == i/2+3, 'tag clock')
        logits, mel = row.get('logits'), row.get('mel_f32le_sha256')
        require(isinstance(logits, dict) and isinstance(mel, dict)
                and set(logits) == set(mel) == set(ROLES) and all(map(_digest, mel.values()))
                and all(isinstance(seq, list) and len(seq) == len(TAGS)
                        and all(number(v) and abs(v) <= 1e6 for v in seq) for seq in logits.values()),
                'tag tensor')


def _state(a, b, left, right):
    return 'both' if a and b else left if a else right if b else 'neither'


def _tag_summary(logits):
    def peak(group):
        name = max(group, key=lambda tag: logits[TAGS.index(tag)])
        x = logits[TAGS.index(name)]
        z = math.exp(-abs(x))
        score = (1 if x >= 0 else z) / (1 + z)
        return dict(tag=name, score=score, reaches_cutoff=score >= PARAMS['display_cutoff'])
    p, q = peak(POS), peak(NEG)
    return dict(positive=p, negative=q, state=_state(p['reaches_cutoff'], q['reaches_cutoff'],
                                                    'positive_only', 'negative_only'))


def _runs(active):
    spans = [dict(start_s=a/2, end_s=b/2, cells=b-a, left_censored=a==0,
                  right_censored=b==len(active)) for a,b in _windows(active)]
    return dict(first_pair_s=next((r['start_s'] for r in spans if r['cells'] >= 2), None), runs=spans)


def review_sources(evidence_bundles, measurements):
    """Retain both hypotheses. No model selection, audio loading or injected reference labels."""
    old = validate_inputs(evidence_bundles)
    m = measurements
    _validate(m, old, evidence_bundles)
    cells, spans = [], []
    duration = len(m['cells']) / 2
    for i, row in enumerate(m['cells']):
        a, b, c = row['ht_dbfs'], row['sp_dbfs'], row['cosine']
        h, s = a >= THRESHOLD, b >= THRESHOLD
        flags = []
        if h != s:
            flags.append('activity_disagrees')
        if (h or s) and abs(a-b) >= PARAMS['large_gap_db']:
            flags.append('large_level_gap')
        if h and s and abs(c) < PARAMS['low_abs_cosine']:
            flags.append('low_waveform_similarity')
        cells.append(dict(**row, end_s=(i+1)/2, ht_active=h, sp_active=s, ht_minus_sp_db=a-b,
                          ht_observation_id=old['activity']['vocals']['cells'][i]['observation_id'],
                          state=_state(h,s,'ht_only','sp_only'), flags=flags))
        if flags:
            left, right = max(0, (i-1)/2), min(duration, (i+2)/2)
            if spans and spans[-1][1] >= left:
                spans[-1][1] = right
            else:
                spans.append([left, right])
    tracks = {k: [r[k+'_active'] for r in cells] for k in ('ht','sp')}
    runs = {k: _runs(v) for k,v in tracks.items()}
    windows = []
    for i,row in enumerate(m['windows']):
        pairs = {k: any(b-a >= 2 for a,b in _windows(v[i:i+6])) for k,v in tracks.items()}
        windows.append(dict(start_s=row['start_s'], end_s=row['end_s'], contains_pair=pairs,
                            tags={k:_tag_summary(row['logits'][k]) for k in ROLES}))
    return dict(format='A33.review.1', clock=old['clock'], media_ref=old['media_ref'],
                source_type='model_estimate', claim_conclusion='not_assessed',
                provenance={k:v for k,v in m.items() if k not in ('cells','windows','format','tag_order')},
                models=dict(ht='HTDemucs 6s, six classes, supplied P31 cache',
                            sp='Spleeter 2stems, one two-head system, low 1024 STFT bins',
                            tags='MusicNN MTT, shared across all five views'),
                classes=old['activity'], cells=cells, vocals=runs,
                first_pair_disagrees=runs['ht']['first_pair_s'] != runs['sp']['first_pair_s'],
                review_spans_s=spans, tag_windows=windows,
                limits=[
                    'Two vocal separation estimates share one mix. Their errors can coincide. '
                    'Thresholds do not verify source identity, silence, performers or exact entrances.',
                    'The supplied HTDemucs cache has a declared model lineage. Hashes check internal '
                    'links, not authenticity. Spleeter has no separate drum or bass output.',
                    'Spleeter uses 44100 Hz per Deezer despite 41000 in conversion metadata. High bands '
                    'are suppressed. Padding, bandwidth and latency can change levels or cosine.',
                    'MusicNN scores describe overlapping three-second inputs, not calibrated probabilities '
                    'or half-second cues. Only mix bypasses the separators. Stem and mix-minus-stem '
                    'probes share the tagger and depend on estimates outside its usual input domain.',
                    'Review spans cover discrepancies. Check the audio or independent sources even '
                    'when none are flagged. Neither system is selected as ground truth.'])
