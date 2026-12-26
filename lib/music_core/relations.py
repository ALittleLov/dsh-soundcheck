"""Optional, single-bundle comparisons. These never change alignment status."""
from bisect import bisect_left
from decimal import Decimal
from pathlib import Path
import json
import re

from .evidence_validation import number, require, text
from .reasoning import _compatible, _contrast

BEAT = "beat_placement_v1"
REPORT = "reported_contrast_v1"


class Unavailable(Exception):
    """Well-formed but inadequate evidence."""


def need(condition, reason):
    if not condition:
        raise Unavailable(reason)


def guides(core, ids):
    for key in ids:
        core.get_record(key)
    path = Path(core.root) / "knowledge/indexes/relation-guides.json"
    return [g for g in json.loads(path.read_text(encoding="utf-8")) if g["knowledge_id"] in ids]


def check_requests(requests, bundles):
    require(isinstance(requests, list) and len(requests) <= 8, "relation_requests")
    by_id = {b["bundle_id"]: b for b in bundles}
    total = 0
    for r in requests:
        require(isinstance(r, dict) and r.get("operator") in (BEAT, REPORT), "operator")
        require(text(r.get("bundle_id")) and r["bundle_id"] in by_id, "bundle_id")
        keys = {"operator", "bundle_id"}
        if r["operator"] == REPORT:
            require(r.keys() == keys | {"window_s"}, "reported_contrast_v1 arguments")
            w = r["window_s"]
            require(isinstance(w, list) and len(w) == 2 and all(map(number, w))
                    and w[0] < w[1], "window_s")
            continue
        require(r.keys() <= keys | {"grid_obs", "part_obs", "bars", "tolerance_beats"},
                "beat_placement_v1 arguments")
        parts, bars = r.get("part_obs"), r.get("bars")
        require(text(r.get("grid_obs")) and isinstance(parts, list) and 1 <= len(parts) <= 8
                and all(map(text, parts)) and len(set(parts + [r["grid_obs"]])) == len(parts)+1,
                "unique grid_obs and part_obs")
        require(isinstance(bars, list) and 1 <= len(bars) <= 16
                and all(type(n) is int and n > 0 and n == bars[0]+i for i, n in enumerate(bars)),
                "consecutive bars")
        t = r.get("tolerance_beats", .1)
        require(number(t) and 0 < t < .5, "tolerance_beats")
        for o in by_id[r["bundle_id"]]["observations"]:
            v = o["value"]
            if isinstance(v, dict) and o["observation_id"] in parts + [r["grid_obs"]]:
                for k in ("events", "beat_times_s"):
                    if isinstance(v.get(k), list):
                        total += len(v[k])
    require(total <= 20000, "comparison budget (20000 event and grid entries)")


def us(seconds):
    require(number(seconds) and abs(seconds) < 1e10, "seconds")
    return int(round(Decimal(str(seconds)) * 1000000))


def nearest(times, t):
    j = bisect_left(times, t)
    if j == 0 or (j < len(times) and times[j]-t < t-times[j-1]):
        return j
    return j-1


def spans(times, ratio):
    gaps = [b-a for a, b in zip(times, times[1:])]
    require(gaps and min(gaps) > 0, "strictly increasing beat_times_s")
    return [int(min(left, right) * Decimal(str(ratio)))
            for left, right in zip([gaps[0]]+gaps, gaps+[gaps[-1]])]


def checked_value(obs, bundle, kind, target, sources, units):
    need(obs is not None, "observation_missing")
    need(obs["observation_type"] == kind and obs.get("target") == target, "object_mismatch")
    need(obs.get("source_type", bundle["source_type"]) in sources, "unsupported_source")
    need(obs.get("unit") in units, "unit_mismatch")
    value = obs["value"]
    require(isinstance(value, dict), obs["observation_id"] + ".value")
    need(text(value.get("timeline_id")), "timeline_unknown")
    return value


def compute_beat_placement(bundle, request):
    need(bundle.get("timebase") == "seconds", "seconds_required")
    obs = {o["observation_id"]: o for o in bundle["observations"]}
    grid = checked_value(obs.get(request["grid_obs"]), bundle, "bar_beat_annotation",
                         "rhythmic_structure", ("symbolic_material", "human_annotation",
                                                "derived_relation"), ("seconds",))
    need(grid.get("meter") == [4, 4], "requires_stable_4_4")
    basis = grid.get("downbeat_basis")
    need(basis in ("fixture_annotation", "verified_annotation", "nominal_midi_grid"),
         "unverified_downbeat_basis")
    beats = grid.get("beat_times_s")
    need(isinstance(beats, list) and len(beats) >= 5, "beat_grid_missing")
    times = list(map(us, beats))
    ratio = request.get("tolerance_beats", .1)
    radii = spans(times, ratio)
    need(min(radii) > 0, "sub_microsecond_tolerance")
    first = grid.get("first_bar")
    require(type(first) is int and first > 0, "first_bar")
    bars = request["bars"]
    start = 4 * (bars[0]-first)
    stop = start + 4*len(bars)
    need(0 <= start and stop < len(times), "incomplete_grid")
    cov = bundle["coverage"]
    need(number(cov["start"]) and number(cov["end"]), "coverage_unknown")
    lo, hi = us(cov["start"]), us(cov["end"])
    require(lo <= times[0] and times[-1] <= hi, "grid outside coverage")
    grid_obs = obs[request["grid_obs"]]
    need(number(grid_obs.get("time_start")) and number(grid_obs.get("time_end")), "grid_span_unknown")
    require(lo <= us(grid_obs["time_start"]) <= times[0] and
            times[-1] <= us(grid_obs["time_end"]) <= hi, "grid observation bounds")
    error = grid.get("anchor_error_ms")
    require(error is None or (number(error) and 0 <= error < 1e9), "anchor_error_ms")
    error_us = None if error is None else us(error / 1000)
    resolution = bundle["granularity"]["resolution_ms"]
    need(bundle["granularity"]["kind"] == "event", "event_resolution_required")
    rows, extras, incomplete, seen = [], [], [], set()
    ambiguous = []
    margin = None if error_us is None or resolution is None else error_us + resolution*1000
    for oid in request["part_obs"]:
        v = checked_value(obs.get(oid), bundle, "note_event", "rhythmic_part",
                          ("symbolic_material", "human_annotation"),
                          ("seconds", "seconds; MIDI velocity 1-127"))
        need(v["timeline_id"] == grid["timeline_id"], "timeline_mismatch")
        pid = v.get("part_id")
        need(text(pid) and text(v.get("identity_basis")), "part_identity_unknown")
        require(pid not in seen, "duplicate part_id")
        seen.add(pid)
        events = v.get("events")
        require(isinstance(events, list) and type(v.get("event_count")) is int
                and v["event_count"] == len(events), oid + ".events/count")
        cap = v.get("capture")
        full = False
        if cap is not None:
            require(isinstance(cap, dict) and type(cap.get("complete")) is bool, oid + ".capture")
            full = cap["complete"]
            if full:
                a, b = us(cap.get("start")), us(cap.get("end"))
                require(lo <= a <= b <= hi, oid + ".capture range")
        part = obs[oid]
        need(number(part.get("time_start")) and number(part.get("time_end")), "event_span_unknown")
        left, right = us(part["time_start"]), us(part["time_end"])
        require(lo <= left <= right <= hi, oid + ".event span")
        cells = [[] for _ in range(stop-start)]
        event_times = []
        for idx, event in enumerate(events):
            require(isinstance(event, dict), oid + ".event")
            t = us(event.get("onset_s"))
            require(lo <= t <= hi, oid + ".onset outside coverage")
            require(left <= t <= right, oid + ".onset outside event span")
            if full:
                require(a <= t <= b, oid + ".onset outside capture")
            if "velocity" in event:
                require(type(event["velocity"]) is int and 1 <= event["velocity"] <= 127,
                        oid + ".velocity")
            event_times.append((t, idx))
            j = nearest(times, t)
            d = t-times[j]
            if abs(d) <= radii[j]:
                if start <= j < stop:
                    cells[j-start].append([idx, d/1000])
            elif times[start] <= t < times[stop]:
                extras.append([oid, idx])
        event_times.sort()
        for i, cell in enumerate(cells):
            j = start+i
            # A complete capture is a separate declaration from the span of observed hits.
            # Keep nominal values for audit. A hit near either tolerance edge
            # cannot settle the cell, even when its nominal index is off-grid.
            if margin is not None and margin <= radii[j]:
                candidates = set()
                for edge in (times[j]-radii[j], times[j]+radii[j]):
                    left_idx = bisect_left(event_times, (edge-margin, -1))
                    right_idx = bisect_left(event_times, (edge+margin+1, -1))
                    candidates.update(idx for _, idx in event_times[left_idx:right_idx])
                if candidates:
                    ambiguous.append([oid, bars[i//4], 1+i%4, sorted(candidates)])
            else:
                candidates = None
            known = (full and not candidates and margin is not None and margin <= radii[j]
                     and a <= times[j]-radii[j]-margin and times[j]+radii[j]+margin <= b)
            if not known:
                incomplete.append([oid, bars[i//4], 1+i%4])
                if not cell:
                    cells[i] = None
        for i, bar in enumerate(bars):
            rows.append(dict(part_id=pid, obs=oid, bar=bar, cells=cells[4*i:4*i+4]))
    limits = ["symbolic_events_only" if all(obs[o].get("source_type", bundle["source_type"])
                                          == "symbolic_material" for o in request["part_obs"])
              else "event_positions_only", "accent_not_assessed"]
    if error_us is None:
        limits.append("unknown_anchor_error")
    if basis == "nominal_midi_grid":
        limits.append("nominal_grid_not_perceived_downbeat")
    result = dict(status="partial" if incomplete else "computed", timeline_id=grid["timeline_id"],
                  grid_obs=request["grid_obs"], window_s=[beats[start], beats[stop]],
                  tolerance_beats=ratio, bars=bars, rows=rows, off_grid=extras, limits=limits)
    if ambiguous:
        result["ambiguous_cells"] = ambiguous
    if incomplete:
        result["incomplete_cells"] = incomplete
    return result


def reported_contrast(bridge, bundle, request):
    """Read only the known historical report format. Retain all transition barriers."""
    lo, hi = request["window_s"]
    candidates = []
    lineage = set()
    methods = set()
    kinds = ("segment_energy_change", "segment_onset_rate_change", "acoustic_change_point")
    for o in bundle["observations"]:
        if o["observation_type"] not in kinds:
            continue
        need(number(o.get("time_start")), "transition_time_unknown")
        if not lo <= o["time_start"] <= hi:
            continue
        need(_compatible(bridge, bundle, o), "incompatible_transition")
        match = re.fullmatch(r"report:(sha256:[0-9a-f]{64}):line:[0-9]+", str(o.get("raw_ref")))
        need(match and match[1] in bundle["derived_from"], "report_lineage_unknown")
        lineage.add(match[1])
        need(text(o.get("method")), "method_unknown")
        methods.add(o["method"])
        candidates.append(o)
    need(candidates, "no_reported_observations")
    need(len(lineage) == 1 and len(methods) == 1, "incomparable_reports")
    relations = _contrast(bundle, candidates)
    for relation in relations:
        relation["end_minus_initial"] = {
            k: float(Decimal(str(v[-1]))-Decimal(str(v[0])))
            for k, v in relation["values"].items()
        }
    return dict(status="computed", window_s=[lo, hi], report_ref=next(iter(lineage)),
                relations=relations, inspected_ids=[o["observation_id"] for o in candidates],
                limits=["report_only", "analysis_windows_unverified", "no_event_shape_or_role"])


def compare(bridge, bundle, request):
    result = dict(bundle_id=bundle["bundle_id"], operator=request["operator"],
                  source_type="derived_relation", claim_conclusion="not_assessed")
    try:
        need(bundle.get("timebase") == "seconds", "seconds_required")
        if request["operator"] == BEAT:
            result.update(compute_beat_placement(bundle, request))
        else:
            result.update(reported_contrast(bridge, bundle, request))
    except Unavailable as error:
        result.update(status="unavailable", reason=str(error))
    except ValueError as error:
        result.update(status="invalid_input", reason=str(error))
    return result
