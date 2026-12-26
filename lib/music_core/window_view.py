"""Read-only projection of P15, local Python only. No cached cross-bundle joins."""
from bisect import bisect_right
from hashlib import sha256
import json
from .bridge import _VALID_SOURCE_TYPES
from .evidence_validation import require, validate_bundle
from .relations import BEAT, check_requests, compare, us


def window_view(bundle, *, bundle_id, grid_obs, first_bar, bars_per_window,
                tolerance_beats=.1, expand=False, expected_ref=None):
    """Compare occupancy in adjacent equal windows. All note observations or none.

    The digest binds even reused host IDs to this exact JSON snapshot. Events
    remain local to their observation. Never supply a precomputed relation.
    """
    validate_bundle(bundle, _VALID_SOURCE_TYPES)
    require(bundle["bundle_id"] == bundle_id, "bundle identity")
    require(type(first_bar) is int and type(bars_per_window) is int
            and 1 <= bars_per_window <= 8, "window bars")
    observations = bundle["observations"]
    obs = {o["observation_id"]: o for o in observations}
    require(len(obs) == len(observations), "duplicate observation")
    parts = sorted(k for k, o in obs.items() if o["observation_type"] == "note_event")
    bars = list(range(first_bar, first_bar+2*bars_per_window))
    request = dict(operator=BEAT, bundle_id=bundle_id, grid_obs=grid_obs, part_obs=parts,
                   bars=bars, tolerance_beats=tolerance_beats)
    digest = sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":"),
                              allow_nan=False).encode()).hexdigest()
    view_ref = sha256(json.dumps([digest, request], sort_keys=True,
                                 separators=(",", ":")).encode()).hexdigest()
    if expand or expected_ref is not None:
        require(expected_ref == view_ref, "view reference (bundle or request changed)")
    if parts:
        check_requests([request], [bundle])
        r = compare(None, bundle, request)
    else:
        r = dict(status="unavailable", reason="no_note_observations")
    out = dict(view_ref=view_ref, bundle_id=bundle_id, bundle_sha256=digest, grid_obs=grid_obs,
               status=r["status"], operator=BEAT, source_type="derived_relation",
               claim_conclusion="not_assessed")
    if r["status"] not in ("partial", "computed"):
        return dict(out, reason=r["reason"])
    n = bars_per_window
    windows = [bars[:n], bars[n:]]
    grid = obs[grid_obs]["value"]
    start = (first_bar-grid["first_bar"])*4
    times = grid["beat_times_s"][start:start+8*n+1]
    ticks = list(map(us, times))
    out.update(timeline_id=r["timeline_id"], tolerance_beats=tolerance_beats,
               bars=windows, bounds_s=[times[0], times[4*n], times[-1]],
               limits=r["limits"]+["same_relative_bar_not_same_event",
                   "empty_window_not_silence", "off_grid_nominal_only",
                   "unknown_cells_excluded", "no_segmentation_inferred"], parts=[])
    unknown = {tuple(x) for x in r.get("incomplete_cells", [])}
    edges = {(p,a,b): ix for p,a,b,ix in r.get("ambiguous_cells", [])}
    rows = {(row["obs"],row["bar"]):row["cells"] for row in r["rows"]}
    for p in parts:
        v = obs[p]["value"]
        part = dict(obs=p, part_id=v["part_id"], part_label=v.get("part_label"),
                    identity_basis=v["identity_basis"], beats=[])
        outside = [[], []]
        for oid, i in r["off_grid"]:
            if oid != p:
                continue
            pos = us(v["events"][i]["onset_s"])
            j = bisect_right(ticks, pos)-1
            # Nominal intervals, independent of evidence completeness.
            outside[int(j >= 4*n)].append([bars[j//4], j%4+1, i])
        part["nominal_off_grid_events"] = list(map(len, outside))
        if expand:
            part["off_grid_bar_beat_index"] = outside
            part["cells"] = []
        for b in range(1,5):
            sides = []
            for window in windows:
                hits, missing, offsets = [], [], []
                for a in window:
                    cell = rows[p,a][b-1] or []
                    if (p,a,b) in unknown:
                        missing.append(a)
                    elif cell:
                        hits.append(a)
                        offsets.extend(d for i,d in cell)
                    if expand:
                        part["cells"].append(dict(bar=a, beat=b, known=(p,a,b) not in unknown,
                            nominal_index_ms=cell, edge_indices=edges.get((p,a,b),[])))
                sides.append(dict(hit_bars=hits, hit_bars_count=len(hits), unknown_bars=missing,
                                  known_bars_count=n-len(missing),
                                  offset_ms_range=[min(offsets),max(offsets)] if offsets else None))
            left,right = sides
            paired = {}
            for a,z in zip(*windows):
                if a in left["unknown_bars"] or z in right["unknown_bars"]:
                    state = "unknown"
                else:
                    state = {(True,True):"both_hit", (False,False):"both_empty",
                             (True,False):"left_only", (False,True):"right_only"}[
                                 a in left["hit_bars"], z in right["hit_bars"]]
                paired.setdefault(state, []).append([a,z])
            part["beats"].append(dict(beat=b, windows=sides, bar_pairs=paired))
        out["parts"].append(part)
    return out
