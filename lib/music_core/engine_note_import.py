"""Optional, offline import of Engine 0.1.6 polyphonic candidate events.

This is an evidence projection, NOT audio processing, source separation,
transcription validation, or a musical verdict. Named input is caller metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

_SCHEMA = "polyphonic-notes/v1"
_ALGORITHM = "dettato-static8-hann-v1"
_MAX_BYTES = 16 * 1024 * 1024
_MAX_NOTES = 100_000
_MAX_CLOCK = 10**8
_HASH = re.compile(r"[a-fA-F0-9]{64}")
_MEDIA = re.compile(r"(?:sha256:[a-fA-F0-9]{64}|[A-Za-z0-9][A-Za-z0-9_.:-]{0,127})")
_TYPES = {"mixture", "named_stem", "unknown"}
_ROW = {"onset", "offset", "pitch", "conf", "slot"}


def _require(ok, field):
    if not ok:
        raise ValueError("Invalid or unsupported " + field)


def _number(x, field, *, cap=_MAX_CLOCK):
    _require(type(x) in (int, float) and -cap <= x <= cap and math.isfinite(x), field)
    return float(x)


def _unique(pairs):
    item = {}
    for k, v in pairs:
        _require(k not in item, "duplicate JSON key")
        item[k] = v
    return item


def _constant(_):
    raise ValueError("Invalid nonfinite JSON constant")


def _float(s):
    value = float(s)
    _require(math.isfinite(value), "nonfinite JSON number")
    return value


def _label(value):
    return isinstance(value, str) and 1 <= len(value) <= 120 and value == value.strip() and value.isprintable()


def import_engine_note_events(raw_json: bytes, *, analyzed_audio_sha256: str,
                              media_ref: str, media_offset_s=0.0,
                              producer_version=None, input_kind="unknown",
                              input_label=None) -> dict:
    """Return an existing-schema bundle, preserved boundaries, and import audit.

    Inputs are Engine's full polyphonic-notes/v1 JSON bytes and caller-declared
    metadata, not Engine --check / --query output. media_offset_s maps input-file
    time to the media clock and is 0 for an uncut file. Raw event times already
    include the Engine analysis interval origin. No audio hash is independently
    verified here: the caller supplies the SHA-256 of the analyzed audio file.
    """
    _require(type(raw_json) is bytes and 0 < len(raw_json) <= _MAX_BYTES, "JSON bytes/size")
    _require(isinstance(analyzed_audio_sha256, str) and _HASH.fullmatch(analyzed_audio_sha256), "analyzed_audio_sha256")
    _require(isinstance(media_ref, str) and _MEDIA.fullmatch(media_ref)
             and "/" not in media_ref and "\\" not in media_ref
             and not re.match(r"^[A-Za-z]:", media_ref), "opaque media_ref")
    offset = _number(media_offset_s, "media_offset_s")
    _require(offset >= 0, "media_offset_s")
    _require(isinstance(input_kind, str) and input_kind in _TYPES, "input_kind")
    _require((input_kind == "named_stem" and _label(input_label)) or
             (input_kind != "named_stem" and input_label is None), "input_label")
    _require(producer_version is None or _label(producer_version), "producer_version")
    try:
        raw = json.loads(raw_json.decode('utf-8'), object_pairs_hook=_unique,
                         parse_constant=_constant, parse_float=_float)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid Engine JSON") from exc
    _require(isinstance(raw, dict) and raw.get("schema") == _SCHEMA
             and raw.get("algorithm") == _ALGORITHM, "Engine schema/algorithm")
    required = {"schema", "algorithm", "interval", "boundary_note", "notes_json", "diagnostics"}
    _require(set(raw) in (required, required | {"cache_key", "cache_hit"})
             and isinstance(raw["boundary_note"], str) and isinstance(raw["diagnostics"], dict),
             "full Engine output")
    if "cache_key" in raw:
        _require(isinstance(raw["cache_key"], str) and _HASH.fullmatch(raw["cache_key"])
                 and type(raw["cache_hit"]) is bool, "Engine cache metadata")
    interval = raw["interval"]
    _require(isinstance(interval, list) and len(interval) == 2, "interval")
    start, end = [_number(t, "interval") for t in interval]
    _require(0 <= start < end and offset+end <= _MAX_CLOCK
             and offset+start < offset+end, "interval/media clock")
    rows = raw["notes_json"]
    _require(isinstance(rows, list) and len(rows) <= _MAX_NOTES, "notes_json")
    raw_ref = "sha256:" + hashlib.sha256(raw_json).hexdigest()
    audio_ref = "sha256:" + analyzed_audio_sha256.lower()
    media_meta = {"declared_input_kind": input_kind, "declared_input_label": input_label,
                  "declared_analyzed_audio_sha256": analyzed_audio_sha256.lower(),
                  "declared_media_offset_s": offset, "media_ref": media_ref,
                  "declared_producer_version": producer_version}
    # Bind input declarations to the stable ID to prevent collision when the
    # same raw result is projected onto a different declared clock or input.
    key = hashlib.sha256(json.dumps([raw_ref, media_meta], sort_keys=True,
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    prefix = "engine-notes:" + key[:24]
    observations, boundary = [], []
    for i, row in enumerate(rows):
        _require(isinstance(row, dict) and set(row) == _ROW, f"notes_json[{i}] fields")
        a = _number(row["onset"], f"notes_json[{i}].onset")
        b = _number(row["offset"], f"notes_json[{i}].offset")
        conf = _number(row["conf"], f"notes_json[{i}].conf", cap=1)
        _require(a < b and offset+a < offset+b and abs(offset+a) <= _MAX_CLOCK
                 and abs(offset+b) <= _MAX_CLOCK, f"notes_json[{i}] time")
        _require(type(row["pitch"]) is int and 21 <= row["pitch"] <= 108, f"notes_json[{i}].pitch")
        _require(type(row["slot"]) is int and row["slot"] in (1, 2), f"notes_json[{i}].slot")
        _require(0 <= conf <= 1, f"notes_json[{i}].conf")
        ref = raw_ref + "#/notes_json/" + str(i)
        if not (start <= a < b <= end):
            boundary.append({"raw_ref": ref, "raw_index": i, "original": row,
                             "media_onset_s": offset+a, "media_offset_s": offset+b,
                             "reason": "event outside or crossing analyzed coverage; not clipped"})
            continue
        observations.append({
            "observation_id": f"{prefix}:{i}", "observation_type": "note_event",
            "value": {"estimated_midi": row["pitch"], "raw_confidence": row["conf"],
                      "raw_slot": row["slot"], "slot_is_identity": False,
                      "declared_input_kind": input_kind, "declared_input_label": input_label,
                      "input_onset_s": row["onset"], "input_offset_s": row["offset"]},
            "unit": "MIDI pitch / seconds", "time_start": offset+a, "time_end": offset+b,
            "uncertainty": "Model estimate; raw confidence is not calibrated correctness.",
            "raw_ref": ref, "target": "unknown", "method": _ALGORITHM})
    bundle = {"schema_version": "1.2", "bundle_id": prefix, "source_type": "model_estimate",
              "producer": {"name": "Music Evidence Engine / " + _ALGORITHM, "version": producer_version},
              "media_ref": media_ref, "timebase": "seconds",
              "coverage": {"start": offset+start, "end": offset+end},
              "granularity": {"kind": "event", "resolution_ms": None},
              "observations": observations,
              "uncertainty": ["Pitch, attack and release can be inaccurate or missed; extra candidates can occur.",
                              "Input metadata, version and clock mapping are caller declarations, not independently verified."],
              "limitations": ["Only events contained in the declared analyzed interval are in this bundle; excluded candidates are preserved in the boundary report.",
                              "Neither an anonymous slot nor a named input establishes individual event identity, melody role, lack of bleed or musical function.",
                              "No inference of repetition, chord function, perceived accent, style or complete-piece meaning. An empty result is not evidence of absence."],
              "derived_from": [raw_ref, audio_ref]}
    return {"bundle": bundle, "boundary_candidates": boundary,
            "audit": {"input": media_meta, "raw_json_sha256": raw_ref[7:],
                      "input_interval_s": interval, "raw_count": len(rows),
                      "contained_count": len(observations), "boundary_count": len(boundary),
                      "raw_boundary_note": raw["boundary_note"],
                      "reported_cache_key": raw.get("cache_key"), "reported_cache_hit": raw.get("cache_hit"),
                      "diagnostics_inferred_by_core": False}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine_json", type=Path)
    p.add_argument("--analyzed-audio-sha256", required=True)
    p.add_argument("--media-ref", required=True)
    p.add_argument("--media-offset-s", type=float, default=0)
    p.add_argument("--producer-version")
    p.add_argument("--input-kind", choices=sorted(_TYPES), default="unknown")
    p.add_argument("--input-label")
    a = p.parse_args()
    try:
        # Bounded read, not an unbounded read_bytes.
        with a.engine_json.open("rb") as stream:
            data = stream.read(_MAX_BYTES+1)
        result = import_engine_note_events(data, analyzed_audio_sha256=a.analyzed_audio_sha256,
                   media_ref=a.media_ref, media_offset_s=a.media_offset_s,
                   producer_version=a.producer_version, input_kind=a.input_kind, input_label=a.input_label)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
