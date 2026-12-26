"""Normalize explicitly measured transitions from a historical Soundcheck text report.

Narrow, fail-closed parser for the documented Chinese timeline layout. Does
not interpret the surrounding prose, identify instruments or infer sections.
"""
import hashlib
import re

_NUMBER = r"[+-]?\d+(?:\.\d+)?"
_ROW = re.compile(r"^\s*(\d+):([0-5]\d(?:\.\d+)?)\s+.*?（能量\s*("+_NUMBER+r")→("+_NUMBER+r")\s*dB、起音\s*("+_NUMBER+r")→("+_NUMBER+r")\s*次/秒）")
_BAND = re.compile(r"(B[1-6])\s*("+_NUMBER+r")dB/("+_NUMBER+r")pp")

def import_reported_timeline(text: str, media_ref: str, producer_version=None) -> dict:
    digest=hashlib.sha256(text.encode()).hexdigest()
    observations = []
    times = []
    in_timeline = False
    for line_no,line in enumerate(text.splitlines(),1):
        if line.startswith("[时间线]"):
            in_timeline = True
            continue
        if in_timeline and line.startswith("["):
            break
        if not in_timeline:
            continue
        match = _ROW.match(line)
        if not match:
            if re.match(r"^\s*\d+:\d+", line):
                raise ValueError("Unsupported timestamped timeline row")
            continue
        minute, second, e0, e1, a0, a1 = match.groups()
        t = int(minute)*60+float(second)
        if times and t <= times[-1]:
            raise ValueError("Non-increasing reported timeline")
        if min(float(a0),float(a1)) < 0:
            raise ValueError("Negative onset rate")
        times.append(t)
        for suffix, kind, val, unit in [
            ("energy","segment_energy_change",{"before":float(e0),"after":float(e1)},"dB"),
            ("onsets","segment_onset_rate_change",{"before":float(a0),"after":float(a1)},"events/s"),
            ("boundary","acoustic_change_point",t,"s")]:
            observations.append({"observation_id":f"event-{len(times)}-{suffix}","observation_type":kind,"value":val,"unit":unit,"target":"full_mix","time_start":t,"time_end":t,"raw_ref":f"report:sha256:{digest}:line:{line_no}","method":"Transcribed reported measurement; not independently remeasured."})
        for band, db, pp in _BAND.findall(line):
            observations.append({"observation_id":f"event-{len(times)}-{band}","observation_type":"band_energy_change","value":{"provider_band":band,"delta_db":float(db),"delta_share_pp":float(pp)},"unit":None,"target":"full_mix","time_start":t,"time_end":t,"raw_ref":f"report:sha256:{digest}:line:{line_no}","method":"Provider-defined band; not an instrument attribution."})
    if not times:
        raise ValueError("No supported reported timeline rows")
    return {"schema_version":"1.2","bundle_id":"reported-timeline:"+digest[:16],
            "media_ref":media_ref,"source_type":"engine_measurement","producer":{"name":"Soundcheck historical text report","version":producer_version},
            "timebase":"seconds","coverage":{"start":times[0],"end":times[-1]},"granularity":{"kind":"section","resolution_ms":None},
            "observations":observations,"uncertainty":["Reported transition timestamps are approximate; no new audio analysis performed."],
            "limitations":["Only parsed reported changes are represented; no guarantee of all intervening events.","Full-mix measurements do not identify instruments, musical layers or formal roles."],
            "derived_from":["sha256:"+digest]}
