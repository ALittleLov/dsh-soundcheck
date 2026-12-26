"""Partial evidence context, without weakening strict evidence alignment."""
from __future__ import annotations
import json
import math
from pathlib import Path
from .bridge import MusicBridge

def _number(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def _validated_transition(obs):
    val=obs.get("value")
    t=obs.get("time_start")
    return (isinstance(val,dict) and set(val)=={"before","after"} and all(_number(x) for x in val.values())
            and _number(t) and obs.get("time_end")==t)

def _compatible(bridge, bundle, obs):
    entry=bridge.observation_types.get(obs.get("observation_type"),{})
    if not (obs.get("target") in entry.get("target_classes",[])
            and (obs.get("source_type") or bundle.get("source_type")) in entry.get("accepted_source_types",[])
            and bundle.get("granularity",{}).get("kind") in entry.get("typical_granularity_kinds",[])):
        return False
    kind=obs["observation_type"]
    t=obs.get("time_start")
    cov=bundle.get("coverage",{})
    if (bundle.get("timebase")!="seconds" or not _number(t) or obs.get("time_end")!=t
        or not _number(cov.get("start")) or not _number(cov.get("end"))
        or not cov["start"]<=t<=cov["end"]):
        return False
    if kind in {"segment_energy_change","segment_onset_rate_change"}:
        unit="dB" if kind=="segment_energy_change" else "events/s"
        return (_validated_transition(obs) and obs.get("unit")==unit
                and (kind!="segment_onset_rate_change" or min(obs["value"].values())>=0))
    if kind=="acoustic_change_point":
        return _number(obs.get("value")) and obs.get("unit")=="s" and obs.get("value")==obs.get("time_start")==obs.get("time_end")
    if kind=="band_energy_change":
        val=obs.get("value")
        return (isinstance(val,dict) and isinstance(val.get("provider_band"),str)
                and _number(val.get("delta_db")) and _number(val.get("delta_share_pp"))
                and abs(val["delta_share_pp"])<=100)
    return False

def _contrast(bundle, observations):
    if bundle.get("timebase")!="seconds":
        return []
    by_time={}
    for obs in observations:
        kind=obs["observation_type"]
        if kind not in {"segment_energy_change","segment_onset_rate_change"}:
            continue
        t=obs["time_start"]
        by_time.setdefault(t,{}).setdefault(kind,[]).append(obs)
    out=[]
    kinds=("segment_energy_change","segment_onset_rate_change")
    times=sorted({o["time_start"] for o in bundle["observations"] if o.get("observation_type") in {"segment_energy_change","segment_onset_rate_change","acoustic_change_point"} and _number(o.get("time_start"))})
    for t0,t1 in zip(times,times[1:]):
        a,b=by_time.get(t0,{}),by_time.get(t1,{})
        if not all(len(d.get(k,[]))==1 for d in (a,b) for k in kinds):
            continue
        pairs=[(a[k][0],b[k][0]) for k in kinds]
        if not all(x["value"]["before"]>x["value"]["after"] and y["value"]["before"]<y["value"]["after"]
                   and x["value"]["after"]==y["value"]["before"] for x,y in pairs):
            continue
        out.append({"relation":"reported_joint_decrease_then_increase","time_start":t0,"time_end":t1,
                    "observation_ids":[o["observation_id"] for p in pairs for o in p],
                    "values":{x["observation_type"]:[x["value"]["before"],x["value"]["after"],y["value"]["after"]] for x,y in pairs},
                    "limits":["Across consecutive reported transitions only; not proof of continuous or complete coverage.","Increase need not return to original levels; no inference of an instrument, section label or musical intention."]})
    return out

def build_reasoning_context(bridge: MusicBridge, knowledge_ids, bundle, task_context=None):
    """Return strict requirements and supplementary clues separately."""
    alignment=bridge.align_evidence(knowledge_ids,bundle,task_context)
    registry=json.loads((Path(bridge.core.root)/"knowledge/indexes/clue-mappings.json").read_text(encoding="utf-8"))
    clues=[o for o in bundle["observations"] if _compatible(bridge,bundle,o)]
    links=[]
    for mapping in registry["mappings"]:
        if mapping["knowledge_id"] not in alignment["knowledge_refs"]:
            continue
        matches=[o for o in clues if o["observation_type"] in mapping["observation_types"]]
        if matches:
            links.append({**mapping,"observation_ids":[o["observation_id"] for o in matches],"status":"supplementary_only"})
    used={i for link in links for i in link["observation_ids"]}
    return {"schema_version":"0.1","bundle_id":bundle["bundle_id"],"knowledge_records":[bridge.core.get_record(i) for i in alignment["knowledge_refs"]],
            "strict_alignment":alignment,"supplementary_links":links,
            "supplementary_observations":[o for o in clues if o["observation_id"] in used],
            "reported_relations":_contrast(bundle,[o for o in clues if o["observation_id"] in used]),
            "claim_conclusion":"not_assessed","boundary":"Supplementary clues support questions and limited descriptive comparisons, never satisfy strict requirements or establish musical roles. Agent must examine evidence and user intent."}
