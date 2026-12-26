"""Assemble a bounded, explicit evidence workspace for the host Agent.

This is not automatic fact extraction or adjudication. Bundle boundaries,
provenance, media identity and timebase remain visible.
"""
from __future__ import annotations
from .relations import check_requests, compare, guides
from .reasoning import build_reasoning_context

MAX_BUNDLES = 8
MAX_OBSERVATIONS = 10000

def assemble_context(bridge, knowledge_ids, evidence_bundles, task_context=None, relation_requests=None):
    if not isinstance(evidence_bundles, list) or not 1 <= len(evidence_bundles) <= MAX_BUNDLES:
        raise ValueError("evidence_bundles must contain 1–8 bundles")
    # Deduplication of observation IDs must be local to each bundle. There is
    # no globally unique observation-ID assumption.
    seen = set()
    total = 0
    for b in evidence_bundles:
        if not isinstance(b, dict):
            raise TypeError("each bundle must be an object")
        bid = b.get("bundle_id")
        if not isinstance(bid, str) or not bid.strip() or bid in seen:
            raise ValueError("Each bundle requires a unique nonempty bundle_id")
        seen.add(bid)
        if not isinstance(b.get("observations"), list):
            raise ValueError("each bundle must have observations")
        total += len(b["observations"])
    if total > MAX_OBSERVATIONS:
        raise ValueError("Too many observations; select a smaller relevant passage first")
    plan = bridge.build_evidence_plan(knowledge_ids, task_context)
    records = [bridge.core.get_record(x["knowledge_id"]) for x in plan["knowledge_refs"]]
    packets = []
    for bundle in evidence_bundles:
        local = build_reasoning_context(bridge, knowledge_ids, bundle, task_context)
        strict = local["strict_alignment"]
        selected = set()
        for r in strict["requirements"]:
            selected.update(r["matched_observation_ids"])
            selected.update(r["candidate_observation_ids"])
            # Preserve the actual values of rejected typed candidates for audit;
            # they cannot be misread as accepted if read through the mapping.
            selected.update(x["observation_id"] for x in r["rejected_observations"])
        for link in local["supplementary_links"]:
            selected.update(link["observation_ids"])
        normalized = [dict(o, source_type=o.get("source_type") or bundle["source_type"]) for o in bundle["observations"]]
        visible = [o for o in normalized if o["observation_id"] in selected]
        # Unmapped observations can still matter, especially for style profiles
        # with no structured requirements. Keep them explicitly unclassified.
        unclassified = [o for o in normalized if o["observation_id"] not in selected]
        packets.append({
            "bundle_id": bundle["bundle_id"],
            "media_ref": bundle.get("media_ref"),
            "strict_alignment": strict,
            "observations": visible,
            "unclassified_observations": unclassified,
            "supplementary_links": local["supplementary_links"],
            "reported_relations": local["reported_relations"],
        })
    if relation_requests is not None:
        check_requests(relation_requests, evidence_bundles)
        for packet, bundle in zip(packets, evidence_bundles):
            packet["relation_results"] = [
                compare(bridge, bundle, r) for r in relation_requests
                if r["bundle_id"] == bundle["bundle_id"]
            ]
    # Index where each requirement has metadata-compatible evidence, not a
    # cross-bundle match. Same media_ref is a caller-provided correspondence,
    # not an independently verified identity or time alignment.
    index=[]
    for req in plan["requirements"]:
        key=(req["knowledge_id"],req["requirement_id"])
        locations=[]
        for packet in packets:
            r=next(x for x in packet["strict_alignment"]["requirements"] if (x["knowledge_id"],x["requirement_id"])==key)
            locations.append({"bundle_id":packet["bundle_id"],"status":r["status"],
                              "matched_observation_ids":r["matched_observation_ids"],
                              "candidate_observation_ids":r["candidate_observation_ids"]})
        index.append({"knowledge_id":key[0],"requirement_id":key[1],"locations":locations})
    refs=[p["media_ref"] for p in packets]
    timebases=[p["strict_alignment"]["provenance"]["timebase"] for p in packets]
    shared_ref=all(isinstance(x,str) and x.strip() for x in refs) and len(set(refs))==1
    shared_timebase=all(x in {"seconds","score_position","bar_beat"} for x in timebases) and len(set(timebases))==1
    result = {
        "schema_version":"0.2" if relation_requests is not None else "0.1",
        "knowledge_records":records,
        "evidence_plan":plan,
        "bundle_packets":packets,
        "requirement_locations":index,
        "correspondence":{
            "media_ref_status":"single_bundle" if len(packets)==1 else ("same_declared_ref" if shared_ref else "not_established"),
            "timebase_status":"single_bundle" if len(packets)==1 else ("same_declared_unit" if shared_timebase else "not_established"),
            "cross_bundle_alignment":"not_performed",
        },
        "claim_conclusion":"not_assessed",
        "boundary":"Do not union metadata matches into a musical verdict. Inspect values and limits. Bundle_id qualifies every observation_id. Same declared media_ref or timebase does not prove synchronization, same recording, independent corroboration or matched coverage. No time conversion, cross-bundle relations, claim scoring or audio analysis is performed. Unclassified observations have no selected mapping, not a musical irrelevance verdict.",
    }
    if relation_requests is not None:
        result["relation_guides"] = guides(bridge.core, knowledge_ids)
    return result
