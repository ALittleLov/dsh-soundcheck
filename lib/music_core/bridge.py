from __future__ import annotations

import hashlib
import json
import re
from typing import Any
from .evidence_validation import validate_bundle

from .core import MusicCore


_SCOPE_DIMENSIONS = ("traditions", "styles", "periods", "regions", "theory_systems", "contexts")
_VALID_SOURCE_TYPES = {
    "native_audio_perception", "engine_measurement", "model_estimate",
    "symbolic_material", "human_annotation", "user_experience",
    "external_reference", "derived_relation"
}


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).casefold().strip())


def _stable_id(prefix: str, payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()[:16]}"


class MusicBridge:
    """Deterministic mediation between Knowledge records and typed evidence.

    This class plans observations and checks declared metadata compatibility.
    It does not decide whether a musical claim is true or false.
    """

    def __init__(self, core: MusicCore):
        self.core = core
        from pathlib import Path
        registry_path = Path(core.root) / "knowledge" / "indexes" / "observation-types.json"
        if registry_path.exists():
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            self.observation_registry_version = registry.get("schema_version", "unknown")
            self.observation_types = {x["id"]: x for x in registry.get("observation_types", [])}
            self.target_ids = {x["id"] for x in registry.get("targets", [])}
        else:
            self.observation_registry_version = "unavailable"
            self.observation_types = {}
            self.target_ids = set()

    def _scope_check(self, record: dict, task_context: dict | None) -> dict:
        task_context = task_context or {}
        scope = record.get("scope") or {}
        dimensions = {}
        saw_match = False
        needs_review = False
        for dim in _SCOPE_DIMENSIONS:
            knowledge_values = scope.get(dim) or []
            task_values = task_context.get(dim) or []
            if not knowledge_values or not task_values:
                status = "not_assessed"
            else:
                kset = {_norm(x) for x in knowledge_values}
                tset = {_norm(x) for x in task_values}
                if kset.intersection(tset):
                    status = "exact_match"
                    saw_match = True
                else:
                    status = "review_needed"
                    needs_review = True
            dimensions[dim] = {
                "status": status,
                "knowledge_values": list(knowledge_values),
                "task_values": list(task_values),
            }
        overall = "review_needed" if needs_review else ("aligned" if saw_match else "not_assessed")
        return {"knowledge_id": record["id"], "status": overall, "dimensions": dimensions}

    def build_evidence_plan(
        self,
        knowledge_ids: list[str],
        task_context: dict | None = None,
    ) -> dict:
        if not isinstance(knowledge_ids, list) or not knowledge_ids:
            raise ValueError("knowledge_ids must be a non-empty list")
        unique_ids = list(dict.fromkeys(knowledge_ids))
        refs = []
        requirements = []
        unmapped_cues = []
        scope_checks = []
        warnings = []

        for knowledge_id in unique_ids:
            record = self.core.get_record(knowledge_id)
            refs.append({
                "knowledge_id": record["id"],
                "canonical_name": record["canonical_name"],
                "record_type": record["record_type"],
            })
            scope_checks.append(self._scope_check(record, task_context))
            structured = record.get("evidence_requirements") or []
            for req in structured:
                requirements.append({
                    "knowledge_id": knowledge_id,
                    **req,
                    "knowledge_scope": record.get("scope") or {},
                })

            # Keep unstructured cues visible but never pretend they are machine-mapped.
            cues = list(record.get("observation_cues") or [])
            for trait in record.get("identity_traits") or []:
                cues.extend(trait.get("observation_cues") or [])
                cues.extend(trait.get("evidence_requirements") or [])
            for cue in cues:
                unmapped_cues.append({"knowledge_id": knowledge_id, "cue": cue})

            if structured and any(req.get("mapping_status") in {"draft", "prototype"} for req in structured):
                warnings.append(
                    f"{knowledge_id} has draft/prototype evidence mappings; treat them as interface guidance, not domain-approved criteria."
                )
            if not structured and cues:
                warnings.append(
                    f"{knowledge_id} has observation guidance but no structured evidence mapping; Agent review is required."
                )
            elif not structured:
                warnings.append(f"{knowledge_id} has no evidence mapping or observation cues.")

        context = {k: list(v) for k, v in (task_context or {}).items() if k in _SCOPE_DIMENSIONS}
        payload = {"knowledge_ids": unique_ids, "task_context": context}
        return {
            "schema_version": "0.1",
            "plan_id": _stable_id("plan", payload),
            "observation_registry_version": self.observation_registry_version,
            "knowledge_refs": refs,
            "task_context": context,
            "requirements": requirements,
            "unmapped_cues": unmapped_cues,
            "scope_checks": scope_checks,
            "warnings": warnings,
            "boundary": (
                "This plan states what evidence could be relevant. It does not assert that the feature occurs, "
                "does not select a tool, and does not replace the Host Agent's musical reasoning."
            ),
        }

    def align_evidence(
        self,
        knowledge_ids: list[str],
        evidence_bundle: dict,
        task_context: dict | None = None,
    ) -> dict:
        if not isinstance(evidence_bundle, dict):
            raise TypeError("evidence_bundle must be an object")
        validate_bundle(evidence_bundle, _VALID_SOURCE_TYPES)
        plan = self.build_evidence_plan(knowledge_ids, task_context)
        obs_by_id = {}
        for obs in evidence_bundle["observations"]:
            if obs["observation_id"] in obs_by_id:
                raise ValueError(f"duplicate observation_id: {obs['observation_id']}")
            obs_by_id[obs["observation_id"]] = obs

        requirement_results = []
        used_observation_ids = set()
        unregistered_observation_ids = [
            obs["observation_id"] for obs in evidence_bundle["observations"]
            if obs["observation_type"] not in self.observation_types
        ]
        for req in plan["requirements"]:
            matched = []
            candidates = []
            rejected = []
            accepted_types = set(req["accepted_observation_types"])
            not_sufficient_types = set(req.get("not_sufficient_observation_types") or [])
            accepted_sources = set(req["accepted_source_types"])
            accepted_granularity = set(req["accepted_granularity_kinds"])

            for obs in evidence_bundle["observations"]:
                oid = obs["observation_id"]
                if obs["observation_type"] in not_sufficient_types:
                    rejected.append({"observation_id": oid, "reason": "explicitly_not_sufficient"})
                    continue
                if obs["observation_type"] not in accepted_types:
                    continue
                target = obs.get("target") or "unknown"
                registry_entry = self.observation_types.get(obs["observation_type"])
                if registry_entry is None:
                    continue
                observation_source_type = obs.get("source_type") or evidence_bundle["source_type"]
                if observation_source_type not in accepted_sources:
                    rejected.append({"observation_id": oid, "reason": "source_incompatible", "observed_source_type": observation_source_type})
                    continue
                if evidence_bundle["granularity"].get("kind") not in accepted_granularity:
                    rejected.append({"observation_id": oid, "reason": "granularity_incompatible"})
                    continue
                if target == "unknown" or target not in self.target_ids:
                    candidates.append(oid)
                    used_observation_ids.add(oid)
                elif target not in set(registry_entry.get("target_classes", [])):
                    rejected.append({"observation_id": oid, "reason": "observation_type_target_incompatible", "observed_target": target})
                elif target == req["required_target"]:
                    matched.append(oid)
                    used_observation_ids.add(oid)
                else:
                    rejected.append({"observation_id": oid, "reason": "target_mismatch", "observed_target": target})

            if matched:
                status = "matched"
                note = "Declared type/source/target/granularity metadata matches. Musical sufficiency and claim truth remain for Agent review."
            elif candidates:
                status = "candidate_only"
                note = "Observation type is relevant, but target is unknown; it cannot satisfy a target-specific requirement."
            elif rejected:
                reasons = {x["reason"] for x in rejected}
                if "observation_type_target_incompatible" in reasons:
                    status = "target_mismatch"
                else:
                    priority = ("source_incompatible", "target_mismatch", "granularity_incompatible")
                    status = next((x for x in priority if x in reasons), "missing")
                note = "A candidate observation was supplied but failed one or more declared compatibility checks."
            else:
                status = "missing"
                note = "No observation of an accepted type was supplied. This is not evidence that the musical feature is absent."

            coverage_requirement = req["coverage_requirement"]
            requirement_results.append({
                "knowledge_id": req["knowledge_id"],
                "requirement_id": req["requirement_id"],
                "mapping_status": req["mapping_status"],
                "status": status,
                "matched_observation_ids": matched,
                "candidate_observation_ids": candidates,
                "rejected_observations": rejected,
                "coverage_review": "not_required" if coverage_requirement in {"any_interval", "unknown"} else "agent_review_required",
                "notes": f"{note} Coverage requirement: {coverage_requirement}. "
                         + ("Runtime cannot determine phrase/cycle completeness from generic time bounds alone." if coverage_requirement not in {"any_interval", "unknown"} else ""),
            })

        if not requirement_results:
            overall = "unmapped"
        elif all(x["status"] == "matched" for x in requirement_results):
            overall = "mapped"
        elif any(x["status"] in {"matched", "candidate_only"} for x in requirement_results):
            overall = "partial"
        else:
            overall = "insufficient"

        warnings = []
        if overall in {"partial", "insufficient", "unmapped"}:
            warnings.append("Unmatched requirements are not evidence of musical absence.")
        if any(x["status"] == "candidate_only" for x in requirement_results):
            warnings.append("At least one candidate observation has an unknown or unregistered target; do not make a target-specific claim from it.")
        if unregistered_observation_ids:
            warnings.append("Some observation types are not in the Core vocabulary and cannot be mapped until registered.")
        if any(x["mapping_status"] in {"draft", "prototype"} for x in requirement_results):
            warnings.append("At least one evidence mapping is draft/prototype; it has not been domain-expert approved.")
        if any(x["coverage_review"] == "agent_review_required" for x in requirement_results):
            warnings.append("Coverage completeness requires musical/contextual review; elapsed seconds alone do not prove a complete phrase or cycle.")
        if any(x["status"] == "review_needed" for x in plan["scope_checks"]):
            warnings.append("At least one knowledge/task scope dimension needs Agent review; non-exact metadata is not automatic exclusion.")

        used = used_observation_ids
        unmapped_observations = [oid for oid in obs_by_id if oid not in used]
        payload = {
            "bundle_id": evidence_bundle["bundle_id"],
            "knowledge_ids": plan["knowledge_refs"],
            "statuses": [x["status"] for x in requirement_results],
        }
        return {
            "schema_version": "0.1",
            "assessment_id": _stable_id("alignment", payload),
            "bundle_id": evidence_bundle["bundle_id"],
            "knowledge_refs": [x["knowledge_id"] for x in plan["knowledge_refs"]],
            "alignment_status": overall,
            "claim_conclusion": "not_assessed",
            "requirements": requirement_results,
            "unmapped_observation_ids": unmapped_observations,
            "unregistered_observation_ids": unregistered_observation_ids,
            "scope_checks": plan["scope_checks"],
            "provenance": {
                "source_type": evidence_bundle["source_type"],
                "source_types_present": sorted({obs.get("source_type") or evidence_bundle["source_type"] for obs in evidence_bundle["observations"]}),
                "producer": evidence_bundle["producer"],
                "derived_from": evidence_bundle.get("derived_from", []),
                "uncertainty": evidence_bundle.get("uncertainty", []),
                "limitations": evidence_bundle.get("limitations", []),
                "coverage": evidence_bundle["coverage"],
                "granularity": evidence_bundle["granularity"],
                "timebase": evidence_bundle.get("timebase", "unknown"),
            },
            "warnings": warnings + plan["warnings"],
            "boundary": (
                "This is metadata-level evidence alignment, not a musical verdict. "
                "A matched observation does not prove the knowledge claim; a missing match does not prove absence. "
                "The Host Agent must inspect the actual observation values, context, alternatives and limitations."
            ),
        }
