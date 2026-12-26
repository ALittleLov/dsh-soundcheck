from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DataAdapterCatalog:
    """Optional capability matcher between an Evidence Plan and available data adapters.

    This catalog does not run adapters, fetch data, rank a winner or assert that a
    particular recording is present. It only reports declared interface compatibility.
    """

    def __init__(self, catalog_path: str | Path):
        self.path = Path(catalog_path).resolve()
        self.catalog = json.loads(self.path.read_text(encoding="utf-8"))
        self.adapters = self.catalog.get("adapters", [])
        ids = [x.get("adapter_id") for x in self.adapters]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate adapter_id in catalog")

    def match_plan(self, evidence_plan: dict[str, Any]) -> dict[str, Any]:
        results = []
        for requirement in evidence_plan.get("requirements", []):
            candidates = []
            for adapter in self.adapters:
                compatible = []
                for observation_type in requirement.get("accepted_observation_types", []):
                    capability = (adapter.get("capabilities") or {}).get(observation_type)
                    if not capability:
                        continue
                    if requirement.get("required_target") not in capability.get("target_classes", []):
                        continue
                    if not set(requirement.get("accepted_source_types", [])) & set(capability.get("source_types", [])):
                        continue
                    if not set(requirement.get("accepted_granularity_kinds", [])) & set(capability.get("granularity_kinds", [])):
                        continue
                    compatible.append(observation_type)
                if compatible:
                    coverage_requirement = requirement.get("coverage_requirement", "unknown")
                    coverage_status = (
                        "declared_capability_match"
                        if coverage_requirement in adapter.get("coverage_capabilities", [])
                        else "runtime_coverage_check_required"
                    )
                    candidates.append({
                        "adapter_id": adapter["adapter_id"],
                        "adapter_name": adapter["name"],
                        "adapter_status": adapter["adapter_status"],
                        "data_availability": adapter["data_availability"],
                        "compatible_observation_types": compatible,
                        "coverage_status": coverage_status,
                        "modalities": adapter.get("modalities", []),
                        "limitations": adapter.get("limitations", []),
                    })
            results.append({
                "knowledge_id": requirement.get("knowledge_id"),
                "requirement_id": requirement.get("requirement_id"),
                "mapping_status": requirement.get("mapping_status"),
                "required_target": requirement.get("required_target"),
                "candidate_count": len(candidates),
                "candidates": candidates,
            })
        return {
            "schema_version": "0.1",
            "plan_id": evidence_plan.get("plan_id"),
            "catalog_status": self.catalog.get("status"),
            "selection_policy": "No adapter is auto-selected. Candidate compatibility is not evidence availability or proof of musical truth.",
            "requirements": results,
        }
