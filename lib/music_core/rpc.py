from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .core import DATA_ROOT, MusicCore

MAX_REQUEST_CHARS = 1_048_576


def _string(value: Any, name: str, max_length: int = 512) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    value = value.strip()
    if len(value) > max_length:
        raise ValueError(f"{name} exceeds {max_length} characters")
    return value


def _string_list(value: Any, name: str, max_items: int = 32) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > max_items:
        raise ValueError(f"{name} must be an array with at most {max_items} items")
    out = []
    for item in value:
        out.append(_string(item, f"{name} item", 128))
    return out


def _only_keys(args: dict, allowed: set[str]):
    unknown = set(args) - allowed
    if unknown:
        raise ValueError(f"Unsupported argument(s): {', '.join(sorted(unknown))}")


def _status(core: MusicCore) -> dict:
    statuses = Counter()
    types = Counter()
    domains = set()
    for record in core.records.values():
        statuses[record.get("review", {}).get("status", "unknown")] += 1
        types[record.get("record_type", "unknown")] += 1
        domains.update(record.get("domains", []))
    return {
        "product": "music-core",
        "manifest_version": core_manifest_version(core.root),
        "knowledge_record_count": len(core.records),
        "source_record_count": len(core.sources),
        "review_status_counts": dict(sorted(statuses.items())),
        "record_type_counts": dict(sorted(types.items())),
        "domain_count": len(domains),
        "retrieval_index": "in-memory-bm25-topic-v0.4",
        "network_access": False,
        "audio_analysis": False,
    }


def core_manifest_version(root: Path) -> str | None:
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        return manifest.get("version")
    except (OSError, json.JSONDecodeError):
        return None


def dispatch(core: MusicCore, request: dict) -> Any:
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    operation = _string(request.get("operation"), "operation", 64)
    args = request.get("arguments", {})
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")

    if operation == "status":
        _only_keys(args, set())
        return _status(core)

    if operation == "search":
        _only_keys(args, {
            "query", "domains", "record_types", "language", "traditions",
            "styles", "periods", "regions", "theory_systems", "max_results",
            "abstain_on_low_coverage", "min_lexical_coverage"
        })
        query = _string(args.get("query"), "query")
        filters = {
            "domains": _string_list(args.get("domains"), "domains"),
            "record_types": _string_list(args.get("record_types"), "record_types"),
            "language": args.get("language"),
            "traditions": _string_list(args.get("traditions"), "traditions"),
            "styles": _string_list(args.get("styles"), "styles"),
            "periods": _string_list(args.get("periods"), "periods"),
            "regions": _string_list(args.get("regions"), "regions"),
            "theory_systems": _string_list(args.get("theory_systems"), "theory_systems"),
        }
        if filters["language"] is not None:
            filters["language"] = _string(filters["language"], "language", 32)
        return core.search_knowledge(
            query,
            filters=filters,
            max_results=args.get("max_results", 8),
            include_counterexamples=True,
            include_sources=True,
            include_draft=False,
            include_contested=False,
            abstain_on_low_coverage=args.get("abstain_on_low_coverage", False),
            min_lexical_coverage=args.get("min_lexical_coverage", 0.4),
        )

    if operation == "navigate":
        from .navigation import navigate
        _only_keys(args, {"query"})
        return navigate(core, _string(args.get("query"), "query"))

    if operation == "reasoning_context":
        from .bridge import MusicBridge
        from .reasoning import build_reasoning_context
        _only_keys(args, {"knowledge_ids", "evidence_bundle"})
        ids = _string_list(args.get("knowledge_ids"), "knowledge_ids", max_items=20)
        return build_reasoning_context(MusicBridge(core), ids, args.get("evidence_bundle"))

    if operation == "get_relation_guides":
        from .relations import guides
        _only_keys(args, {"knowledge_ids"})
        return guides(core, _string_list(args.get("knowledge_ids"), "knowledge_ids", max_items=20))

    if operation == "assemble_context":
        from .bridge import MusicBridge
        from .context_packet import assemble_context
        _only_keys(args, {"knowledge_ids", "evidence_bundles", "task_context", "relation_requests"})
        ids = _string_list(args.get("knowledge_ids"), "knowledge_ids", max_items=20)
        context = args.get("task_context")
        if context is not None:
            if not isinstance(context, dict):
                raise ValueError("task_context must be an object")
            _only_keys(context, {"traditions", "styles", "periods", "regions", "theory_systems", "contexts"})
            context = {k:_string_list(v,k) for k,v in context.items()}
        return assemble_context(MusicBridge(core), ids, args.get("evidence_bundles"), context, args.get("relation_requests"))

    if operation == "get_record":
        _only_keys(args, {"record_id"})
        return core.get_record(_string(args.get("record_id"), "record_id"))

    if operation == "get_style_profile":
        _only_keys(args, {"style_id"})
        return core.get_style_profile(_string(args.get("style_id"), "style_id"))

    if operation == "get_related":
        _only_keys(args, {"record_id", "relation_types"})
        return core.get_related(
            _string(args.get("record_id"), "record_id"),
            relation_types=_string_list(args.get("relation_types"), "relation_types"),
            include_draft=False,
            include_contested=False,
        )

    if operation == "compare_styles":
        _only_keys(args, {"style_ids", "dimensions"})
        style_ids = _string_list(args.get("style_ids"), "style_ids", max_items=6)
        if len(style_ids) < 2:
            raise ValueError("style_ids must contain at least two style profile IDs")
        dimensions = _string_list(args.get("dimensions"), "dimensions", max_items=20)
        return core.compare_styles(style_ids, dimensions=dimensions or None)

    if operation == "search_rules":
        _only_keys(args, {
            "query", "domains", "theory_systems", "traditions",
            "periods", "regions", "max_results",
            "abstain_on_low_coverage", "min_lexical_coverage"
        })
        query = _string(args.get("query"), "query")
        scope = {
            "domains": _string_list(args.get("domains"), "domains"),
            "theory_systems": _string_list(args.get("theory_systems"), "theory_systems"),
            "traditions": _string_list(args.get("traditions"), "traditions"),
            "periods": _string_list(args.get("periods"), "periods"),
            "regions": _string_list(args.get("regions"), "regions"),
        }
        return core.search_rules(
            query,
            scope=scope,
            max_results=args.get("max_results", 8),
            abstain_on_low_coverage=args.get("abstain_on_low_coverage", False),
            min_lexical_coverage=args.get("min_lexical_coverage", 0.4),
        )

    if operation == "get_source":
        _only_keys(args, {"source_id"})
        return core.get_source(_string(args.get("source_id"), "source_id"))

    raise ValueError(f"Unsupported operation: {operation}")


def main():
    parser = argparse.ArgumentParser(description="Music Core local read-only query adapter")
    parser.add_argument("--package", default=os.environ.get("MUSIC_CORE_ROOT"))
    options = parser.parse_args()

    line = sys.stdin.readline(MAX_REQUEST_CHARS + 1)
    if not line:
        print(json.dumps({"ok": False, "error": {"type": "EMPTY_REQUEST", "message": "No request received."}}, ensure_ascii=False))
        return 2
    if len(line) > MAX_REQUEST_CHARS:
        print(json.dumps({"ok": False, "error": {"type": "REQUEST_TOO_LARGE", "message": "Request exceeds 1,048,576 characters."}}, ensure_ascii=False))
        return 2

    try:
        request = json.loads(line)
        package_root = Path(options.package).resolve() if options.package else DATA_ROOT
        core = MusicCore(package_root)
        result = dispatch(core, request)
        response = {"ok": True, "result": result}
        print(json.dumps(response, ensure_ascii=False, separators=(",", ":")))
        return 0
    except Exception as exc:
        response = {
            "ok": False,
            "error": {
                "type": type(exc).__name__,
                "message": str(exc)[:1000],
            },
        }
        print(json.dumps(response, ensure_ascii=False, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
