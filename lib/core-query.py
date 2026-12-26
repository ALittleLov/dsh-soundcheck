from pathlib import Path
import json
import sys

root = Path(sys.argv[1]).resolve()
if not (root / "music_core/__init__.py").is_file():
    raise ImportError("Music Core missing")
sys.path.insert(0, str(root))
from music_core import MusicCore, __version__
from music_core.rpc import dispatch

def main():
    query = json.loads(sys.stdin.buffer.readline(8192))
    if not isinstance(query, str) or not 0 < len(query.strip()) <= 128:
        raise ValueError("invalid query")
    core = MusicCore()
    result = dispatch(core, {"operation": "search", "arguments": {
        "query": query.strip(), "max_results": 2, "abstain_on_low_coverage": True}})
    records = []
    for item in result["results"]:
        content = item["content"]
        records.append({
            "id": item["record_id"], "title": item["title"],
            "definition": content.get("definition") or content.get("description"),
            "checks": content.get("observation_cues", [])[:3],
            "cautions": content.get("common_misconceptions", [])[:2],
            "sources": [r.get("title") for r in content.get("source_refs", [])[:2]],
        })
    print(json.dumps({"version": __version__, "kind": "reference_only", "reviewed": sum(r.get("review", {}).get("status") == "reviewed" for r in core.records.values()),
                      "records": records},
                     ensure_ascii=False))

if __name__ == "__main__":
    main()
