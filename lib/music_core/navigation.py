"""Optional query navigation, never an observation or claim verdict."""
import json
from .core import _norm

def navigate(core, query):
    if not isinstance(query,str) or not query.strip() or len(query)>512:
        raise ValueError("query must contain 1–512 characters")
    direct=core.search_knowledge(query, max_results=5, abstain_on_low_coverage=True)
    index=json.loads((core.root/"knowledge/indexes/navigation-phrases.json").read_text(encoding="utf-8"))
    hints=[]
    for item in sorted(index["entries"],key=lambda x:-len(x["phrase"])):
        if _norm(item["phrase"]) in _norm(query):
            rid=item["record_id"]
            if not any(h["record_id"]==rid for h in hints):
                record=core.get_record(rid)
                hints.append({"record_id":rid,"matched_phrase":item["phrase"],"title":record["canonical_name"],"status":"query_hint_only"})
    seeds=list(dict.fromkeys([h["record_id"] for h in hints]+[x["record_id"] for x in direct["results"][:2]]))[:5]
    links=[]
    for rid in seeds:
        for edge in core.get_related(rid):
            if edge["target_id"] in core.records:
                links.append({"from_id":rid,**edge,"status":"navigation_only"})
    return {"query":query,"direct_retrieval":direct,"query_hints":hints[:8],"related_candidates":links[:12],"claim_conclusion":"not_assessed","boundary":"Hints and graph links are not topic coverage or musical observations. Inspect scope, evidence and alternatives; do not infer a feature from a query phrase."}
