from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATA_ROOT = Path(__file__).resolve().parent / "data"

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+", re.IGNORECASE)
_LATIN = re.compile("[a-z0-9]")
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_STOPWORDS = frozenset("a an the and or of in on at to for from with by is are was were be being been that which who it its as this these those".split())


def _norm(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    """Normalized text; Latin words cannot match inside longer words."""
    start = 0
    while phrase:
        i = text.find(phrase, start)
        if i < 0:
            return False
        j = i + len(phrase)
        left = i > 0 and _LATIN.fullmatch(phrase[0]) and _LATIN.fullmatch(text[i-1])
        right = j < len(text) and _LATIN.fullmatch(phrase[-1]) and _LATIN.fullmatch(text[j])
        if not left and not right:
            return True
        start = i + 1
    return False


def _record_digest(record: dict) -> str:
    serialized = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _tokens(value: str) -> list[str]:
    """Small bilingual tokenizer: Latin words + CJK unigrams/bigrams/trigrams."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(_norm(value)):
        if _CJK_RE.fullmatch(raw):
            if len(raw) <= 2:
                out.append(raw)
            else:
                out.extend(raw[i:i+2] for i in range(len(raw)-1))
                out.extend(raw[i:i+3] for i in range(len(raw)-2))
        else:
            out.append(raw)
    return out


def _walk_strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk_strings(v)


class MusicCore:
    """Local, deterministic knowledge retrieval prototype.

    Runtime dependencies: Python standard library only.
    Build/test dependencies are separate and are not imported here.
    Draft records are hidden unless include_draft=True.
    """

    # A term in a caveat, cue or scope does not identify the subject of the
    # record. Keep this independent of the index used for broad exploration.
    TOPIC_FIELDS = ("canonical_name", "aliases", "definition", "claim", "method_goal")
    FIELD_WEIGHTS = {
        "canonical_name": 6,
        "aliases": 6,
        "definition": 2,
        "claim": 2,
        "method_goal": 2,
        "observation_cues": 2,
        "identity_traits": 2,
        "common_misconceptions": 1,
        "historical_context": 1,
        "scope": 1,
        "exceptions": 1,
        "limits": 1,
        "alternatives": 1,
        "counterexamples": 1,
    }

    def __init__(self, package_root: str | Path = DATA_ROOT):
        self.root = Path(package_root).resolve()
        self.records: dict[str, dict] = {}
        self.sources: dict[str, dict] = {}
        self._doc_terms: dict[str, Counter] = {}
        self._doc_lengths: dict[str, int] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._topic_terms: dict[str, set[str]] = {}
        self._glosses: dict[str, set[str]] = {}
        self._gloss_frequency: Counter = Counter()
        self._avgdl = 0.0
        self._load()
        if not self.records:
            raise ValueError("No knowledge records. Select a valid Music Core data directory.")
        self._build_index()

    def _load_folder(self, folder: Path) -> list[dict]:
        items = []
        if not folder.exists():
            return items
        for path in sorted(folder.glob("*.json")):
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Cannot load knowledge record {path}: {exc}") from exc
            items.append(obj)
        return items

    def _load(self):
        for obj in self._load_folder(self.root / "knowledge" / "records"):
            rid = obj.get("id")
            if not rid or rid in self.records:
                raise ValueError(f"Missing or duplicate knowledge record ID: {rid}")
            self.records[rid] = obj
        for obj in self._load_folder(self.root / "knowledge" / "sources"):
            sid = obj.get("id")
            if not sid or sid in self.sources:
                raise ValueError(f"Missing or duplicate source ID: {sid}")
            self.sources[sid] = obj

    def _field_text(self, record: dict, field: str) -> str:
        value = record.get(field, "")
        return " ".join(_walk_strings(value))

    def _build_index(self):
        self._doc_terms.clear()
        self._doc_lengths.clear()
        self._postings.clear()
        self._topic_terms.clear()
        self._glosses.clear()
        self._gloss_frequency.clear()
        path = self.root / "retrieval-glosses.json"
        if not path.is_file():  # also support the original external data layout
            path = self.root / "runtime" / "music_core" / "retrieval-glosses.json"
        supplemental = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

        for rid, record in self.records.items():
            weighted = Counter()
            for field, weight in self.FIELD_WEIGHTS.items():
                text = self._field_text(record, field)
                if text:
                    weighted.update({term: count * weight for term, count in Counter(_tokens(text)).items()})
            if not weighted:
                continue
            primary = [self._field_text(record, field) for field in self.TOPIC_FIELDS]
            for trait in record.get("identity_traits", []):
                primary.extend([trait.get("name", ""), trait.get("description", "")])
            self._topic_terms[rid] = set(_tokens(" ".join(primary))) - _STOPWORDS
            # Keep the two vocabularies disjoint for both DF and coverage.
            supplement = supplemental.get(rid)
            if supplement and supplement["sha256"] == _record_digest(record):
                words = set(supplement["terms"].casefold().split()) - _STOPWORDS
                self._glosses[rid] = words
                self._gloss_frequency.update(words)
            self._doc_terms[rid] = weighted
            length = sum(weighted.values())
            self._doc_lengths[rid] = length
            for term, tf in weighted.items():
                self._postings[term][rid] = tf

        n = len(self._doc_terms)
        self._avgdl = (sum(self._doc_lengths.values()) / n) if n else 0.0

    def _visible(self, record: dict, include_draft: bool, include_contested: bool) -> bool:
        status = record.get("review", {}).get("status", "unknown")
        if status in {"approved", "reviewed"}:
            return True
        if status == "draft":
            return include_draft
        if status == "contested":
            return include_contested
        return False

    def _scope_result(self, record: dict, filters: dict) -> bool | None:
        scope = record.get("scope", {}) or {}
        checks = []
        mapping = {
            "traditions": "traditions",
            "styles": "styles",
            "periods": "periods",
            "regions": "regions",
            "theory_systems": "theory_systems",
        }
        for filter_key, scope_key in mapping.items():
            requested = filters.get(filter_key) or []
            if not requested:
                continue
            existing = scope.get(scope_key) or []
            if not existing:
                checks.append(None)
            else:
                req = {_norm(str(x)) for x in requested}
                have = {_norm(str(x)) for x in existing}
                checks.append(bool(req & have))
        if not checks:
            return None
        if False in checks:
            return False
        if None in checks:
            return None
        return True

    def _passes_filters(self, record: dict, filters: dict) -> bool:
        if filters.get("domains"):
            if not set(filters["domains"]).intersection(record.get("domains", [])):
                return False
        if filters.get("record_types"):
            if record.get("record_type") not in set(filters["record_types"]):
                return False
        if filters.get("status"):
            if record.get("review", {}).get("status") not in set(filters["status"]):
                return False
        if filters.get("language"):
            if _norm(record.get("language", "")) != _norm(filters["language"]):
                return False
        return self._scope_result(record, filters) is not False

    def _score(self, query: str, rid: str, *, allow_gloss: bool = True) -> tuple[float, list[str], list[str]]:
        terms = _tokens(query)
        if not terms or rid not in self._doc_terms:
            return 0.0, [], []
        n = max(1, len(self._doc_terms))
        dl = self._doc_lengths[rid]
        avgdl = self._avgdl or 1.0
        k1, b = 1.2, 0.75
        score = 0.0
        matched = set()
        for term in terms:
            if term in _STOPWORDS:
                continue
            posting = self._postings.get(term)
            if not posting or rid not in posting:
                continue
            tf = posting[rid]
            df = len(posting)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * dl / avgdl)
            score += idf * (tf * (k1 + 1)) / denom
            matched.add(term)

        record = self.records[rid]
        qnorm = _norm(query)
        name = _norm(record.get("canonical_name", ""))
        reasons = []
        if qnorm == name:
            score += 12.0
            reasons.append("exact_name")
        aliases = [_norm(a) for a in record.get("aliases", [])]
        if qnorm in aliases:
            score += 13.0
            reasons.append("exact_alias")
        if not reasons and len(qnorm) > 1 and any(t not in _STOPWORDS for t in terms):
            # One bonus for the most specific complete title/alias. Overlapping
            # aliases must not accumulate. A substring of a title is weaker.
            contained = [a for a in [name, *aliases] if a and _contains_phrase(qnorm, a)]
            if contained:
                size = max(len(set(_tokens(a)) - _STOPWORDS) for a in contained)
                score += 3.0 + min(3, max(0, size - 1)) * 1.5
                reasons.append("embedded_term")
            elif name and _contains_phrase(name, qnorm):
                score += 1.5
                reasons.append("partial_name")
            if any(a and (_contains_phrase(a, qnorm) or a in contained) for a in aliases):
                reasons.append("partial_alias")
                if not contained:
                    score += 1.0
        if matched:
            reasons.append("lexical_match")
            if not matched.intersection(self._topic_terms[rid]):
                reasons.append("context_only")
        # A translated indexing term is never an alias or literal overlap.
        # Do not use fragments of a Chinese gloss or English substrings.
        glosses = []
        if allow_gloss:
            glosses = [word for word in sorted(self._glosses.get(rid, ()))
                       if word not in matched and _contains_phrase(qnorm, word)]
        if glosses:
            bonus = sum(math.log1p((n+1)/(1+self._gloss_frequency[word])) for word in glosses)
            score += min(6.0, 0.8*bonus)
            reasons.append("bilingual_gloss")
        return score, reasons, sorted(matched)

    def _expand_sources(self, refs: list[dict]) -> list[dict]:
        out = []
        for ref in refs:
            source = self.sources.get(ref.get("source_id"), {})
            out.append({
                "source_id": ref.get("source_id"),
                "title": source.get("title") or source.get("canonical_name"),
                "url": source.get("url"),
                "rights_status": source.get("rights", {}).get("status"),
                "locator": ref.get("locator"),
                "supports": ref.get("supports", []),
                "access_note": ref.get("access_note"),
                "source_review_status": source.get("review", {}).get("status")
            })
        return out

    def _public_record(self, record: dict, include_counterexamples: bool, include_sources: bool) -> dict:
        result = {k: v for k, v in record.items() if k not in {"source_refs", "review"}}
        result["review_status"] = record.get("review", {}).get("status")
        if include_counterexamples:
            result["counterexamples"] = record.get("counterexamples", [])
            result["exceptions"] = record.get("exceptions", [])
            result["common_misconceptions"] = record.get("common_misconceptions", [])
            result["alternatives"] = record.get("alternatives", [])
            result["limits"] = record.get("limits", [])
        else:
            for key in ("counterexamples", "exceptions", "common_misconceptions", "alternatives", "limits"):
                result.pop(key, None)
        if include_sources:
            result["source_refs"] = self._expand_sources(record.get("source_refs", []))
        return result

    def search_knowledge(
        self,
        query: str,
        filters: dict | None = None,
        max_results: int = 8,
        include_counterexamples: bool = True,
        include_sources: bool = True,
        include_draft: bool = False,
        include_contested: bool = False,
        abstain_on_low_coverage: bool = False,
        min_lexical_coverage: float = 0.4,
    ) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        filters = filters or {}
        max_results = max(1, min(int(max_results), 50))
        if not isinstance(abstain_on_low_coverage, bool):
            raise ValueError("abstain_on_low_coverage must be a boolean")
        try:
            min_lexical_coverage = float(min_lexical_coverage)
        except (TypeError, ValueError):
            raise ValueError("min_lexical_coverage must be a number between 0 and 1")
        if not math.isfinite(min_lexical_coverage) or not 0.0 <= min_lexical_coverage <= 1.0:
            raise ValueError("min_lexical_coverage must be a number between 0 and 1")
        ranked = []
        query_terms = list(dict.fromkeys(t for t in _tokens(query) if t not in _STOPWORDS))
        query_term_count = len(query_terms)

        eligible = {rid: r for rid, r in self.records.items()
                    if self._visible(r, include_draft, include_contested)
                    and self._passes_filters(r, filters)}
        # A visible exact dictionary lookup keeps the original literal
        # neighbourhood. A hidden or filtered title can never trigger this.
        qnorm = _norm(query)
        exact_lookup = any(qnorm == _norm(label) for r in eligible.values()
                           for label in [r.get("canonical_name", ""), *r.get("aliases", [])])
        for rid, record in eligible.items():
            score, reasons, matched_terms = self._score(query, rid, allow_gloss=not exact_lookup)
            if score <= 0:
                continue
            if filters.get("domains") and set(filters["domains"]).intersection(record.get("domains", [])):
                reasons.append("domain_match")
            scope_match = self._scope_result(record, filters)
            if scope_match is True:
                reasons.append("scope_match")
            matched_terms = [t for t in matched_terms if t not in _STOPWORDS]
            coverage = (len(matched_terms) / query_term_count) if query_term_count else 0.0
            ranked.append((score, rid, reasons, scope_match, matched_terms, coverage))

        ranked.sort(key=lambda x: (not any(r in x[2] for r in ("exact_name", "exact_alias")), -x[0], x[1]))
        suppressed_candidate_count = 0
        if abstain_on_low_coverage:
            retained = []
            for item in ranked:
                _, _, reasons, _, matched, coverage = item
                exact_match = "exact_name" in reasons or "exact_alias" in reasons
                topic_hit = bool(matched) and (exact_lookup or "context_only" not in reasons)
                if exact_match or (coverage >= min_lexical_coverage and topic_hit):
                    retained.append(item)
                else:
                    suppressed_candidate_count += 1
            ranked = retained
        results = []
        for rank, (score, rid, reasons, scope_match, matched_terms, coverage) in enumerate(ranked[:max_results], start=1):
            record = self.records[rid]
            exact_match = "exact_name" in reasons or "exact_alias" in reasons
            # Relevance thresholds use the literal score, including in strict
            # mode. The gloss bonus must never upgrade a relevance label.
            lexical_score = self._score(query, rid, allow_gloss=False)[0] if "bilingual_gloss" in reasons else score
            if not exact_match and ("context_only" in reasons or not matched_terms):
                relevance = "low"
            elif exact_match or (coverage >= 0.6 and lexical_score >= 5):
                relevance = "high"
            elif coverage >= 0.35 and lexical_score >= 1.5:
                relevance = "medium"
            else:
                relevance = "low"
            results.append({
                "record_id": rid,
                "record_type": record.get("record_type"),
                "title": record.get("canonical_name"),
                "score": round(score, 4),
                "relevance": relevance,
                "match_reasons": list(dict.fromkeys(reasons)),
                "matched_terms": matched_terms,
                "query_term_count": query_term_count,
                "matched_term_count": len(matched_terms),
                "lexical_coverage": round(coverage, 3),
                "applicability": {"scope_match": scope_match},
                "content": self._public_record(record, include_counterexamples, include_sources)
            })

        query_id = hashlib.sha256(_norm(query).encode("utf-8")).hexdigest()[:12]
        warnings = []
        if suppressed_candidate_count:
            warnings.append(f"Strict retrieval suppressed {suppressed_candidate_count} low-coverage or unanchored candidate(s).")
        if any("bilingual_gloss" in r["match_reasons"] for r in results):
            warnings.append("Bilingual index terms may affect ranking only. Lexical coverage excludes those terms.")
        if results and not exact_lookup and ("context_only" in results[0]["match_reasons"] or not results[0]["matched_terms"]):
            warnings.append("First result has no direct topic-field match. Inspect scope before use.")
        if not results:
            if abstain_on_low_coverage and suppressed_candidate_count:
                warnings.append("Abstained: no exact-name/alias or sufficiently covered topical match met the strict retrieval threshold. No low-overlap candidate is returned as topic coverage.")
            else:
                warnings.append("No visible approved/reviewed record matched this query. Draft records are hidden unless include_draft=True.")
        elif not any(
            ("exact_name" in item["match_reasons"] or "exact_alias" in item["match_reasons"])
            or item["lexical_coverage"] >= min_lexical_coverage
            for item in results
        ):
            warnings.append("Low lexical coverage: results may be only loosely related to the query. Do not treat them as coverage of the specific topic without checking scope.")
        return {
            "query_id": query_id,
            "schema_version": "1.2",
            "query": query,
            "query_term_count": query_term_count,
            "result_count": len(results),
            "results": results,
            "warnings": warnings,
            "retrieval_policy": {
                "abstain_on_low_coverage": abstain_on_low_coverage,
                "min_lexical_coverage": round(min_lexical_coverage, 3),
            },
            "suppressed_candidate_count": suppressed_candidate_count,
            "index_version": "in-memory-bm25-topic-v0.4"
        }

    def get_record(self, record_id: str, include_draft: bool = False, include_contested: bool = False) -> dict:
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if not self._visible(record, include_draft, include_contested):
            raise PermissionError(f"Record {record_id} is not approved for normal retrieval.")
        return self._public_record(record, True, True)

    def get_related(
        self,
        record_id: str,
        relation_types: list[str] | None = None,
        include_draft: bool = False,
        include_contested: bool = False,
    ) -> list[dict]:
        record = self.records.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if not self._visible(record, include_draft, include_contested):
            raise PermissionError(f"Record {record_id} is not approved for normal retrieval.")
        wanted = set(relation_types or [])
        out = []
        for edge in record.get("relations", []):
            if wanted and edge.get("relation_type") not in wanted:
                continue
            target_id = edge.get("target_id")
            target = self.records.get(target_id)
            # Do not leak the name or summary of Draft/Contested targets through
            # an otherwise visible source record's relationship list.
            if target is not None and not self._visible(target, include_draft, include_contested):
                continue
            out.append({
                "relation_type": edge.get("relation_type"),
                "target_id": target_id,
                "target_name": target.get("canonical_name") if target else None,
                "target_record_type": target.get("record_type") if target else None,
                "notes": edge.get("notes", ""),
                "source_refs": self._expand_sources([
                    {"source_id": sid, "supports": ["relation assertion"], "locator": None, "access_note": None}
                    for sid in edge.get("source_refs", [])
                ])
            })
        return out

    def search_rules(self, query: str, scope: dict | None = None, **kwargs) -> dict:
        filters = dict(scope or {})
        filters["record_types"] = ["rule"]
        return self.search_knowledge(query, filters=filters, **kwargs)

    def get_style_profile(self, style_id: str, include_draft: bool = False) -> dict:
        record = self.records.get(style_id)
        if record is None:
            raise KeyError(style_id)
        if record.get("record_type") not in {"style_profile", "substyle_profile"}:
            raise TypeError(f"{style_id} is not a style profile")
        return self.get_record(style_id, include_draft=include_draft)

    def compare_styles(self, style_ids: list[str], dimensions: list[str] | None = None, include_draft: bool = False) -> dict:
        if len(style_ids) < 2:
            raise ValueError("compare_styles requires at least two style IDs")
        profiles = [self.get_style_profile(sid, include_draft=include_draft) for sid in style_ids]
        dimensions = dimensions or ["rhythm","melody","harmony","texture","instrumentation","vocal","production","performance","historical","cultural"]
        comparison = {}
        for dimension in dimensions:
            comparison[dimension] = {}
            for profile in profiles:
                traits = [t for t in profile.get("identity_traits", []) if t.get("dimension") == dimension]
                comparison[dimension][profile["id"]] = traits
        return {"style_ids":style_ids,"dimensions":comparison,"note":"Comparison reflects available approved/draft records only; missing dimensions are not evidence of absence."}

    def search_examples(self, query: str, topic_ids: list[str] | None = None, include_draft: bool = False, **kwargs) -> dict:
        filters = {"record_types":["example"]}
        result = self.search_knowledge(query, filters=filters, include_draft=include_draft, **kwargs)
        if topic_ids:
            wanted = set(topic_ids)
            result["results"] = [
                item for item in result["results"]
                if wanted.intersection(item["content"].get("demonstrates", []))
            ]
            result["result_count"] = len(result["results"])
        return result

    def get_source(self, source_id: str) -> dict:
        source = self.sources.get(source_id)
        if source is None:
            raise KeyError(source_id)
        return source
