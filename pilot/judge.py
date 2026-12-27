"""Fixture-backed evidence checks. Model confidence cannot override these checks."""

from urllib.parse import urlparse

from pilot_sources import compact

RUBRIC_VERSION = "pilot-1"
MAX_LABELS = 5


def object_schema(properties):
    return {"type": "object", "additionalProperties": False,
            "properties": properties, "required": list(properties)}


string = {"type": "string"}
PROPOSALS = object_schema({
    "labels": {
        "type": "array", "maxItems": MAX_LABELS,
        "items": object_schema({
            "label": string, "kind": {"type": "string", "enum": ["genre", "theme"]},
            "citations": {"type": "array", "minItems": 1, "maxItems": 3,
                          "items": object_schema({"evidence_id": string, "quote": string})},
        }),
    }
})
VERDICTS = object_schema({
    "judgments": {
        "type": "array", "maxItems": MAX_LABELS,
        "items": object_schema({
            "index": {"type": "integer", "minimum": 0, "maximum": MAX_LABELS - 1},
            "score": {"type": "integer", "minimum": 0, "maximum": 3},
            "reason": string,
        }),
    }
})


def assemble_fixture_chapters(expected, verified):
    """Assemble local synthetic chapters. Order is part of completeness."""
    completed = [(key, body.strip()) for key, body in verified if body.strip()]
    if not completed:
        return "unavailable", ""
    coverage = "complete" if expected and expected == [key for key, _ in completed] else "fragment"
    return coverage, "\n\n".join(body for _, body in completed)


def identity_check(*, conflict=False, title=False, author=False, language=False, edition=False):
    if conflict or not title:
        return 0
    if not (author and language):
        return 1
    return 3 if edition else 2


def checked_labels(proposed, verdicts, evidence, *, allow_review_fallback=False):
    """Check structure, quote membership, and evidence class before reporting any label."""
    rows = proposed.get("labels") if isinstance(proposed, dict) else None
    grades = verdicts.get("judgments") if isinstance(verdicts, dict) else None
    if not isinstance(rows, list) or not isinstance(grades, list):
        raise ValueError("Malformed model output")
    if len(rows) > MAX_LABELS or len(grades) > MAX_LABELS:
        raise ValueError("Model exceeded the pilot label limit")
    scores = {}
    seen = set()
    for row in grades:
        if not isinstance(row, dict):
            continue
        index, score, reason = row.get("index"), row.get("score"), row.get("reason")
        if type(index) is int and 0 <= index < len(rows):
            if index in seen:
                scores.pop(index, None)
            elif type(score) is int and 0 <= score <= 3 and isinstance(reason, str):
                scores[index] = (score, compact(reason)[:240])
            seen.add(index)
    if not all(isinstance(item, dict) for item in rows):
        raise ValueError("Malformed label proposal")
    supported = []
    seen_labels = set()
    for index, item in enumerate(rows):
        if not all(isinstance(item.get(key), str) for key in ("label", "kind")):
            continue
        citations = item.get("citations")
        if item["kind"] not in {"genre", "theme"} or index not in scores or not isinstance(citations, list):
            continue
        if not 1 <= len(citations) <= 3:
            continue
        verified = []
        for citation in citations:
            if not isinstance(citation, dict) or not all(
                isinstance(citation.get(key), str) for key in ("evidence_id", "quote")
            ):
                break
            source = evidence.get(citation["evidence_id"])
            quote = compact(citation["quote"]).casefold()
            if not source or not 3 <= len(quote.split()) <= 12 or quote not in compact(source["text"]).casefold():
                break
            verified.append((citation["evidence_id"], source, quote))
        if len(verified) != len(citations):
            continue
        label = compact(item["label"])
        if not label or len(label) > 80:
            continue
        score, reason = scores[index]
        if not score:
            continue
        if all(source["kind"] == "review" for _, source, _ in verified):
            if item["kind"] != "theme" or not allow_review_fallback:
                continue
            score, status = 1, "review-based suggestion"
        else:
            direct = [(source, quote) for _, source, quote in verified if source["kind"] != "review"]
            distinct_origins = {
                urlparse(source.get("url", "")).netloc for source, _ in direct if source.get("url")
            }
            corroborated = len(distinct_origins) >= 2 and len({quote for _, quote in direct}) >= 2
            score, status = min(score, 3 if corroborated else 2), "source-based pilot suggestion"
        label_key = item["kind"], label.casefold()
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        supported.append({
            "label": label, "kind": item["kind"], "score": score, "status": status, "reason": reason,
            "evidence": [{"id": key, "sha256": source["sha256"]} for key, source, _ in verified],
        })
    return supported
