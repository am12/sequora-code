"""Resolve model-selected source references to exact quotations in code.

The model chooses candidate-attributed JSON paths instead of retyping serialized
tool output. This validates provenance, not whether a biological inference follows.
"""

import copy
import json

from .pairwise import DECISION_SCHEMA, PAIR_SYSTEM, EvidenceFirstPairCritic, validate_pair_decision


REFERENCE_DECISION_SCHEMA = copy.deepcopy(DECISION_SCHEMA)
del REFERENCE_DECISION_SCHEMA["properties"]["evidence_quotes"]
REFERENCE_DECISION_SCHEMA["properties"]["evidence_refs"] = {
    "type": "array", "items": {"type": "string"}, "uniqueItems": True,
    "description": "Exact source ref IDs from supplied facts; cite both candidates if evidence discriminates.",
}
REFERENCE_DECISION_SCHEMA["required"] = [
    "evidence_refs" if key == "evidence_quotes" else key
    for key in REFERENCE_DECISION_SCHEMA["required"]
]


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _escape(key):
    return str(key).replace("~", "~0").replace("/", "~1")


def _chunks(value, path="/data", key="data"):
    """Partition evidence into exact, bounded JSON fragments without summarizing."""
    encoded = _json(value)
    quote = encoded if isinstance(value, (dict, list)) else _json(key) + ": " + encoded
    if 8 <= len(quote) <= 900:
        yield path, value, quote
    elif isinstance(value, dict):
        for child_key, child in sorted(value.items()):
            yield from _chunks(child, path + "/" + _escape(child_key), child_key)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _chunks(child, path + f"/{i}", None)


def source_index(packet):
    """Index successful source fragments; never fabricate or misattribute a quote."""
    index = {}
    seen = set()
    for record in packet["evidence"]:
        rid = record["evidence_id"]
        if rid in seen:
            raise ValueError("Duplicate evidence record ID")
        seen.add(rid)
        if not record["success"]:
            continue
        source = json.loads(record["excerpt"])
        for path, value, quote in _chunks(source.get("data", {})):
            if quote not in record["excerpt"]:
                # A primitive array entry has no key; keep its exact JSON text
                # only when it is long enough to be a meaningful quotation.
                quote = _json(value)
                if not 8 <= len(quote) <= 900 or quote not in record["excerpt"]:
                    continue
            ref = rid + ":" + path
            index[ref] = {"evidence_id": rid, "candidate": record["candidate"],
                          "path": path, "value": value, "quote": quote}
    return index


def reference_view(packet):
    """Expose the same source data with stable pointers and explicit attribution."""
    index = source_index(packet)
    records = []
    for r in packet["evidence"]:
        source = json.loads(r["excerpt"])
        records.append({"evidence_id": r["evidence_id"], "candidate": r["candidate"],
                        "success": r["success"], "tool": source.get("tool"),
                        "data": source.get("data", {}),
                        "citable_refs": [{"ref": ref, "json_path": item["path"]}
                                         for ref, item in index.items() if item["evidence_id"] == r["evidence_id"]]})
    return {"evidence": records}


def resolve_source_reference(ref, packet):
    """Resolve any real, bounded JSON pointer, including suggested-chunk children.

    Citable chunks are suggestions for compact model output, not an exhaustive
    whitelist of real evidence. Existence, attribution and exact source text are
    still verified; escaping follows JSON Pointer (~0 for ~ and ~1 for /).
    """
    if not isinstance(ref, str) or ":" not in ref:
        raise ValueError("Malformed evidence reference")
    rid, path = ref.split(":", 1)
    records = [r for r in packet["evidence"] if r["evidence_id"] == rid]
    if len(records) != 1 or not records[0]["success"] or not path.startswith("/data"):
        raise ValueError("Unknown or failed evidence reference")
    record = records[0]
    tokens = path.split("/")[1:]
    if not tokens or tokens[0] != "data":
        raise ValueError("Evidence reference must resolve within source data")
    value = json.loads(record["excerpt"])
    parent = None
    for token in tokens:
        # Reject malformed escape sequences and negative/ambiguous list indices.
        import re
        if re.search(r"~(?![01])", token):
            raise ValueError("Malformed JSON pointer escape")
        key = token.replace("~1", "/").replace("~0", "~")
        parent = value
        try:
            if isinstance(parent, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", key):
                    raise ValueError("Invalid source list index")
                value = parent[int(key)]
            elif isinstance(parent, dict):
                value = parent[key]
            else:
                raise ValueError("Reference continues beyond source value")
        except (KeyError, IndexError) as exc:
            raise ValueError("Unknown or failed evidence reference") from exc
    quote = _json(value)
    if isinstance(parent, dict) and not isinstance(value, (dict, list)):
        quote = _json(key) + ": " + quote
    if not 8 <= len(quote) <= 1000 or quote not in record["excerpt"]:
        raise ValueError("Source reference is too broad or has no bounded exact quotation")
    return {"evidence_id": rid, "candidate": record["candidate"], "path": path,
            "value": value, "quote": quote}


def validate_reference_decision(payload, packet, threshold=.65):
    if not isinstance(payload, dict) or set(payload) != set(REFERENCE_DECISION_SCHEMA["required"]):
        raise ValueError("Incomplete or unexpected reference decision fields")
    refs = payload["evidence_refs"]
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs):
        raise ValueError("Evidence references must be unique strings")
    index = {ref: resolve_source_reference(ref, packet) for ref in refs}
    translated = {k: copy.deepcopy(v) for k,v in payload.items() if k != "evidence_refs"}
    translated["evidence_quotes"] = [{"evidence_id": index[ref]["evidence_id"], "quote": index[ref]["quote"]} for ref in refs]
    result = validate_pair_decision(translated, packet, threshold)
    result["evidence_refs"] = refs
    return result


REFERENCE_PAIR_SYSTEM = PAIR_SYSTEM.replace(
    "Give exact short substrings from successful evidence excerpts for material evidence\nclaims.",
    "For material evidence claims, select exact IDs from the successful records'\ncitable_refs. Code resolves each ID to an exact source quotation. Do not write quotations yourself.",
) + """

Keep the reason under 120 words, missing_information under 40 words, and report at
most four concise unsupported actor claims. Identify each candidate explicitly when
comparing functions. A source citation verifies provenance, not the validity of a
function-to-expression inference. Select IDs only from the supplied citable_refs.
"""


class ReferencePairCritic(EvidenceFirstPairCritic):
    """Same two-pass policy with code-resolved source citations and compact output."""

    system_prompt = REFERENCE_PAIR_SYSTEM
    decision_schema = REFERENCE_DECISION_SCHEMA

    def prompt_packet(self, packet):
        return reference_view(packet)

    def validate_decision(self, payload, packet):
        return validate_reference_decision(payload, packet, self.threshold)
