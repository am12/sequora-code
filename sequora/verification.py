"""Helpers for reading tool output honestly.

Decodes MCP envelopes without mistaking transport success for tool success,
flags evidence that cannot support a species call, and gives each claim a
stable id for the audit record.
"""

import json
import math
import re


def normalize_tool_response(response):
    """Decode MCP envelopes without treating transport success as tool success."""
    if hasattr(response, "model_dump"):
        response = response.model_dump()
    success = response is not None
    payload = response
    if isinstance(response, dict):
        success = not (
            response.get("isError")
            or response.get("is_error")
            or response.get("success") is False
            or response.get("error")
        )
        data = response.get("data")
        if isinstance(data, dict) and data.get("reference_matches") is False:
            # A completed lookup at the wrong residue cannot support the query.
            success = False
        if response.get("structuredContent") is not None:
            payload = response["structuredContent"]
        elif response.get("type") == "text" and isinstance(response.get("text"), str):
            return normalize_tool_response(response["text"])
        elif isinstance(response.get("content"), list):
            payload = response["content"]
        if payload is not response:
            inner_success, text = normalize_tool_response(payload)
            return bool(success and inner_success), text
    elif isinstance(response, list):
        parts = [normalize_tool_response(item) for item in response]
        success = all(part[0] for part in parts)
        payload = "\n".join(part[1] for part in parts)
    elif isinstance(response, str):
        if re.match(r"^\s*(?:error:|tool execution failed|tool failed:)", response, re.I):
            success = False
        try:
            parsed = json.loads(response)
        except ValueError:
            pass
        else:
            if isinstance(parsed, (dict, list)):
                return normalize_tool_response(parsed)
    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, ensure_ascii=False, default=str)
    )
    return bool(success), text


def evidence_warnings(text):
    """Cheap domain checks on observed evidence, without another model call."""
    try:
        payload = json.loads(text)
        hits = payload.get("data", {}).get("hits", [])
        scores = []
        for hit in hits:
            species = hit.get("scientific_name")
            hsps = hit.get("hsps") or []
            if not isinstance(species, str) or not hsps:
                continue
            hsp = hsps[0]
            score = tuple(
                hsp.get(k) for k in ("identity_percent", "query_coverage", "bit_score")
            )
            if all(isinstance(n, (int, float)) and math.isfinite(n) for n in score):
                scores.append((score, species))
        if scores:
            best = max(score for score, _ in scores)
            species = sorted({name for score, name in scores if score == best})
            if len(species) > 1:
                return [
                    "Equally strong sequence matches occur in multiple species: "
                    + ", ".join(species)
                    + ". This evidence does not identify the query's species of origin. "
                    "Describe the accession match and explicitly retain species ambiguity."
                ]
    except (ValueError, TypeError, AttributeError, KeyError, IndexError):
        pass
    return []
def claim_id(claim, index):
    # Include the index to distinguish otherwise identical claims within a run.
    return f"c{index + 1}-{claim.claim_hash}"
