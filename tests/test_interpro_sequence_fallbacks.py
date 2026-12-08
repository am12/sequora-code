"""search_interpro_domains(sequence=...) tries the InterPro Matches API, then a local
InterProScan, then an EBI job, and returns the same shape whichever answers.

Offline: a fake HTTP client stands in for EBI and a stub script for interproscan.sh.
"""

import asyncio
import hashlib
import json
import stat

import pytest

from sequora_mcp.tools import interpro_tools
from sequora_mcp.tools.interpro_tools import InterProDomainTool, _normalize_sequence

SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
MD5 = hashlib.md5(SEQ.encode()).hexdigest().upper()


def _match(sig, library, entry_acc, entry_type, start, end, evalue=1e-20):
    entry = None if entry_acc is None else {"accession": entry_acc, "name": entry_acc + "_name", "type": entry_type}
    return {"signature": {"accession": sig, "signatureLibraryRelease": {"library": library}, "entry": entry},
            "locations": [{"start": start, "end": end, "evalue": evalue, "score": 50.0}]}


MATCHES = [
    _match("PF00240", "PFAM", "IPR000626", "Domain", 1, 72),
    _match("PTHR10666", "PANTHER", "IPR019956", "Family", 1, 76),
    _match("G3DSA:3.10.20.90", "CATH-Gene3D", "IPR029071", "Homologous_superfamily", 1, 76),
    _match("PS00299", "PROSITE", None, None, 1, 76),  # no integrated entry: skipped, as on the other paths
]


class _Resp:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("err", request=None, response=self)


def _fake_client(monkeypatch, responder):
    """Replace httpx.AsyncClient in the tool with one answering through responder(method, url, **kw)."""
    calls = []

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kw):
            calls.append(("POST", url, kw))
            return responder("POST", url, **kw)

        async def get(self, url, **kw):
            calls.append(("GET", url, kw))
            return responder("GET", url, **kw)

    monkeypatch.setattr(interpro_tools.httpx, "AsyncClient", Client)
    return calls


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    class Limiter:
        async def acquire(self, name):
            return None

    async def no_sleep(_):
        return None

    monkeypatch.setattr(interpro_tools, "get_rate_limiter", lambda: Limiter())
    monkeypatch.setattr(interpro_tools.asyncio, "sleep", no_sleep)
    monkeypatch.delenv("SEQUORA_INTERPROSCAN", raising=False)


def _search(sequence=SEQ):
    return asyncio.run(InterProDomainTool()._search_by_sequence(sequence, True))


def test_normalize_sequence():
    assert _normalize_sequence(">q desc\nmqifv\nktl *\n") == "MQIFVKTL"
    assert _normalize_sequence(None) == ""


def test_matches_api_answers_first_with_the_usual_shape(monkeypatch):
    calls = _fake_client(monkeypatch, lambda m, u, **kw: _Resp(200, {"results": [{"md5": MD5, "matches": MATCHES}]}))
    out = _search(">ubq\n" + SEQ.lower())
    assert out["source"] == "interpro-matches-api"
    assert [d["accession"] for d in out["domains"]] == ["IPR000626"]
    assert [d["accession"] for d in out["families"]] == ["IPR019956", "IPR029071"]
    assert out["domains"][0]["database"] == "PFAM" and out["domains"][0]["start"] == 1
    assert out["length"] == len(SEQ) and out["query"] == f"md5:{MD5}"
    assert set(out) >= {"domains", "families", "sites", "repeats", "protein_name", "length", "query"}
    assert len(calls) == 1 and calls[0][2]["json"] == {"md5": [MD5]}  # one lookup, MD5 of the normalized sequence


def test_known_sequence_with_no_matches_is_a_valid_empty_answer(monkeypatch):
    _fake_client(monkeypatch, lambda m, u, **kw: _Resp(200, {"results": [{"md5": MD5, "matches": []}]}))
    out = _search()
    assert out["source"] == "interpro-matches-api" and out["domains"] == [] and out["families"] == []


def test_unknown_sequence_falls_through_to_the_job(monkeypatch):
    tool = InterProDomainTool()
    seen = []

    async def job(sequence, include_predictions):
        seen.append(sequence)
        return {"query": "job1", "domains": [], "families": [], "sites": [], "repeats": []}

    _fake_client(monkeypatch, lambda m, u, **kw: _Resp(200, {"results": [{"md5": MD5, "matches": [], "found": False}]}))
    monkeypatch.setattr(tool, "_sequence_via_job", job)
    out = asyncio.run(tool._search_by_sequence(SEQ, True))
    assert out["source"] == "ebi-job" and seen == [SEQ]


def test_transient_matches_failure_falls_back_and_reports_both_errors(monkeypatch):
    tool = InterProDomainTool()

    async def job(sequence, include_predictions):
        return {"error": "HTTP error from InterProScan API: 400 (temporarily blocked)"}

    calls = _fake_client(monkeypatch, lambda m, u, **kw: _Resp(503))
    monkeypatch.setattr(tool, "_sequence_via_job", job)
    out = asyncio.run(tool._search_by_sequence(SEQ, True))
    assert len(calls) == 3  # three attempts, then moves on
    assert out["error"].startswith("InterPro sequence search failed")
    assert "interpro-matches-api: no answer after 3 attempts (HTTP 503)" in out["error"]
    assert "ebi-job: HTTP error from InterProScan API: 400 (temporarily blocked)" in out["error"]


def test_local_interproscan_runs_when_the_matches_api_fails(monkeypatch, tmp_path):
    payload = {"results": [{"sequence": SEQ, "matches": MATCHES}]}
    script = tmp_path / "interproscan.sh"
    script.write_text(
        "#!/bin/bash\nwhile [ $# -gt 0 ]; do case $1 in -o) out=$2; shift;; esac; shift; done\n"
        f"cat > \"$out\" <<'EOF'\n{json.dumps(payload)}\nEOF\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("SEQUORA_INTERPROSCAN", str(script))
    _fake_client(monkeypatch, lambda m, u, **kw: _Resp(503))
    tool = InterProDomainTool()

    async def job(sequence, include_predictions):
        raise AssertionError("the EBI job must not run when the local InterProScan answered")

    monkeypatch.setattr(tool, "_sequence_via_job", job)
    out = asyncio.run(tool._search_by_sequence(SEQ, True))
    assert out["source"] == "local-interproscan"
    assert [d["accession"] for d in out["domains"]] == ["IPR000626"]


def test_broken_local_install_is_recorded_and_skipped(monkeypatch, tmp_path):
    monkeypatch.setenv("SEQUORA_INTERPROSCAN", str(tmp_path / "missing.sh"))
    _fake_client(monkeypatch, lambda m, u, **kw: _Resp(200, {"results": [{"md5": MD5, "matches": [], "found": False}]}))
    tool = InterProDomainTool()

    async def job(sequence, include_predictions):
        return {"error": "nope"}

    monkeypatch.setattr(tool, "_sequence_via_job", job)
    out = asyncio.run(tool._search_by_sequence(SEQ, True))
    assert "local-interproscan: SEQUORA_INTERPROSCAN is" in out["error"] and "ebi-job: nope" in out["error"]


def test_job_uses_the_configured_contact_email_and_surfaces_ebi_explanations(monkeypatch):
    monkeypatch.setenv("EBI_CONTACT_EMAIL", "curation@example.org")
    block = ("<?xml version='1.0'?><error><description>You have been temporarily blocked from submitting "
             "new sequence analysis jobs.</description></error>")
    calls = _fake_client(monkeypatch, lambda m, u, **kw: _Resp(400, text=block))
    out = asyncio.run(InterProDomainTool()._sequence_via_job(SEQ, True))
    assert calls[0][2]["data"]["email"] == "curation@example.org"
    assert "400" in out["error"] and "temporarily blocked" in out["error"]


def test_empty_sequence_is_an_error():
    assert "Empty" in _search("  \n")["error"]


def test_accession_path_is_unchanged(monkeypatch):
    tool = InterProDomainTool()

    async def accession(acc, include_predictions):
        return {"query": acc, "domains": [], "families": [], "sites": [], "repeats": []}

    async def sequence(*a):
        raise AssertionError("an accession must not go through the sequence path")

    monkeypatch.setattr(tool, "_search_by_accession", accession)
    monkeypatch.setattr(tool, "_search_by_sequence", sequence)
    out = asyncio.run(tool._async_search("P62988", None, True))
    assert out["query"] == "P62988" and "source" not in out
