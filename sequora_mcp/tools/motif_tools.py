"""
Motif and domain search tools.

Extracted from mcp_servers/sequence_server.py
"""
import httpx
import asyncio
import re
from typing import Dict
from .base import BioinformaticsTool, ToolResult, run_async


class ScanMotifsTool(BioinformaticsTool):
    """Scan protein sequences for motifs and domains."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "scan_motifs",
            "description": "Search for protein motifs and domains in a sequence using InterProScan or local pattern matching. Returns motifs with positions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, scan_type: str = "comprehensive", **kwargs) -> ToolResult:
        """Execute real motif scan."""
        try:
            result = run_async(self._async_scan(sequence))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Motif scan failed: {type(e).__name__}: {e}")

    async def _async_scan(self, sequence: str) -> Dict:
        """Async motif scan implementation."""
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return {"error": "Sequence too short (minimum 10 residues)"}

        # Try InterProScan, fall back to local patterns
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                submit_url = "https://www.ebi.ac.uk/Tools/services/rest/iprscan5/run"

                submit_data = {
                    "email": "analysis@example.com",
                    "sequence": sequence,
                    "stype": "p",
                }

                response = await client.post(submit_url, data=submit_data)

                if response.status_code != 200:
                    return await self._scan_prosite_patterns(sequence)

                job_id = response.text.strip()

                # Poll for results
                status_url = f"https://www.ebi.ac.uk/Tools/services/rest/iprscan5/status/{job_id}"
                result_url = f"https://www.ebi.ac.uk/Tools/services/rest/iprscan5/result/{job_id}/json"

                for attempt in range(60):
                    await asyncio.sleep(5)

                    status_response = await client.get(status_url)
                    status = status_response.text.strip()

                    if status == "FINISHED":
                        break
                    elif status in ["FAILURE", "ERROR"]:
                        return await self._scan_prosite_patterns(sequence)
                else:
                    return await self._scan_prosite_patterns(sequence)

                # Get results
                result_response = await client.get(result_url)
                data = result_response.json()

                # Parse results
                results = {
                    "query_length": len(sequence),
                    "motifs": [],
                    "domains": []
                }

                for result in data.get("results", []):
                    for match in result.get("matches", []):
                        signature = match.get("signature", {})

                        for location in match.get("locations", []):
                            item = {
                                "accession": signature.get("accession", ""),
                                "name": signature.get("name", ""),
                                "description": signature.get("description", ""),
                                "database": signature.get("signatureLibraryRelease", {}).get("library", ""),
                                "start": location.get("start"),
                                "end": location.get("end"),
                                "score": location.get("score")
                            }

                            if "pfam" in item.get("database", "").lower():
                                results["domains"].append(item)
                            else:
                                results["motifs"].append(item)

                return results

        except Exception:
            return await self._scan_prosite_patterns(sequence)

    async def _scan_prosite_patterns(self, sequence: str) -> Dict:
        """Fallback: scan for common PROSITE patterns locally."""
        patterns = {
            "N_GLYCOSYLATION": {"pattern": r"N[^P][ST][^P]", "description": "N-glycosylation site"},
            "PKC_PHOSPHO": {"pattern": r"[ST].[RK]", "description": "Protein kinase C phosphorylation site"},
            "ATP_GTP_A": {"pattern": r"[AG].{4}GK[ST]", "description": "ATP/GTP-binding site motif A (P-loop)"},
            "ZINC_FINGER_C2H2": {"pattern": r"C.{2,4}C.{3}[LIVMFYWC].{8}H.{3,5}H", "description": "Zinc finger, C2H2 type"}
        }

        results = {
            "query_length": len(sequence),
            "motifs": [],
            "domains": [],
            "note": "Simplified pattern scan (full InterProScan unavailable)"
        }

        for name, info in patterns.items():
            for match in re.finditer(info["pattern"], sequence):
                results["motifs"].append({
                    "accession": name,
                    "name": name,
                    "description": info["description"],
                    "database": "PROSITE_patterns",
                    "start": match.start() + 1,
                    "end": match.end(),
                    "matched_sequence": match.group()
                })

        return results

    def mock_execute(self, sequence: str) -> ToolResult:
        """Mock motif scan."""
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "motifs": [
                    {
                        "accession": "PS00006",
                        "name": "CK2_PHOSPHO_SITE",
                        "description": "Casein kinase II phosphorylation site",
                        "database": "PROSITE",
                        "start": 45,
                        "end": 49,
                        "score": 0.95
                    }
                ],
                "domains": [
                    {
                        "accession": "PF00096",
                        "name": "zf-C2H2",
                        "description": "Zinc finger, C2H2 type",
                        "database": "Pfam",
                        "start": 100,
                        "end": 125,
                        "score": 1.2e-10
                    }
                ]
            },
            metadata={"mock": True}
        )
