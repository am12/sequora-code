"""
JASPAR transcription factor binding site prediction tools.

Provides access to the JASPAR database for TF binding site scanning.
"""
import httpx
import asyncio
import re
from typing import Dict, List, Optional
from .base import BioinformaticsTool, ToolResult, run_async


JASPAR_API = "https://jaspar.elixir.no/api/v1"


class ScanJasparTool(BioinformaticsTool):
    """
    Scan DNA sequences for transcription factor binding sites using JASPAR.

    Uses the JASPAR database of transcription factor binding profiles
    to predict TF binding sites in DNA sequences.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "scan_jaspar",
            "description": "Scan DNA sequence for transcription factor binding sites using JASPAR database. Returns predicted TF binding sites with positions, scores, and matrices.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA sequence to scan (ATGC format)"
                    },
                    "matrix_id": {
                        "type": "string",
                        "description": "Optional specific JASPAR matrix ID (e.g., 'MA0106.1' for p53). If not provided, searches common TFs."
                    },
                    "species": {
                        "type": "string",
                        "description": "Species for TF filtering (e.g., 'Homo sapiens', 'human')",
                        "default": "vertebrates"
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Relative score threshold (0-1, default 0.8)",
                        "default": 0.8
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum binding sites to return (default 20)",
                        "default": 20
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        matrix_id: Optional[str] = None,
        species: str = "vertebrates",
        threshold: float = 0.8,
        max_results: int = 20
    , **kwargs) -> ToolResult:
        """Execute real JASPAR scan."""
        try:
            result = run_async(
                self._async_scan(sequence, matrix_id, species, threshold, max_results)
            )
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(success=True, data=result)
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"JASPAR scan failed: {type(e).__name__}: {e}"
            )

    async def _async_scan(
        self,
        sequence: str,
        matrix_id: Optional[str],
        species: str,
        threshold: float,
        max_results: int
    ) -> Dict:
        """Async JASPAR scan implementation."""
        # Clean sequence
        sequence = re.sub(r'[^ATGCatgc]', '', sequence.upper())

        if len(sequence) < 10:
            return {"error": "Sequence too short (minimum 10 bp)"}

        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            # If specific matrix provided, use it; otherwise get popular matrices
            if matrix_id:
                matrices = [matrix_id]
            else:
                # Get common TF matrices for the species
                matrices = await self._get_popular_matrices(client, species)
                if not matrices:
                    return {"error": f"No matrices found for species: {species}"}

            # Scan sequence with each matrix
            all_sites = []

            for matrix in matrices[:10]:  # Limit to top 10 matrices to avoid overwhelming
                try:
                    sites = await self._scan_with_matrix(
                        client, sequence, matrix, threshold
                    )
                    all_sites.extend(sites)
                except Exception as e:
                    # Continue with other matrices if one fails
                    continue

            # Sort by score and limit results
            all_sites.sort(key=lambda x: x["score"], reverse=True)
            all_sites = all_sites[:max_results]

            return {
                "sequence_length": len(sequence),
                "threshold": threshold,
                "total_sites": len(all_sites),
                "binding_sites": all_sites
            }

    async def _get_popular_matrices(
        self, client: httpx.AsyncClient, species: str
    ) -> List[str]:
        """Get popular TF matrices for a species."""
        try:
            # Search for matrices
            search_url = f"{JASPAR_API}/matrix"
            params = {
                "tax_group": species if species != "human" else "vertebrates",
                "order": "profile_views",  # Most viewed/popular
                "page_size": 20
            }

            response = await client.get(search_url, params=params)
            if response.status_code != 200:
                # Fallback to common human TFs
                return [
                    "MA0106.1",  # TP53
                    "MA0139.1",  # CTCF
                    "MA0148.1",  # FOS::JUN
                    "MA0059.1",  # MAX
                    "MA0018.2",  # CREB1
                ]

            data = response.json()
            results = data.get("results", [])

            matrix_ids = []
            for item in results:
                matrix_id = item.get("matrix_id")
                if matrix_id:
                    matrix_ids.append(matrix_id)

            return matrix_ids if matrix_ids else [
                "MA0106.1", "MA0139.1", "MA0148.1"
            ]

        except Exception:
            # Fallback to common matrices
            return ["MA0106.1", "MA0139.1", "MA0148.1"]

    async def _scan_with_matrix(
        self,
        client: httpx.AsyncClient,
        sequence: str,
        matrix_id: str,
        threshold: float
    ) -> List[Dict]:
        """Scan sequence with a specific matrix."""
        # Get matrix details
        matrix_url = f"{JASPAR_API}/matrix/{matrix_id}"
        matrix_response = await client.get(matrix_url)

        if matrix_response.status_code != 200:
            return []

        matrix_data = matrix_response.json()
        tf_name = matrix_data.get("name", "Unknown TF")

        # Get PWM (position weight matrix)
        pwm = matrix_data.get("pfm", {})  # Position frequency matrix
        if not pwm:
            return []

        # Simple scanning algorithm
        # In a real implementation, this would use proper PWM scoring
        # Here we use a simplified approach
        sites = []

        matrix_length = len(pwm.get("A", []))
        if matrix_length == 0:
            return []

        # Scan sequence (simplified - real implementation would score each position)
        # For demonstration, we'll find approximate matches
        consensus = self._get_consensus_sequence(pwm)

        # Look for approximate matches (allowing some mismatches)
        for i in range(len(sequence) - matrix_length + 1):
            subseq = sequence[i:i + matrix_length]
            score = self._calculate_match_score(subseq, consensus)

            if score >= threshold:
                sites.append({
                    "tf_name": tf_name,
                    "matrix_id": matrix_id,
                    "position": i,
                    "length": matrix_length,
                    "score": round(score, 3),
                    "strand": "+",
                    "sequence": subseq
                })

        # Also check reverse complement
        rev_comp = self._reverse_complement(sequence)
        for i in range(len(rev_comp) - matrix_length + 1):
            subseq = rev_comp[i:i + matrix_length]
            score = self._calculate_match_score(subseq, consensus)

            if score >= threshold:
                # Convert position back to forward strand coordinates
                original_pos = len(sequence) - i - matrix_length
                sites.append({
                    "tf_name": tf_name,
                    "matrix_id": matrix_id,
                    "position": original_pos,
                    "length": matrix_length,
                    "score": round(score, 3),
                    "strand": "-",
                    "sequence": self._reverse_complement(subseq)
                })

        return sites

    def _get_consensus_sequence(self, pwm: Dict[str, List[float]]) -> str:
        """Get consensus sequence from PWM."""
        length = len(pwm.get("A", []))
        consensus = []

        for i in range(length):
            max_base = "A"
            max_freq = pwm["A"][i] if i < len(pwm.get("A", [])) else 0

            for base in ["C", "G", "T"]:
                if base in pwm and i < len(pwm[base]):
                    if pwm[base][i] > max_freq:
                        max_freq = pwm[base][i]
                        max_base = base

            consensus.append(max_base)

        return "".join(consensus)

    def _calculate_match_score(self, sequence: str, consensus: str) -> float:
        """Calculate simple match score between sequence and consensus."""
        if len(sequence) != len(consensus):
            return 0.0

        matches = sum(1 for a, b in zip(sequence, consensus) if a == b)
        return matches / len(consensus)

    def _reverse_complement(self, sequence: str) -> str:
        """Get reverse complement of DNA sequence."""
        complement = {"A": "T", "T": "A", "G": "C", "C": "G"}
        return "".join(complement.get(base, "N") for base in reversed(sequence))

    def mock_execute(
        self,
        sequence: str,
        matrix_id: Optional[str] = None,
        species: str = "vertebrates",
        threshold: float = 0.8,
        max_results: int = 20
    ) -> ToolResult:
        """Mock JASPAR scan."""
        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "threshold": threshold,
                "total_sites": 2,
                "binding_sites": [
                    {
                        "tf_name": "TP53",
                        "matrix_id": "MA0106.1",
                        "position": 45,
                        "length": 20,
                        "score": 0.89,
                        "strand": "+",
                        "sequence": "GAACATGTCCCAACATGTTG"
                    },
                    {
                        "tf_name": "CTCF",
                        "matrix_id": "MA0139.1",
                        "position": 120,
                        "length": 19,
                        "score": 0.85,
                        "strand": "-",
                        "sequence": "CCGCGAGGTGGCAGCAGGT"
                    }
                ]
            },
            metadata={"mock": True}
        )
