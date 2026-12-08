"""
TMHMM 2.0: Transmembrane helix topology prediction.

TMHMM predicts transmembrane helices in proteins using hidden Markov models.
Achieves 97-98% accuracy for distinguishing transmembrane proteins from
soluble proteins.

Citation: Krogh et al. (2001) Journal of Molecular Biology
"""

import httpx
import asyncio
import json
import tempfile
import subprocess
import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


class TMMHMTool(BioinformaticsTool):
    """
    TMHMM 2.0 transmembrane helix prediction.

    Predicts:
    - Number of transmembrane helices
    - Orientation (inside/outside)
    - Topology (N-terminal location, TM helix positions)

    API: TMHMM 2.0 web server (DTU)
    Local: tmhmm command-line tool
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.tmhmm_bin = self._find_tmhmm_binary()

    def _find_tmhmm_binary(self) -> Optional[str]:
        """Find tmhmm binary in PATH."""
        try:
            result = subprocess.run(
                ["which", "tmhmm"],
                capture_output=True,
                text=True,
                check=False
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_transmembrane",
            "description": "Predict transmembrane helices using TMHMM 2.0 (HMM-based, 97-98% accuracy). Returns number of TM helices, topology, and orientation.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "output_format": {
                        "type": "string",
                        "description": "Output format (short, long)",
                        "default": "short"
                    }
                },
                "required": ["sequence"]
            }
        }

    async def real_execute(
        self,
        sequence: str,
        output_format: str = "short"
    ) -> ToolResult:
        """
        Execute TMHMM prediction.

        Args:
            sequence: Protein sequence
            output_format: Output format (short or long)
        """
        # Clean and validate sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        # Resolution order: local binary, then DTU's TMHMM 2.0 API, then Phobius.
        #
        # Phobius was added 2026-10-04 because DTU retired the TMHMM 2.0 web
        # service -- every call returned HTTP 404 and this tool was dead, with
        # no local tmhmm binary to fall back to (it is license-gated and not on
        # bioconda). Phobius (Kall/Krogh/Sonnhammer, Stockholm) is a real
        # published TM-topology predictor built on the same HMM lineage, is
        # already used as signalp_tools.py's fallback in this codebase, and
        # reports per-protein TM counts and topology. It is a substitute for
        # TMHMM, not identical to it, so `source` in the result metadata always
        # names which backend actually answered.
        if self.tmhmm_bin:
            local = await self._local_predict(sequence, output_format)
            if local.success:
                return local

        try:
            api = await self._api_predict(sequence, output_format)
            if api.success:
                return api
            api_error = api.error
        except Exception as e:
            api_error = str(e)

        phobius = await self._phobius_predict(sequence)
        if phobius.success:
            return phobius

        return ToolResult(
            success=False,
            data=None,
            error=(
                f"All transmembrane prediction backends failed. "
                f"TMHMM API: {api_error}. Phobius: {phobius.error}. "
                f"No local tmhmm binary found."
            ),
        )

    async def _phobius_predict(self, sequence: str) -> ToolResult:
        """
        Predict TM helices via the Phobius web server (synchronous, no polling).

        Phobius' "short" format returns one line per sequence:
            SEQENCE ID    TM  SP  PREDICTION
            query          7   0  i23-43o49-69i...
        where TM is the helix count and PREDICTION encodes topology as
        alternating i/o (inside/outside) markers around each helix's range.
        """
        import httpx

        url = "https://phobius.sbc.su.se/cgi-bin/predict.pl"
        data = {"protseq": f">query\n{sequence}", "format": "short"}

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, data=data)
                response.raise_for_status()

            pre = re.search(r"<pre>(.*?)</pre>", response.text,
                            re.DOTALL | re.IGNORECASE)
            if not pre:
                return ToolResult(success=False, data=None,
                                  error="Could not find results in Phobius response")

            lines = [l.strip() for l in pre.group(1).strip().splitlines() if l.strip()]
            rows = [l for l in lines if not l.upper().startswith("SEQENCE")]
            if not rows:
                return ToolResult(success=False, data=None,
                                  error="No prediction line in Phobius response")

            parts = rows[0].split()
            if len(parts) < 3:
                return ToolResult(
                    success=False, data=None,
                    error=f"Unexpected Phobius result format: {rows[0]}")

            tm_count = int(parts[1]) if parts[1].isdigit() else 0
            has_sp = parts[2].upper() == "Y"
            topology = parts[3] if len(parts) > 3 else ""

            # Topology string encodes helices as <start>-<end> between i/o markers.
            helices = [
                {"start": int(a), "end": int(b), "length": int(b) - int(a) + 1}
                for a, b in re.findall(r"(\d+)-(\d+)", topology)
            ]

            return ToolResult(
                success=True,
                data={
                    "sequence_length": len(sequence),
                    "num_tm_helices": tm_count,
                    "tm_helices": helices,
                    "topology": topology,
                    "has_signal_peptide": has_sp,
                    "is_membrane_protein": tm_count > 0,
                },
                metadata={"source": "phobius_api",
                          "note": "Phobius substituted for retired TMHMM 2.0 API"},
            )

        except httpx.HTTPStatusError as e:
            return ToolResult(success=False, data=None,
                              error=f"Phobius HTTP error: {e.response.status_code}")
        except Exception as e:
            return ToolResult(success=False, data=None,
                              error=f"Phobius prediction failed: {type(e).__name__}: {e}")

    async def _api_predict(
        self,
        sequence: str,
        output_format: str
    ) -> ToolResult:
        """
        Predict via TMHMM 2.0 web API.

        API: https://services.healthtech.dtu.dk/services/TMHMM-2.0/
        """
        api_url = "https://services.healthtech.dtu.dk/services/TMHMM-2.0/api/submit"

        try:
            # Rate limit
            limiter = get_rate_limiter()
            await limiter.acquire("tmhmm")

            # Submit job
            async with httpx.AsyncClient(timeout=60.0) as client:
                # Format as FASTA
                fasta_content = f">query\n{sequence}"

                data = {
                    "sequence": fasta_content,
                    "format": output_format
                }

                response = await client.post(api_url, data=data)
                response.raise_for_status()

                result_data = response.json()
                job_id = result_data.get("job_id")

                if not job_id:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="Failed to get job ID from TMHMM API"
                    )

                # Poll for results
                status_url = f"https://services.healthtech.dtu.dk/services/TMHMM-2.0/api/status/{job_id}"
                result_url = f"https://services.healthtech.dtu.dk/services/TMHMM-2.0/api/result/{job_id}"

                for attempt in range(60):  # Poll for up to 60 seconds
                    await asyncio.sleep(1)

                    status_response = await client.get(status_url)
                    status_data = status_response.json()

                    if status_data.get("status") == "finished":
                        # Get results
                        result_response = await client.get(result_url)
                        result_text = result_response.text

                        # Parse results
                        prediction = self._parse_tmhmm_output(result_text, sequence)

                        return ToolResult(
                            success=True,
                            data={
                                "sequence_length": len(sequence),
                                **prediction
                            },
                            metadata={
                                "source": "tmhmm_api",
                                "job_id": job_id
                            }
                        )
                    elif status_data.get("status") == "error":
                        return ToolResult(
                            success=False,
                            data=None,
                            error=f"TMHMM job failed: {status_data.get('message', 'Unknown error')}"
                        )

                # Timeout
                return ToolResult(
                    success=False,
                    data=None,
                    error="Prediction timed out after 60 seconds"
                )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"HTTP error from TMHMM API: {e.response.status_code}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"TMHMM API error: {type(e).__name__}: {e}"
            )

    def _parse_tmhmm_output(self, output: str, sequence: str) -> Dict:
        """Parse TMHMM output format."""
        lines = output.strip().split("\n")

        # Initialize prediction
        prediction = {
            "is_transmembrane": False,
            "num_helices": 0,
            "expected_helices": 0.0,
            "first_60_aa_inside": 0.0,
            "topology": "",
            "helices": []
        }

        for line in lines:
            if line.startswith("#"):
                continue

            # TMHMM output format:
            # query len=400 ExpAA=150.23 First60=3.45 PredHel=7 Topology=o23-45i78-100o...

            if "len=" in line:
                # Parse prediction line
                parts = line.split()

                for part in parts:
                    if part.startswith("ExpAA="):
                        prediction["expected_helices"] = float(part.split("=")[1])
                    elif part.startswith("First60="):
                        prediction["first_60_aa_inside"] = float(part.split("=")[1])
                    elif part.startswith("PredHel="):
                        prediction["num_helices"] = int(part.split("=")[1])
                        prediction["is_transmembrane"] = prediction["num_helices"] > 0
                    elif part.startswith("Topology="):
                        topology = part.split("=")[1]
                        prediction["topology"] = topology

                        # Parse topology string to extract helix positions
                        # Format: o23-45i78-100o120-142i...
                        # 'o' = outside, 'i' = inside, numbers = TM helix boundaries
                        helices = self._parse_topology(topology)
                        prediction["helices"] = helices

        return prediction

    def _parse_topology(self, topology: str) -> List[Dict]:
        """Parse TMHMM topology string to extract helix positions."""
        helices = []

        # Find all TM helix segments (numbers between orientation markers)
        # Pattern: number-number
        segments = re.findall(r'(\d+)-(\d+)', topology)

        for i, (start, end) in enumerate(segments):
            # Determine orientation based on preceding character
            start_pos = topology.find(f"{start}-{end}")
            if start_pos > 0:
                orientation = topology[start_pos - 1] if start_pos > 0 else 'o'
            else:
                orientation = 'o'

            helices.append({
                "helix_number": i + 1,
                "start": int(start),
                "end": int(end),
                "length": int(end) - int(start) + 1,
                "orientation": "outside" if orientation == 'o' else "inside"
            })

        return helices

    async def _local_predict(
        self,
        sequence: str,
        output_format: str
    ) -> ToolResult:
        """
        Execute local TMHMM prediction.

        Requires: tmhmm command-line tool
        """
        # Create temporary FASTA file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as fasta_file:
            fasta_file.write(f">query\n{sequence}\n")
            fasta_path = fasta_file.name

        try:
            # Run tmhmm
            cmd = [self.tmhmm_bin, fasta_path]

            if output_format == "long":
                cmd.append("--long")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"TMHMM failed: {result.stderr}"
                )

            # Parse results
            prediction = self._parse_tmhmm_output(result.stdout, sequence)

            return ToolResult(
                success=True,
                data={
                    "sequence_length": len(sequence),
                    **prediction
                },
                metadata={
                    "source": "tmhmm_local"
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error="Local TMHMM prediction timed out"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Local TMHMM error: {type(e).__name__}: {e}"
            )
        finally:
            Path(fasta_path).unlink(missing_ok=True)

    async def mock_execute(self, **kwargs) -> ToolResult:
        """Mock execution for testing."""
        sequence = kwargs.get("sequence", "")

        # Simple heuristic: predict TM helices based on hydrophobic stretches
        hydrophobic = set("AVILMFYW")

        # Scan for hydrophobic stretches (potential TM helices)
        helices = []
        window_size = 20
        threshold = 0.65  # 65% hydrophobic

        i = 0
        helix_num = 1
        while i < len(sequence) - window_size:
            window = sequence[i:i+window_size]
            hydrophobic_frac = sum(1 for aa in window if aa in hydrophobic) / len(window)

            if hydrophobic_frac >= threshold:
                # Found potential TM helix
                helices.append({
                    "helix_number": helix_num,
                    "start": i + 1,
                    "end": i + window_size,
                    "length": window_size,
                    "orientation": "outside" if helix_num % 2 == 1 else "inside"
                })
                helix_num += 1
                i += window_size + 10  # Skip ahead to avoid overlap
            else:
                i += 1

        num_helices = len(helices)
        is_tm = num_helices > 0

        # Build topology string
        topology = ""
        if helices:
            for helix in helices:
                orientation = "o" if helix["orientation"] == "outside" else "i"
                topology += f"{orientation}{helix['start']}-{helix['end']}"

        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "is_transmembrane": is_tm,
                "num_helices": num_helices,
                "expected_helices": float(num_helices),
                "first_60_aa_inside": 0.5 if is_tm else 5.0,
                "topology": topology,
                "helices": helices
            },
            metadata={
                "source": "mock",
                "note": "Mock TMHMM prediction for testing"
            }
        )
