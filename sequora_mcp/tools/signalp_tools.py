"""
SignalP 6.0: Signal peptide prediction using protein language models.

SignalP 6.0 predicts the presence and location of signal peptides
and the location of their cleavage sites in proteins from Archaea,
Gram-positive bacteria, Gram-negative bacteria, and Eukarya.

Citation: Teufel et al. (2022) Nature Biotechnology
"""

import httpx
import asyncio
import json
import tempfile
import subprocess
from typing import Dict, List, Optional
from pathlib import Path

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult
from sequora_mcp.middleware.rate_limiter import get_rate_limiter


class SignalPTool(BioinformaticsTool):
    """
    SignalP 6.0 signal peptide prediction.

    Predicts signal peptides using protein language models:
    - Sec/SPI: Standard secretory signal peptides
    - Sec/SPII: Lipoprotein signal peptides
    - Tat/SPI: Twin-arginine translocation signal peptides
    - Tat/SPII: Tat lipoprotein signal peptides
    - Pilin: Type IV pilin signal peptides

    API: SignalP 6.0 web server (DTU)
    Local: signalp6 command-line tool
    """

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.signalp_bin = self._find_signalp_binary()

    def _find_signalp_binary(self) -> Optional[str]:
        """Find signalp6 binary in PATH."""
        try:
            result = subprocess.run(
                ["which", "signalp6"],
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
            "name": "predict_signal_peptide",
            "description": "Predict signal peptides using SignalP 6.0 (protein language model-based). Identifies Sec/SPI, Sec/SPII, Tat, and pilin signal peptides with cleavage site prediction.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "organism": {
                        "type": "string",
                        "description": "Organism type (eukarya, gram+, gram-, archaea)",
                        "default": "eukarya"
                    },
                    "model": {
                        "type": "string",
                        "description": "Model version (signalp6, fast)",
                        "default": "signalp6"
                    }
                },
                "required": ["sequence"]
            }
        }

    async def real_execute(
        self,
        sequence: str,
        organism: str = "eukarya",
        model: str = "signalp6"
    , **kwargs) -> ToolResult:
        """
        Execute SignalP prediction.

        Args:
            sequence: Protein sequence
            organism: Organism type (eukarya, gram+, gram-, archaea)
            model: Model version (signalp6, fast)
        """
        # Clean and validate sequence
        import re
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        # Validate organism
        valid_organisms = ["eukarya", "gram+", "gram-", "archaea"]
        if organism not in valid_organisms:
            return ToolResult(
                success=False,
                data=None,
                error=f"Invalid organism '{organism}'. Must be one of: {valid_organisms}"
            )

        # Try SignalP API, fall back to Phobius (reliable synchronous alternative),
        # then fall back to local binary if available.
        try:
            result = await self._api_predict(sequence, organism, model)
            if result.success:
                return result
            # SignalP API returned a failure result — try Phobius
            signalp_error = result.error
        except Exception as e:
            signalp_error = str(e)

        try:
            result = await self._phobius_predict(sequence)
            if result.success:
                return result
        except Exception:
            pass

        if self.signalp_bin:
            return await self._local_predict(sequence, organism, model)

        return ToolResult(
            success=False,
            data=None,
            error=f"All signal peptide predictors failed. SignalP: {signalp_error}"
        )

    async def _api_predict(
        self,
        sequence: str,
        organism: str,
        model: str
    ) -> ToolResult:
        """
        Predict via SignalP 6.0 web API (DTU webface CGI).

        API: https://services.healthtech.dtu.dk/services/SignalP-6.0/
        """
        import re

        submit_url = "https://services.healthtech.dtu.dk/cgi-bin/webface2.cgi"

        # Map organism to API parameter (form values: Eukarya / Other)
        org_map = {
            "eukarya": "Eukarya",
            "gram+": "Other",
            "gram-": "Other",
            "archaea": "Other",
        }
        api_organism = org_map.get(organism, "Eukarya")

        try:
            # Rate limit
            limiter = get_rate_limiter()
            await limiter.acquire("signalp")

            async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
                fasta_content = f">query\n{sequence}"

                data = {
                    "configfile": "/var/www/services/services/SignalP-6.0/webface.cf",
                    "fasta": fasta_content,
                    "organism": api_organism,
                    "format": "short",
                    "mode": "fast",
                }

                response = await client.post(submit_url, data=data)
                response.raise_for_status()

                # Extract job ID from redirect URL or page title
                final_url = str(response.url)
                match = re.search(r'jobid=([A-F0-9]+)', final_url)
                if not match:
                    match = re.search(r'Job status of ([A-F0-9]+)', response.text)
                if not match:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="Could not extract SignalP job ID from response"
                    )
                job_id = match.group(1)

                # Poll for completion (~3 s interval, up to 5 min)
                for attempt in range(100):
                    await asyncio.sleep(3)
                    status_resp = await client.get(
                        f"{submit_url}?jobid={job_id}&wait=5"
                    )
                    status_text = status_resp.text

                    if "failed</title>" in status_text.lower() or \
                            f"{job_id} failed" in status_text:
                        return ToolResult(
                            success=False,
                            data=None,
                            error="SignalP server job failed"
                        )

                    # Still queued / running → launchcheck present
                    if "launchcheck" in status_text:
                        continue

                    # Job complete — try raw result download first
                    raw_resp = await client.get(
                        f"{submit_url}?jobid={job_id}&opt=view_res"
                    )
                    result_text = self._extract_signalp_text(raw_resp.text)
                    if not result_text:
                        # Fall back: extract <pre> block from status page
                        result_text = self._extract_signalp_text(status_text)

                    if not result_text:
                        return ToolResult(
                            success=False,
                            data=None,
                            error="SignalP completed but could not parse result text"
                        )

                    prediction = self._parse_signalp_output(result_text)
                    return ToolResult(
                        success=True,
                        data={
                            "sequence_length": len(sequence),
                            "organism": organism,
                            **prediction
                        },
                        metadata={
                            "source": "signalp_api",
                            "job_id": job_id,
                            "model": model,
                        }
                    )

                return ToolResult(
                    success=False,
                    data=None,
                    error="SignalP API timed out after ~5 min"
                )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"HTTP error from SignalP API: {e.response.status_code}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"SignalP API error: {type(e).__name__}: {e}"
            )

    def _extract_signalp_text(self, html: str) -> str:
        """Extract raw SignalP output text from an HTML page."""
        import re
        # Try <pre> blocks first
        pre_blocks = re.findall(r'<pre[^>]*>(.*?)</pre>', html, re.DOTALL | re.IGNORECASE)
        for block in pre_blocks:
            text = re.sub(r'<[^>]+>', '', block).strip()
            if "SignalP" in text or "Prediction" in text or "SP(Sec" in text:
                return text
        # Fall back: look for the tab-separated result line directly
        for line in html.splitlines():
            clean = re.sub(r'<[^>]+>', '', line).strip()
            if clean.startswith("query\t") or (
                    clean.startswith("query") and ("OTHER" in clean or "SP(" in clean)):
                # Walk back to grab the header too
                idx = html.find(line)
                chunk = html[max(0, idx - 500):idx + len(line) + 200]
                return re.sub(r'<[^>]+>', '', chunk).strip()
        return ""

    def _parse_signalp_output(self, output: str) -> Dict:
        """Parse SignalP 6.0 short-format tab-separated output.

        Format:
          # ID  Prediction  SP(Sec/SPI)  LIPO(Sec/SPII)  TAT(Tat/SPI)  ...  CS Position
          query OTHER       0.000146     0.000003         0.000001       ...
          query SP(Sec/SPI) 0.999546     ...  CS pos: 20-21. Pr: 0.9974.
        """
        import re

        prediction: Dict = {
            "has_signal_peptide": False,
            "signal_type": "NONE",
            "probability": 0.0,
            "cleavage_site": None,
        }

        for line in output.strip().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Tab-separated or whitespace-separated result line
            fields = line.split("\t") if "\t" in line else line.split()
            if len(fields) < 3:
                continue

            # First field should be the query ID ("query" or any id)
            pred_type = fields[1].strip()
            try:
                prob = float(fields[2].strip())
            except (ValueError, IndexError):
                continue

            if pred_type != "OTHER" and prob > 0.5:
                prediction["has_signal_peptide"] = True
                prediction["signal_type"] = pred_type
                prediction["probability"] = round(prob, 4)

                # Extract cleavage site: "CS pos: 20-21. Pr: 0.9974."
                cs_text = " ".join(fields[3:])
                cs_match = re.search(r"CS pos:\s*(\d+)-(\d+)", cs_text)
                if cs_match:
                    prediction["cleavage_site"] = int(cs_match.group(2))
            elif pred_type == "OTHER":
                # No signal peptide
                prediction["probability"] = round(prob, 4)

        return prediction

    async def _phobius_predict(self, sequence: str) -> ToolResult:
        """
        Predict signal peptides via Phobius web server (synchronous, no polling).

        Phobius predicts Sec/SPI signal peptides and transmembrane segments.
        API: https://phobius.sbc.su.se/cgi-bin/predict.pl
        """
        import re

        url = "https://phobius.sbc.su.se/cgi-bin/predict.pl"
        data = {"protseq": f">query\n{sequence}", "format": "short"}

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(url, data=data)
                response.raise_for_status()

            text = response.text

            # Parse the <pre> block: "SEQENCE ID  TM  SP  PREDICTION"
            pre_match = re.search(r"<pre>(.*?)</pre>", text, re.DOTALL | re.IGNORECASE)
            if not pre_match:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Could not find results in Phobius response"
                )

            lines = [l.strip() for l in pre_match.group(1).strip().splitlines() if l.strip()]
            # Skip header line
            result_lines = [l for l in lines if not l.startswith("SEQENCE")]
            if not result_lines:
                return ToolResult(
                    success=False,
                    data=None,
                    error="No prediction line in Phobius response"
                )

            # Parse: ID  TM  SP  PREDICTION
            parts = result_lines[0].split()
            if len(parts) < 3:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Unexpected Phobius result format: {result_lines[0]}"
                )

            tm_count = int(parts[1]) if parts[1].isdigit() else 0
            has_sp = parts[2].upper() == "Y"
            prediction_str = parts[3] if len(parts) > 3 else ""

            # Extract cleavage site from prediction string, e.g. "n3-14c19/20o" → 20
            cleavage_site = None
            if has_sp and prediction_str:
                cs_match = re.search(r"(\d+)/(\d+)", prediction_str)
                if cs_match:
                    cleavage_site = int(cs_match.group(2))

            return ToolResult(
                success=True,
                data={
                    "sequence_length": len(sequence),
                    "organism": "eukarya",
                    "has_signal_peptide": has_sp,
                    "signal_type": "Sec/SPI" if has_sp else "NONE",
                    "probability": 1.0 if has_sp else 0.0,
                    "cleavage_site": cleavage_site,
                    "transmembrane_segments": tm_count,
                    "phobius_prediction": prediction_str,
                },
                metadata={"source": "phobius_api"}
            )

        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Phobius HTTP error: {e.response.status_code}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Phobius prediction error: {type(e).__name__}: {e}"
            )

    async def _local_predict(
        self,
        sequence: str,
        organism: str,
        model: str
    ) -> ToolResult:
        """
        Execute local SignalP prediction.

        Requires: signalp6 command-line tool
        """
        # Create temporary FASTA file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as fasta_file:
            fasta_file.write(f">query\n{sequence}\n")
            fasta_path = fasta_file.name

        with tempfile.TemporaryDirectory() as output_dir:
            try:
                # Run signalp6
                cmd = [
                    self.signalp_bin,
                    "-fasta", fasta_path,
                    "-org", organism,
                    "-format", "short",
                    "-prefix", "query",
                    "-od", output_dir
                ]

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
                        error=f"SignalP failed: {result.stderr}"
                    )

                # Read output file
                output_file = Path(output_dir) / "query_summary.signalp6"
                with open(output_file) as f:
                    output_text = f.read()

                # Parse results
                prediction = self._parse_signalp_output(output_text)

                return ToolResult(
                    success=True,
                    data={
                        "sequence_length": len(sequence),
                        "organism": organism,
                        **prediction
                    },
                    metadata={
                        "source": "signalp_local",
                        "model": model
                    }
                )

            except subprocess.TimeoutExpired:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Local SignalP prediction timed out"
                )
            except Exception as e:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Local SignalP error: {type(e).__name__}: {e}"
                )
            finally:
                Path(fasta_path).unlink(missing_ok=True)

    async def mock_execute(self, **kwargs) -> ToolResult:
        """Mock execution for testing."""
        sequence = kwargs.get("sequence", "")
        organism = kwargs.get("organism", "eukarya")

        # Simple heuristic: if starts with hydrophobic residues, predict signal peptide
        hydrophobic = set("AVILMFYW")
        n_term = sequence[:30] if len(sequence) >= 30 else sequence

        hydrophobic_count = sum(1 for aa in n_term if aa in hydrophobic)
        has_signal = hydrophobic_count > len(n_term) * 0.5

        if has_signal:
            prediction = {
                "has_signal_peptide": True,
                "signal_type": "Sec/SPI",
                "probability": 0.95,
                "cleavage_site": 23
            }
        else:
            prediction = {
                "has_signal_peptide": False,
                "signal_type": "NONE",
                "probability": 0.05,
                "cleavage_site": None
            }

        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "organism": organism,
                **prediction
            },
            metadata={
                "source": "mock",
                "note": "Mock SignalP prediction for testing"
            }
        )
