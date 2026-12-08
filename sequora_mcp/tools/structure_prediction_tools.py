"""
Protein structure prediction tools using AlphaFold and ESMFold.

Provides API-based structure prediction with SLURM fallback for local execution.
"""

import httpx
import asyncio
import json
from typing import Dict, Optional
from pathlib import Path

from sequora_mcp.paths import slurm_partition
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult
from sequora_mcp.middleware.rate_limiter import get_rate_limiter
from sequora_mcp.execution.hybrid_tool import HybridExecutionTool


#: ESMFold2 (2026) via the public ESM Atlas endpoint -- no API key, <=700 residues.
#: Newer and more accurate than ESMFold v1 at single-sequence prediction, and it
#: returns pTM (global fold confidence) which v1's PDB-only response does not.
ESMFOLD2_URL = "https://biohub.ai/esm/protein/api/v1alpha1/fold"
ESMFOLD2_MAX_LEN = 700
#: ESMFold v1, kept as the fallback when ESMFold2 is unreachable.
ESMFOLD_V1_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
ESMFOLD_V1_MAX_LEN = 400


def summarize_confidence(plddt: list) -> Dict:
    """
    Turn a per-residue pLDDT list (0-100) into the few numbers an annotation
    decision actually turns on.

    A mean alone hides the common real case: a confident domain plus a long
    disordered tail. Segments below 50 pLDDT are the regions where a predicted
    fold should not be used as structural evidence at all.
    """
    if not plddt:
        return {}
    n = len(plddt)
    low_segments, start = [], None
    for i, v in enumerate(plddt):
        if v < 50 and start is None:
            start = i
        elif v >= 50 and start is not None:
            if i - start >= 5:
                low_segments.append((start + 1, i))
            start = None
    if start is not None and n - start >= 5:
        low_segments.append((start + 1, n))
    ordered = [v for v in plddt if v >= 70]
    return {
        "mean_plddt": round(sum(plddt) / n, 1),
        "min_plddt": round(min(plddt), 1),
        "max_plddt": round(max(plddt), 1),
        "fraction_confident": round(len(ordered) / n, 3),
        "likely_disordered_regions": [f"{a}-{b}" for a, b in low_segments[:10]],
    }


def secondary_structure(pdb_text: str) -> Optional[Dict]:
    """
    DSSP-style secondary structure from the predicted coordinates, via pydssp.

    Returns the H/E/- string plus helix and strand content. Optional: if pydssp
    is not installed the tool still returns everything else rather than failing.
    """
    try:
        import pydssp
    except ImportError:
        return None
    try:
        coord = pydssp.read_pdbtext(pdb_text)
        ss = "".join(pydssp.assign(coord, out_type="c3"))
    except Exception:
        return None
    n = len(ss) or 1
    return {
        "string": ss,
        "helix_fraction": round(ss.count("H") / n, 3),
        "strand_fraction": round(ss.count("E") / n, 3),
        "legend": "H helix, E strand, - loop/coil (pydssp on the predicted coordinates)",
    }


class ESMFoldTool(HybridExecutionTool):
    """
    ESMFold protein structure prediction.

    Fast single-sequence structure prediction. Tries ESMFold2 (2026) on the
    public ESM Atlas endpoint first, then ESMFold v1, then local ESMFold on
    SLURM. Every result names the model that answered in `method`.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "esmfold_structure",
            "description": (
                "Predict protein 3D structure with ESMFold2 (single-sequence, seconds, "
                "up to 700 residues). Returns global fold confidence (pTM), per-residue "
                "pLDDT with likely-disordered regions, and secondary structure."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (one-letter codes), up to 700 residues"
                    },
                    "chain_id": {
                        "type": "string",
                        "description": "Optional chain identifier for PDB output (default 'A')",
                        "default": "A"
                    }
                },
                "required": ["sequence"]
            }
        }

    def has_api_available(self) -> bool:
        """ESM API is publicly available."""
        return True

    def has_local_available(self) -> bool:
        """
        Check if local SLURM execution is viable.

        Base HybridExecutionTool defaults this to `return False` (no override
        means the fully-implemented slurm_execute() below could never be
        reached, regardless of what's installed -- confirmed this was the
        actual bug: no `has_local_available` existed anywhere in this class
        prior to this fix). Mirrors AlphaFoldTool.has_local_available()'s
        pattern of checking for the concrete thing slurm_execute() needs,
        rather than assuming.

        slurm_execute()'s job script does `import esm` then
        `esm.pretrained.esmfold_v1()`. Two packages are required for that to
        work, not just one: `esm` (fair-esm) provides `esm.pretrained`, but
        `esm/esmfold/v1/esmfold.py` -- imported transitively as soon as
        `esm.pretrained.esmfold_v1` is touched -- itself does
        `from openfold.data.data_transforms import make_atom14_masks` and
        two more `openfold.*` imports. `openfold` is a *separate* package
        (aqlaboratory/openfold) that fair-esm's own setup.py does NOT declare
        as a dependency (confirmed via fair-esm's setup.py "esmfold" extra:
        biopython/deepspeed/dm-tree/pytorch-lightning/omegaconf/
        ml-collections/einops/scipy -- no "openfold" entry). Checking only
        `esm` would report local execution as available when it would still
        fail with `ModuleNotFoundError: No module named 'openfold'`.

        This check runs in the same process that will submit the SLURM job,
        which activates the same `conda activate sequora` env the job script
        itself activates (see slurm_manager.py's job template) -- there is no
        separate submit-node vs. compute-node Python environment in this
        project, so checking importability here checks the right environment.
        """
        import importlib.util
        return (
            importlib.util.find_spec("esm") is not None
            and importlib.util.find_spec("openfold") is not None
        )

    async def api_execute(self, sequence: str, chain_id: str = "A", **kwargs) -> ToolResult:
        """
        Fold via ESMFold2 (ESM Atlas endpoint), falling back to ESMFold v1.

        ESMFold2 is tried first: it is the newer model, takes 700 residues rather
        than v1's 400, and returns pTM directly instead of only a PDB whose
        B-factor column has to be re-read. v1 stays as a fallback so an outage of
        one endpoint does not take folding out entirely -- which is what used to
        happen, since v1 was the only API path.
        """
        # Ignore extra parameters like save_pdb (agent sometimes passes these)
        import re
        sequence = re.sub(r'[^A-Za-z]', '', (sequence or "").upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        if len(sequence) > ESMFOLD2_MAX_LEN:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    f"Sequence is {len(sequence)} residues; the ESMFold2 endpoint folds up to "
                    f"{ESMFOLD2_MAX_LEN}. Fold the functional domain on its own (locate it with "
                    f"hmmer_domain_search or search_interpro_domains and pass that subsequence), "
                    f"or use openfold_structure for a full-length local AF2 run."
                )
            )

        errors = []
        try:
            limiter = get_rate_limiter()
            await limiter.acquire("esm")

            async with httpx.AsyncClient(timeout=300.0) as client:
                try:
                    response = await client.post(ESMFOLD2_URL, json={"sequence": sequence})
                    response.raise_for_status()
                    payload = response.json()
                    pdb_text = payload["pdb"]
                    # ESMFold2 reports pLDDT and pTM on 0-1; this project reports
                    # pLDDT on the conventional 0-100 scale.
                    plddt_scores = [100.0 * float(v) for v in (payload.get("plddt") or [])]
                    if not plddt_scores:
                        plddt_scores = self._extract_plddt_from_pdb(pdb_text)
                    return self._fold_result(
                        pdb_text, plddt_scores, sequence, chain_id,
                        method="ESMFold2 (esmfold2-fast-2026-05, ESM Atlas endpoint)",
                        ptm=payload.get("ptm"), api="esm_atlas_fold",
                    )
                except Exception as exc:
                    errors.append(f"ESMFold2: {type(exc).__name__}: {exc}")

                if len(sequence) > ESMFOLD_V1_MAX_LEN:
                    return ToolResult(
                        success=False, data=None,
                        error=(f"ESMFold2 endpoint failed and the sequence is too long for the "
                               f"ESMFold v1 fallback (max {ESMFOLD_V1_MAX_LEN}). " + "; ".join(errors)),
                    )
                response = await client.post(
                    ESMFOLD_V1_URL,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    data=sequence,
                )
                response.raise_for_status()
                pdb_text = response.text
                return self._fold_result(
                    pdb_text, self._extract_plddt_from_pdb(pdb_text), sequence, chain_id,
                    method="ESMFold v1 (api.esmatlas.com fallback)", ptm=None, api="esm",
                    warning="; ".join(errors),
                )

        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                data=None,
                error="ESMFold API timeout (>5 minutes). " + "; ".join(errors)
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"ESMFold API error: {e}. " + "; ".join(errors)
            )

    def _fold_result(self, pdb_text, plddt_scores, sequence, chain_id, *, method,
                     ptm=None, api="esm", warning=None) -> ToolResult:
        """Assemble the standard fold payload, including residue-level detail."""
        confidence = summarize_confidence(plddt_scores)
        data = {
            "pdb_structure": pdb_text,
            "sequence_length": len(sequence),
            "mean_plddt": confidence.get("mean_plddt", 0.0),
            "plddt_scores": [round(v, 1) for v in plddt_scores],
            "confidence": confidence,
            "method": method,
        }
        if ptm is not None:
            data["ptm"] = round(float(ptm), 3)
            data["ptm_interpretation"] = (
                "pTM > 0.7 a confident overall fold; < 0.5 the global topology is unreliable "
                "even where individual pLDDT is high"
            )
        ss = secondary_structure(pdb_text)
        if ss:
            data["secondary_structure"] = ss
        if warning:
            data["warning"] = warning
        return ToolResult(success=True, data=data,
                          metadata={"api": api, "chain_id": chain_id})

    async def slurm_execute(self, sequence: str, chain_id: str = "A") -> ToolResult:
        """
        Execute ESMFold locally via SLURM.

        Requires: esmfold installed on SLURM cluster
        """
        from sequora_mcp.execution.slurm_manager import SlurmJobManager

        manager = SlurmJobManager()

        # Create job script
        job_script = f"""
import esm
import torch

# Load model
model = esm.pretrained.esmfold_v1()
model = model.eval().cuda() if torch.cuda.is_available() else model.eval()

# Predict structure
sequence = "{sequence}"
with torch.no_grad():
    output = model.infer_pdb(sequence)

# Save PDB
with open("result.json", "w") as f:
    import json
    json.dump({{"pdb_structure": output, "method": "ESMFold SLURM"}}, f)
"""

        try:
            result = await manager.submit_and_wait(
                tool_name="esmfold",
                command=f"python -c '{job_script}'",
                config=self.slurm_config,
                input_data={"sequence": sequence},
                timeout=1800  # 30 minutes
            )

            if result.success:
                pdb_structure = result.data.get("pdb_structure", "")
                plddt_scores = self._extract_plddt_from_pdb(pdb_structure)
                mean_plddt = sum(plddt_scores) / len(plddt_scores) if plddt_scores else 0.0

                return ToolResult(
                    success=True,
                    data={
                        "pdb_structure": pdb_structure,
                        "sequence_length": len(sequence),
                        "mean_plddt": round(mean_plddt, 2),
                        "plddt_scores": plddt_scores,
                        "method": "ESMFold SLURM"
                    }
                )
            else:
                return result

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"ESMFold SLURM execution failed: {type(e).__name__}: {e}"
            )

    def _extract_plddt_from_pdb(self, pdb_text: str) -> list:
        """Extract pLDDT confidence scores from PDB B-factor column.

        Normalizes to the conventional 0-100 pLDDT scale. The hosted ESM
        Metagenomic Atlas API (used by api_execute) writes per-residue
        confidence into the B-factor column as a 0-1 fraction (e.g. 0.17,
        0.84) -- confirmed from real archived API responses in this repo --
        instead of the 0-100 scale that local ESMFold/AlphaFold PDB output
        conventionally uses. A real pLDDT (a percentage-like confidence)
        is never <=1.5 for every residue in a chain, so detect the
        fractional scale and rescale rather than hardcoding the *100 to one
        call site -- this stays correct for the local SLURM path (whose
        B-factors already come out 0-100) and self-heals if the hosted API
        is ever fixed to emit 0-100 directly.
        """
        scores = []
        for line in pdb_text.split('\n'):
            if line.startswith('ATOM'):
                try:
                    # B-factor is in columns 61-66
                    b_factor = float(line[60:66].strip())
                    scores.append(b_factor)
                except (ValueError, IndexError):
                    continue

        if scores and max(scores) <= 1.5:
            scores = [s * 100 for s in scores]

        return scores

    def mock_execute(self, sequence: str, chain_id: str = "A") -> ToolResult:
        """Mock ESMFold execution for testing."""
        return ToolResult(
            success=True,
            data={
                "pdb_structure": "MOCK PDB DATA...",
                "sequence_length": len(sequence),
                "mean_plddt": 85.3,
                "plddt_scores": [85.0] * min(len(sequence), 50),
                "method": "ESMFold MOCK"
            },
            metadata={"mock": True}
        )


class AlphaFoldTool(HybridExecutionTool):
    """
    AlphaFold protein structure prediction.

    High-accuracy structure prediction (slower than ESMFold).
    API: AlphaFold Server (if available)
    Local: AlphaFold2 on SLURM (requires GPU)
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "alphafold_structure",
            "description": "Predict protein 3D structure using AlphaFold. Returns PDB structure with high accuracy. Typically takes 5-10 minutes per sequence.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "model_preset": {
                        "type": "string",
                        "description": "AlphaFold model preset",
                        "enum": ["monomer", "monomer_casp14", "multimer"],
                        "default": "monomer"
                    }
                },
                "required": ["sequence"]
            }
        }

    def has_api_available(self) -> bool:
        """
        EMBL-EBI AlphaFold Database provides a REST API for pre-computed structures.

        API: https://alphafold.ebi.ac.uk/api/
        For proteins in UniProtKB, we can retrieve pre-computed structures.
        For novel sequences, fall back to ColabFold on SLURM.
        """
        return True

    def has_local_available(self) -> bool:
        """Check if ColabFold is available for local execution."""
        import shutil
        # Check if colabfold_batch command exists
        return shutil.which("colabfold_batch") is not None

    async def api_execute(self, sequence: str, model_preset: str = "monomer", uniprot_id: Optional[str] = None) -> ToolResult:
        """
        Retrieve AlphaFold structure from EMBL-EBI AlphaFold Database API.

        The EMBL-EBI provides pre-computed AlphaFold structures for proteins in UniProtKB.
        API: https://alphafold.ebi.ac.uk/api/

        Workflow:
        1. If uniprot_id provided, directly fetch structure
        2. Otherwise, search UniProt by sequence to find matching protein
        3. If no match found in database, fall back to SLURM execution

        Args:
            sequence: Protein sequence
            model_preset: Model preset (used if SLURM fallback needed)
            uniprot_id: Optional UniProt accession to directly retrieve structure

        Returns:
            ToolResult with PDB structure from AlphaFold DB
        """
        import re

        # Clean sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        # EMBL-EBI AlphaFold DB API base URL
        alphafold_api = "https://alphafold.ebi.ac.uk/api"

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                # Step 1: Try to get structure by UniProt ID if provided
                if uniprot_id:
                    accession = uniprot_id
                else:
                    # Step 2: Search UniProt for matching protein by sequence
                    # First try exact sequence match via UniProt
                    uniprot_search_url = "https://rest.uniprot.org/uniprotkb/search"

                    # For short sequences, search by sequence; for longer ones, BLAST would be better
                    # but UniProt API doesn't support direct sequence search well
                    # Instead, we'll try to find by sequence length and composition
                    search_response = await client.get(
                        uniprot_search_url,
                        params={
                            "query": f"length:{len(sequence)}",
                            "size": 5,
                            "format": "json",
                            "fields": "accession,sequence"
                        }
                    )

                    accession = None
                    if search_response.status_code == 200:
                        results = search_response.json().get("results", [])
                        # Find exact sequence match
                        for result in results:
                            result_seq = result.get("sequence", {}).get("value", "")
                            if result_seq == sequence:
                                accession = result.get("primaryAccession")
                                break

                    if not accession:
                        # No match in UniProt - fall back to SLURM
                        return ToolResult(
                            success=False,
                            data=None,
                            error=(
                                "Sequence not found in AlphaFold Database (EMBL-EBI). "
                                "This sequence may not be in UniProtKB. "
                                "Falling back to SLURM execution with ColabFold for de novo prediction."
                            ),
                            metadata={"fallback_to_slurm": True}
                        )

                # Step 3: Fetch AlphaFold structure from EMBL-EBI
                # Check if AlphaFold prediction exists
                prediction_url = f"{alphafold_api}/prediction/{accession}"
                pred_response = await client.get(prediction_url)

                if pred_response.status_code == 404:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=(
                            f"No AlphaFold prediction available for {accession} in EMBL-EBI database. "
                            "Falling back to SLURM execution with ColabFold."
                        ),
                        metadata={"fallback_to_slurm": True, "uniprot_id": accession}
                    )

                pred_response.raise_for_status()
                pred_data = pred_response.json()

                # Get PDB URL from prediction metadata
                if isinstance(pred_data, list) and len(pred_data) > 0:
                    pred_entry = pred_data[0]
                else:
                    pred_entry = pred_data

                pdb_url = pred_entry.get("pdbUrl")
                if not pdb_url:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"No PDB URL found for {accession}"
                    )

                # Fetch PDB structure
                pdb_response = await client.get(pdb_url)
                pdb_response.raise_for_status()
                pdb_text = pdb_response.text

                # Extract pLDDT scores from B-factor column
                plddt_scores = self._extract_plddt_from_pdb(pdb_text)
                mean_plddt = sum(plddt_scores) / len(plddt_scores) if plddt_scores else 0.0

                return ToolResult(
                    success=True,
                    data={
                        "pdb_structure": pdb_text,
                        "sequence_length": len(sequence),
                        "mean_plddt": round(mean_plddt, 2),
                        "plddt_scores": plddt_scores[::max(1, len(plddt_scores) // 100)],  # Subsample
                        "method": "AlphaFold DB (EMBL-EBI)",
                        "uniprot_id": accession,
                        "model_version": pred_entry.get("modelCreatedDate", "unknown")
                    },
                    metadata={
                        "api": "alphafold_ebi",
                        "uniprot_id": accession,
                        "gene": pred_entry.get("gene", ""),
                        "organism": pred_entry.get("organismScientificName", "")
                    }
                )

        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                data=None,
                error="EMBL-EBI AlphaFold API timeout. Try again or use SLURM mode."
            )
        except httpx.HTTPStatusError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"EMBL-EBI AlphaFold API error ({e.response.status_code}): {e.response.text[:200]}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"AlphaFold API error: {type(e).__name__}: {e}"
            )

    def _extract_plddt_from_pdb(self, pdb_text: str) -> list:
        """Extract pLDDT confidence scores from PDB B-factor column."""
        scores = []
        for line in pdb_text.split('\n'):
            if line.startswith('ATOM'):
                try:
                    # B-factor is in columns 61-66
                    b_factor = float(line[60:66].strip())
                    scores.append(b_factor)
                except (ValueError, IndexError):
                    continue
        return scores

    async def slurm_execute(
        self,
        sequence: str,
        model_preset: str = "monomer",
        uniprot_id: Optional[str] = None,
    ) -> ToolResult:
        """
        Execute AlphaFold2 locally via SLURM using ColabFold.

        ColabFold is a faster implementation of AlphaFold with:
        - 3-10x faster than original AlphaFold2
        - Lower memory requirements
        - Uses MMseqs2 for MSA generation (faster than HHBlits/JackHMMER)
        - Produces compatible PDB outputs

        Requirements:
            - ColabFold installed on cluster: pip install colabfold[alphafold]
            - GPU recommended (much faster, but works on CPU)

        Args:
            sequence: Protein sequence (single-letter amino acid codes)
            model_preset: Model preset ("monomer", "monomer_casp14", "multimer")

        Returns:
            ToolResult with PDB structure and pLDDT scores
        """
        from sequora_mcp.execution.slurm_manager import SlurmJobManager
        import tempfile
        import re

        # Validate sequence
        sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

        if len(sequence) < 10:
            return ToolResult(
                success=False,
                data=None,
                error="Sequence too short (minimum 10 residues)"
            )

        # ColabFold has no hard limit, but very long sequences are slow
        if len(sequence) > 2000:
            return ToolResult(
                success=False,
                data=None,
                error=f"Sequence too long ({len(sequence)} residues, max 2000). Consider using domain prediction first."
            )

        manager = SlurmJobManager()

        # Map model presets to ColabFold format
        model_type_map = {
            "monomer": "alphafold2_ptm",
            "monomer_casp14": "alphafold2",
            "multimer": "alphafold2_multimer_v3"
        }
        model_type = model_type_map.get(model_preset, "alphafold2_ptm")

        # Create FASTA content
        fasta_content = f">query\n{sequence}\n"

        # Build ColabFold command
        # Command writes results to job directory
        command = f"""
# Create input FASTA file
cat > input.fasta <<'EOF'
{fasta_content}
EOF

# Run ColabFold
# --use-gpu-relax: Use GPU for Amber relaxation (if GPU available)
# --num-recycle 3: Number of recycles (3 is default)
# --model-type: Which AlphaFold model to use
colabfold_batch \\
    --use-gpu-relax \\
    --num-recycle 3 \\
    --model-type {model_type} \\
    input.fasta \\
    output_structures/

# Find the PDB file (ColabFold creates multiple ranked PDBs)
# Use rank_001 (best prediction)
PDB_FILE=$(find output_structures -name "*rank_001*.pdb" | head -1)

if [ -z "$PDB_FILE" ]; then
    echo '{{"error": "No PDB file generated"}}' > result.json
    exit 1
fi

# Extract pLDDT scores from PDB B-factor column
python3 <<'PYTHON_EOF'
import json
import re

pdb_file = "$PDB_FILE"

# Read PDB
with open(pdb_file, 'r') as f:
    pdb_text = f.read()

# Extract pLDDT scores (in B-factor column)
plddt_scores = []
for line in pdb_text.split('\\n'):
    if line.startswith('ATOM'):
        try:
            b_factor = float(line[60:66].strip())
            plddt_scores.append(b_factor)
        except (ValueError, IndexError):
            pass

mean_plddt = sum(plddt_scores) / len(plddt_scores) if plddt_scores else 0.0

# Write result
result = {{
    "pdb_structure": pdb_text,
    "sequence_length": {len(sequence)},
    "mean_plddt": round(mean_plddt, 2),
    "plddt_scores": plddt_scores[::{max(1, len(sequence) // 100)}],  # Subsample for large proteins
    "method": "ColabFold SLURM",
    "model_preset": "{model_preset}"
}}

with open('result.json', 'w') as f:
    json.dump(result, f)

print(f"Structure prediction complete: pLDDT={{mean_plddt:.2f}}")
PYTHON_EOF
"""

        # Configure SLURM resources (GPU recommended but not required)
        slurm_config = {
            "partition": slurm_partition(),
            "cpus_per_task": 8,
            "mem": "32G",
            "time": "02:00:00",  # 2 hours (ColabFold is fast)
        }

        # Add GPU if available (much faster)
        # Note: Only add if cluster has GPUs available
        # slurm_config["gres"] = "gpu:1"  # Uncomment if GPUs available

        try:
            result = await manager.submit_and_wait(
                tool_name="alphafold",
                command=command,
                config=slurm_config,
                input_data={"sequence": sequence, "model_preset": model_preset},
                timeout=7200  # 2 hours
            )

            if result.success:
                # Verify result has expected fields
                if "pdb_structure" not in result.data:
                    return ToolResult(
                        success=False,
                        data=None,
                        error="ColabFold completed but did not produce PDB structure"
                    )

                return result
            else:
                # Check if error is due to missing ColabFold
                if "colabfold" in result.error.lower() or "command not found" in result.error.lower():
                    return ToolResult(
                        success=False,
                        data=None,
                        error=(
                            "ColabFold not installed on cluster. "
                            "Install with: pip install colabfold[alphafold]. "
                            "Alternatively, use ESMFold which has API access."
                        )
                    )
                return result

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"ColabFold SLURM execution failed: {type(e).__name__}: {e}"
            )

    def mock_execute(self, sequence: str, model_preset: str = "monomer") -> ToolResult:
        """Mock AlphaFold execution for testing."""
        return ToolResult(
            success=True,
            data={
                "pdb_structure": "MOCK ALPHAFOLD PDB DATA...",
                "sequence_length": len(sequence),
                "mean_plddt": 92.1,
                "plddt_scores": [92.0] * min(len(sequence), 50),
                "method": "AlphaFold MOCK"
            },
            metadata={"mock": True}
        )
