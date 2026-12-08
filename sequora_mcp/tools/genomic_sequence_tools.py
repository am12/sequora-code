"""
Fetch DNA sequences from NCBI EFetch by genomic coordinate.

Maps UCSC-style chromosome names (chr1, chr2, ...) to NCBI RefSeq
accessions and retrieves the exact nucleotide sequence via EFetch.
"""
import httpx
import re
from typing import Dict, Optional, Tuple
from .base import BioinformaticsTool, ToolResult, run_async
from ..middleware.auth import load_key

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# hg38 chromosome → RefSeq accession mapping
CHR_TO_REFSEQ: Dict[str, str] = {
    "chr1":  "NC_000001.11", "chr2":  "NC_000002.12", "chr3":  "NC_000003.12",
    "chr4":  "NC_000004.12", "chr5":  "NC_000005.10", "chr6":  "NC_000006.12",
    "chr7":  "NC_000007.14", "chr8":  "NC_000008.11", "chr9":  "NC_000009.12",
    "chr10": "NC_000010.11", "chr11": "NC_000011.10", "chr12": "NC_000012.12",
    "chr13": "NC_000013.11", "chr14": "NC_000014.9",  "chr15": "NC_000015.10",
    "chr16": "NC_000016.10", "chr17": "NC_000017.11", "chr18": "NC_000018.10",
    "chr19": "NC_000019.10", "chr20": "NC_000020.11", "chr21": "NC_000021.9",
    "chr22": "NC_000022.11", "chrX":  "NC_000023.11", "chrY":  "NC_000024.10",
    "chrM":  "NC_012920.1",  "chrMT": "NC_012920.1",
}


def _parse_coordinate(coordinate: str) -> Optional[Tuple[str, int, int]]:
    """Parse 'chrN:start-end' → (chrom, start, end). Returns None on failure."""
    m = re.match(r"(chr\w+):(\d+)-(\d+)", coordinate.strip(), re.IGNORECASE)
    if not m:
        return None
    chrom = m.group(1).lower()
    # Normalise case: chrx → chrX, chry → chrY, chrm → chrM
    for special in ("chrX", "chrY", "chrM", "chrMT"):
        if chrom == special.lower():
            chrom = special
            break
    else:
        chrom = "chr" + chrom[3:]  # e.g. chr01 → chr01 (keep as-is for numbers)
    return chrom, int(m.group(2)), int(m.group(3))


class FetchGenomicSequenceTool(BioinformaticsTool):
    """
    Retrieve the exact DNA sequence at a human genomic coordinate (hg38).
    Queries NCBI EFetch with the RefSeq chromosome accession.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "fetch_genomic_sequence",
            "description": (
                "Fetch the exact DNA sequence at a human (hg38) genomic coordinate. "
                "Input a coordinate like 'chr1:2161322-2161401'. "
                "Returns the raw uppercase DNA sequence with no FASTA header."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "coordinate": {
                        "type": "string",
                        "description": "Genomic coordinate in 'chrN:start-end' format (hg38, 1-based)"
                    },
                    "strand": {
                        "type": "integer",
                        "description": "Strand: 1 for plus (default), 2 for minus/reverse complement",
                        "enum": [1, 2],
                        "default": 1
                    }
                },
                "required": ["coordinate"]
            }
        }

    def real_execute(self, coordinate: str, strand: int = 1, **kwargs) -> ToolResult:
        parsed = _parse_coordinate(coordinate)
        if parsed is None:
            return ToolResult(
                success=False, data=None,
                error=f"Could not parse coordinate '{coordinate}'. Expected format: chrN:start-end"
            )
        chrom, start, end = parsed
        refseq_id = CHR_TO_REFSEQ.get(chrom)
        if refseq_id is None:
            return ToolResult(
                success=False, data=None,
                error=f"No RefSeq accession for chromosome '{chrom}'. Supported: chr1-22, chrX, chrY, chrM"
            )

        try:
            result = run_async(self._fetch(refseq_id, start, end, strand))
            if "error" in result:
                return ToolResult(success=False, data=None, error=result["error"])
            return ToolResult(
                success=True,
                data=result,
                metadata={"coordinate": coordinate, "refseq_id": refseq_id}
            )
        except Exception as e:
            return ToolResult(
                success=False, data=None,
                error=f"EFetch request failed: {type(e).__name__}: {e}"
            )

    async def _fetch(self, refseq_id: str, start: int, end: int, strand: int) -> Dict:
        url = (
            f"{EUTILS_BASE}/efetch.fcgi"
            f"?db=nuccore&id={refseq_id}"
            f"&seq_start={start}&seq_stop={end}"
            f"&rettype=fasta&strand={strand}"
        )
        # NCBI_API_KEY is optional (E-utilities work anonymously) but raises
        # the rate limit from 3 req/s to 10 req/s when present.
        ncbi_key = load_key("ncbi")
        if ncbi_key:
            url += f"&api_key={ncbi_key}"
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            text = response.text

        lines = [ln for ln in text.strip().split("\n") if ln and not ln.startswith(">")]
        sequence = "".join(lines).upper().replace(" ", "")
        if not sequence:
            return {"error": "EFetch returned empty sequence"}
        return {
            "sequence": sequence,
            "length": len(sequence),
            "coordinate": f"{refseq_id}:{start}-{end}",
            "strand": "+" if strand == 1 else "-"
        }

    def mock_execute(self, coordinate: str, strand: int = 1, **kwargs) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "sequence": "ATGCTAGCTAGCTAGCTAGCATGCTAGCTAGCTAGCTAGC",
                "length": 40,
                "coordinate": coordinate,
                "strand": "+"
            },
            metadata={"mock": True}
        )
