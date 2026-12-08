"""
Genome alignment with minimap2 (local), falling back to NCBI BLAST (remote).

Named for the aligner it actually wraps: minimap2 is the only alignment engine
in this module. The previous name, local_alignment_tools, read as though it
bundled several aligners or did Smith-Waterman local alignment; it does neither.

Genome references live in <data_dir>/genomes/ (sequora_mcp/paths.py) and
cover the ten assemblies in SPECIES_REFS. For an assembly with no local index,
align_to_genome falls back to NCBI BLAST restricted to that organism -- which is
the only remote multi-species aligner still usable: UCSC BLAT now serves a
Cloudflare bot challenge even with output=json, Ensembl REST has no
query-alignment endpoint (its /alignment/region/ returns precomputed
comparative alignments, not alignments of a supplied sequence), and EBI's
ncbiblast offers no genomic nucleotide databases beyond SARS-CoV-2. All three
re-verified 2026-10-05.

Human is stored as per-chromosome indexes (chr1.mmi ... chrY.mmi), not one
hg38.mmi, because that is what was built. _ref_path() understands both layouts.
"""
import subprocess
import tempfile
import os
import re
import concurrent.futures
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sequora_mcp.paths import DATA_DIR
from .base import BioinformaticsTool, ToolResult

GENOME_DIR = DATA_DIR / "genomes"

# Species genomes: (index_or_fasta, common_name, scientific_name)
# Ordered by genome size (smallest first for fast sequential search).
# Entries with missing .mmi and .fa.gz are silently skipped at runtime via _ref_path().
SPECIES_REFS = [
    ("sacCer3",  "yeast",     "Saccharomyces cerevisiae"),
    ("ce11",     "worm",      "Caenorhabditis elegans"),
    ("dm6",      "fly",       "Drosophila melanogaster"),
    ("xenTro10", "frog",      "Xenopus tropicalis"),
    ("danRer11", "zebrafish", "Danio rerio"),
    ("galGal6",  "chicken",   "Gallus gallus"),
    ("rn7",      "rat",       "Rattus norvegicus"),
    ("mm39",     "mouse",     "Mus musculus"),
    ("bosTau9",  "cow",       "Bos taurus"),
    ("hg38",     "human",     "Homo sapiens"),
]


def _chrom_indexes(name: str) -> List[Path]:
    """
    Per-chromosome indexes for an assembly, if that is how it was built.

    Only human is stored this way here (chr1.mmi ... chrY.mmi, 25 files, 8.3GB).
    This is why human had to be special-cased before: _ref_path looked solely
    for `<name>.mmi`, found no hg38.mmi, and silently dropped human from
    SPECIES_REFS resolution -- so the multi-species scan could not return
    "human" at all, and a human query was reported as the best NON-human match
    instead (a real human HBB fragment came back as "cow", 48.7% identity,
    2026-10-05). Returning the chromosome set here lets one code path serve both
    layouts.
    """
    if name != "hg38":
        return []
    return sorted(GENOME_DIR.glob("chr*.mmi"))


def _ref_paths(name: str, require_indexed: bool = False) -> List[Path]:
    """
    Every reference file for an assembly: a single .mmi, a per-chromosome set,
    or an unindexed .fa.gz fallback.

    Pass require_indexed=True to skip unindexed .fa.gz files (e.g., for species
    identification where scanning a 3 GB .fa.gz would take >30s).
    """
    mmi = GENOME_DIR / f"{name}.mmi"
    if mmi.exists():
        return [mmi]
    chroms = _chrom_indexes(name)
    if chroms:
        return chroms
    faz = GENOME_DIR / f"{name}.fa.gz"
    if not require_indexed and faz.exists():
        return [faz]
    return []


def _ref_path(name: str, require_indexed: bool = False) -> Optional[Path]:
    """First reference file for an assembly, or None. See _ref_paths()."""
    refs = _ref_paths(name, require_indexed=require_indexed)
    return refs[0] if refs else None


def _run_minimap2(ref: Path, query_seq: str) -> Tuple[Optional[List[dict]], str]:
    """
    Run minimap2 and return (hits, error_msg).
    hits is a list of dicts with: tname, tstart (1-indexed), tend, matches, identity_pct
    """
    query_seq = re.sub(r'[^A-Za-z]', '', query_seq.upper())
    if len(query_seq) < 20:
        return None, "Sequence too short (minimum 20bp)"

    with tempfile.NamedTemporaryFile(suffix=".fa", mode="w", delete=False) as tmp:
        tmp.write(f">query\n{query_seq}\n")
        tmp_path = tmp.name

    try:
        cmd = [
            "minimap2",
            "-x", "sr",          # short read preset (good for 100-300bp sequences)
            "--secondary=no",     # only primary alignments
            "-c",                 # output cigar
            str(ref),
            tmp_path,
        ]
        # 120s, not 30s. Wall time here is dominated by loading the index, not
        # by aligning a 150bp query, and the species scan loads ten of them at
        # once (mm39 alone is 7.3GB) off a shared Lustre filesystem. At 30s that
        # raced: one GeneTuring mouse query reported "no confident species match,
        # best 0.0% identity" while minimap2 run on its own against mm39 found a
        # perfect 142/142 full-length match on chr3 (2026-10-06). A timeout that
        # presents as absence-of-homology is the worst failure mode available, so
        # the budget is now generous and timeouts are reported, not swallowed --
        # see _identify_species.
        timeout_s = int(os.environ.get("MINIMAP2_TIMEOUT", "120"))
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s
        )
        if result.returncode != 0 and result.returncode != 1:
            return None, f"minimap2 failed: {result.stderr[:200]}"

        hits = []
        for line in result.stdout.strip().split('\n'):
            if not line:
                continue
            cols = line.split('\t')
            if len(cols) < 12:
                continue
            try:
                # PAF: 0 qname, 1 qlen, 2 qstart, 3 qend, 4 strand, 5 tname,
                #      6 tlen, 7 tstart, 8 tend, 9 matches, 10 block_len, 11 mapq
                q_len = int(cols[1])
                q_start = int(cols[2])
                q_end = int(cols[3])
                tname = cols[5]
                tstart = int(cols[7])  # 0-indexed
                tend = int(cols[8])    # 0-indexed exclusive
                matches = int(cols[9])
                block_len = int(cols[10])
                mapq = int(cols[11])

                # Identity and coverage are DIFFERENT things and were previously
                # conflated: identity_pct was matches/query_length, which silently
                # folds partial alignment into the identity figure. A real human
                # HBB cDNA fragment scored 58.9% against hg38 (2026-10-05) -- not
                # because the bases disagree, but because spliced cDNA only aligns
                # contiguously within one exon against genomic DNA, so ~41% of the
                # query had nowhere to align. Reported separately now:
                #   identity_pct    = matches / aligned block length  (true identity)
                #   query_coverage  = aligned query span / query length
                identity_pct = round(matches / max(block_len, 1) * 100, 1)
                query_coverage = round((q_end - q_start) / max(q_len, 1) * 100, 1)

                hits.append({
                    "tname": tname,
                    "tstart": tstart + 1,   # convert to 1-indexed
                    "tend": tend,
                    "matches": matches,
                    "alignment_length": block_len,
                    "identity_pct": identity_pct,
                    "query_coverage_pct": query_coverage,
                    "mapq": mapq,
                    "coordinate": f"{tname}:{tstart + 1}-{tend}",
                })
            except (ValueError, IndexError):
                continue

        # Rank by matching bases -- see _alignment_rank for why identity alone
        # is not a safe key.
        hits.sort(key=_alignment_rank)
        return hits, ""

    except subprocess.TimeoutExpired:
        return None, f"minimap2 timed out after {timeout_s}s"
    except FileNotFoundError:
        return None, "minimap2 not found — install with: conda install -c bioconda minimap2"
    except Exception as e:
        return None, f"minimap2 error: {type(e).__name__}: {e}"
    finally:
        os.unlink(tmp_path)


class LocalHumanAlignmentTool(BioinformaticsTool):
    """
    Align a DNA sequence to the human genome (hg38) using local minimap2.
    Returns chromosomal coordinates in chrN:start-end format.
    ~1000x faster than NCBI BLAST.
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "align_to_human_genome",
            "description": (
                "Align DNA to human genome (hg38) using local minimap2. "
                "Returns chromosome coordinates (e.g., chr8:7081648-7081782) in <1s. "
                "Use instead of BLAST for human genomic sequence alignment."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {"type": "string", "description": "DNA sequence (min 20bp)"},
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, **kwargs) -> ToolResult:
        seq_clean = re.sub(r'[^A-Za-z]', '', sequence.upper())

        # Try combined hg38 index first (fastest, single file)
        hg38_mmi = GENOME_DIR / "hg38.mmi"
        if hg38_mmi.exists():
            hits, err = _run_minimap2(hg38_mmi, sequence)
            if hits:
                top = hits[0]
                return ToolResult(
                    success=True,
                    data={
                        "query_length": len(seq_clean),
                        "genome": "hg38",
                        "num_hits": len(hits),
                        "coordinate": top["coordinate"],
                        "hits": hits[:5],
                    },
                    metadata={"reference": "hg38.mmi", "tool": "minimap2"}
                )
            return ToolResult(
                success=False, data=None,
                error="No alignment found in hg38 reference genome"
            )

        # Fall back: search all available individual chromosome .mmi files in parallel
        chr_mmis = sorted(GENOME_DIR.glob("chr*.mmi"))
        if not chr_mmis:
            return ToolResult(
                success=False, data=None,
                error=(
                    "No hg38 genome index available. "
                    f"Run: minimap2 -x sr -d {GENOME_DIR / 'hg38.mmi'} "
                    "chr1.fa.gz chr2.fa.gz ... (all chromosomes)"
                )
            )

        best_hit = None
        best_identity = 0

        def search_one(mmi_path):
            return _run_minimap2(mmi_path, sequence)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(chr_mmis), 25)) as executor:
            futures = {executor.submit(search_one, mmi): mmi for mmi in chr_mmis}
            for future in concurrent.futures.as_completed(futures, timeout=60):
                hits, _ = future.result()
                if hits and hits[0]["identity_pct"] > best_identity:
                    best_identity = hits[0]["identity_pct"]
                    best_hit = hits[0]

        if best_hit:
            return ToolResult(
                success=True,
                data={
                    "query_length": len(seq_clean),
                    "genome": "hg38",
                    "num_hits": 1,
                    "coordinate": best_hit["coordinate"],
                    "hits": [best_hit],
                },
                metadata={"reference": "individual_chr_mmis", "tool": "minimap2"}
            )

        return ToolResult(
            success=False, data=None,
            error=f"No alignment found. Searched {len(chr_mmis)} chromosome indices."
        )

    def mock_execute(self, sequence: str, **kwargs) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "genome": "hg38",
                "num_hits": 1,
                "coordinate": "chr8:7081648-7081782",
                "hits": [{"tname": "chr8", "tstart": 7081648, "tend": 7081782,
                          "matches": len(sequence), "identity_pct": 100.0,
                          "coordinate": "chr8:7081648-7081782"}],
            },
            metadata={"mock": True}
        )


class LocalSpeciesIdentificationTool(BioinformaticsTool):
    """
    Identify the species of a DNA sequence by local minimap2 alignment
    against common model organism genomes.
    Returns common name (e.g., 'worm', 'yeast', 'fly', 'zebrafish').
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "identify_species_local",
            "description": (
                "Identify species of a DNA sequence by alignment to local genome references. "
                "Returns common name (e.g., 'worm', 'yeast', 'zebrafish'). "
                "Searches worm, yeast, fly, zebrafish, mouse, human."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {"type": "string", "description": "DNA sequence (min 20bp)"},
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, **kwargs) -> ToolResult:
        # require_indexed=True skips .fa.gz fallbacks — scanning an unindexed 3 GB
        # genome (e.g., hg38.fa.gz) would stall for >30s with no benefit.
        refs = [
            (genome_name, common_name, sci_name)
            for genome_name, common_name, sci_name in SPECIES_REFS
            if _ref_path(genome_name, require_indexed=True) is not None
        ]

        # Run all species alignments in parallel (wall-clock time ≈ slowest single ref).
        def _align_one(genome_name, common_name, sci_name):
            ref = _ref_path(genome_name, require_indexed=True)
            hits, err = _run_minimap2(ref, sequence)
            if hits:
                top = hits[0]
                return {
                    "genome": genome_name,
                    "common_name": common_name,
                    "scientific_name": sci_name,
                    "identity_pct": top["identity_pct"],
                    "coordinate": top["coordinate"],
                }
            return None

        # No references on disk => ThreadPoolExecutor(max_workers=0) raises
        # "max_workers must be greater than 0", which surfaced to the agent as an
        # opaque crash rather than a setup problem (2026-10-04 audit: only human
        # chr*.mmi indexes are present, so SPECIES_REFS resolved to nothing).
        if not refs:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    "No local species genome indexes found in "
                    f"{GENOME_DIR}. This tool needs per-species minimap2 indexes "
                    f"({', '.join(g for g, _, _ in SPECIES_REFS)}); only human "
                    "chromosome indexes are installed. Use blat_identify_species "
                    "(remote UCSC) or identify_species (BLAST-based) instead, or "
                    "build an index with: minimap2 -x sr -d "
                    f"{GENOME_DIR}/<name>.mmi <genome.fa>"
                ),
                metadata={"available_references": []},
            )

        all_matches = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(refs)) as pool:
            futures = {pool.submit(_align_one, *r): r for r in refs}
            for fut in concurrent.futures.as_completed(futures):
                match = fut.result()
                if match:
                    all_matches.append(match)

        if not all_matches:
            return ToolResult(
                success=False,
                data=None,
                error=(
                    "No species match found. Available references: " +
                    ", ".join(g for g, _, _ in refs)
                )
            )

        best = max(all_matches, key=lambda m: m["identity_pct"])
        return ToolResult(
            success=True,
            data={
                "best_match_common": best["common_name"],
                "best_match_scientific": best["scientific_name"],
                "best_identity_pct": best["identity_pct"],
                "coordinate": best["coordinate"],
                "all_matches": sorted(all_matches, key=lambda m: m["identity_pct"], reverse=True),
            },
            metadata={"tool": "minimap2_local"}
        )

    def mock_execute(self, sequence: str, **kwargs) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "best_match_common": "worm",
                "best_match_scientific": "Caenorhabditis elegans",
                "best_identity_pct": 98.5,
                "coordinate": "chrI:1234567-1234700",
                "all_matches": [{"genome": "ce11", "common_name": "worm",
                                  "scientific_name": "Caenorhabditis elegans",
                                  "identity_pct": 98.5}],
            },
            metadata={"mock": True}
        )


# Minimum identity for a species call to be believed. minimap2 will happily
# report a short, low-identity alignment against almost any large genome, and
# the previous species-ID tool reported the best of whatever it found with no
# floor -- so a worm query came back "frog, 31.9%" while frog, zebrafish, rat
# and mouse all tied at exactly 31.9% (2026-10-05). Ties at the noise level are
# the signature of no real match. 80% is conservative for same-species
# identification of a short genomic fragment while still tolerating sequencing
# differences and assembly variants.
def _alignment_rank(hit: dict):
    """
    Sort key for alignments: most matching bases first, then identity, then coverage.

    Ranking on identity alone is wrong when results are pooled across several
    references, and it produced real wrong answers. hg38 is searched as 25
    per-chromosome indexes, so a 144bp query can return a 144/144 match on chr7
    AND an incidental 25/25 match on chr17 -- both 100% identity. Sorting by
    identity alone left them tied, Python's stable sort kept collection order,
    and the glob order puts chr17 before chr7, so the 25bp fragment won and the
    tool reported the wrong chromosome. That accounted for 5 of 8 failures on
    GeneTuring's human-alignment set (2026-10-06).

    `matches` (PAF column 10, the count of matching bases) is the natural score:
    it already combines length and identity, so a full-length near-perfect
    alignment outranks a short perfect one without needing a hand-tuned weight.
    """
    return (
        -(hit.get("matches") or 0),
        -(hit.get("identity_pct") or 0),
        -(hit.get("query_coverage_pct") or 0),
    )


MIN_SPECIES_IDENTITY = 90.0

# ...and a coverage floor alongside it. Identity alone is not enough: a 20bp
# repeat can align at 100% identity to almost any large genome while explaining
# almost none of the query. Both must clear their floor for a species call.
# Coverage is deliberately the looser of the two, because a spliced cDNA query
# legitimately covers only one exon against a genomic reference.
MIN_SPECIES_COVERAGE = 40.0


class Minimap2AlignmentTool(BioinformaticsTool):
    """
    One alignment entry point for every genome, local-first.

    Replaces the previous split between a human-only tool and a separate
    multi-species tool: the assembly is now a parameter, and `genome="auto"`
    does the species scan. Human is no longer a special case in the interface
    (it is still a special case on disk -- see _chrom_indexes).
    """

    @property
    def schema(self) -> Dict:
        return {
            "name": "align_to_genome",
            "description": (
                "Align a DNA sequence to a reference genome with minimap2 and "
                "return chromosomal coordinates. PRIMARY tool for genomic "
                "coordinates and for species identification. Set genome to an "
                "assembly name for a targeted alignment (hg38 human, mm39 mouse, "
                "danRer11 zebrafish, ce11 worm, sacCer3 yeast, dm6 fly, rn7 rat, "
                "galGal6 chicken, xenTro10 frog, bosTau9 cow), or genome='auto' "
                "to scan every local genome and identify the species. Local "
                "alignment takes 2-20s. For an assembly with no local index, "
                "falls back to NCBI BLAST restricted to that organism (minutes) "
                "unless allow_remote=false."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA sequence (minimum 20bp, ATGCN)",
                    },
                    "genome": {
                        "type": "string",
                        "description": (
                            "UCSC assembly name, or 'auto' to scan all local "
                            "genomes and identify the species"
                        ),
                        "default": "hg38",
                    },
                    "allow_remote": {
                        "type": "boolean",
                        "description": (
                            "Fall back to NCBI BLAST when the assembly has no "
                            "local index (slow, minutes)"
                        ),
                        "default": True,
                    },
                },
                "required": ["sequence"],
            },
        }

    def real_execute(
        self,
        sequence: str,
        genome: str = "hg38",
        allow_remote: bool = True,
        **kwargs,
    ) -> ToolResult:
        seq = re.sub(r"[^A-Za-z]", "", (sequence or "").upper())
        if len(seq) < 20:
            return ToolResult(
                success=False, data=None,
                error="Sequence too short (minimum 20bp)",
            )

        if genome == "auto":
            return self._identify_species(seq)

        refs = _ref_paths(genome, require_indexed=False)
        if refs:
            return self._align_local(seq, genome, refs)

        if not allow_remote:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"No local index for '{genome}' and allow_remote=false. "
                    f"Locally available: {sorted(self._available())}. Build one "
                    f"with: minimap2 -x sr -d {GENOME_DIR}/{genome}.mmi <genome.fa>"
                ),
            )
        return self._align_remote(seq, genome)

    # ------------------------------------------------------------------ local

    @staticmethod
    def _available() -> List[str]:
        return [g for g, _, _ in SPECIES_REFS if _ref_paths(g, require_indexed=True)]

    def _align_local(self, seq: str, genome: str, refs: List[Path]) -> ToolResult:
        """Align against one assembly, searching its reference files in parallel."""
        hits: List[dict] = []
        errors: List[str] = []

        def _one(ref: Path):
            return _run_minimap2(ref, seq)

        workers = max(1, min(len(refs), 25))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for got, err in pool.map(_one, refs):
                if got:
                    hits.extend(got)
                elif err:
                    errors.append(err)

        if not hits:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"No alignment to {genome}. "
                    + (f"({errors[0]})" if errors else "Sequence may not be present "
                       "in this assembly; try genome='auto' or blast_nucleotide.")
                ),
                metadata={"genome": genome, "execution": "local_minimap2"},
            )

        hits.sort(key=_alignment_rank)
        top = hits[0]

        # Flag repeat ambiguity instead of presenting one locus as definitive.
        # Some query sequences occur identically at several places in the genome
        # (segmental duplications, and the acrocentric p-arms of chr13/14/21/22
        # in particular). On GeneTuring's human-alignment set the three residual
        # mismatches are all of this kind: 100% identity and 100% coverage at a
        # locus other than the reference answer, with minimap2 reporting mapq=0 --
        # its own signal for "this mapping is repetitive/ambiguous". One case
        # tied four loci across chr13/14/21/22; another found the reference
        # answer but tied it with an equally perfect match elsewhere. Reporting
        # the tie is correct where asserting a single coordinate is not.
        best_matches = top.get("matches") or 0
        tied = [h for h in hits if (h.get("matches") or 0) == best_matches]
        ambiguous = len(tied) > 1 or (top.get("mapq") == 0)

        data = {
            "genome": genome,
            "coordinate": top.get("coordinate"),
            "identity_pct": top.get("identity_pct"),
            "query_coverage_pct": top.get("query_coverage_pct"),
            "mapq": top.get("mapq"),
            "ambiguous": ambiguous,
            "num_hits": len(hits),
            "hits": hits[:10],
        }
        if ambiguous:
            data["equivalent_loci"] = [h.get("coordinate") for h in tied[:10]]
            data["note"] = (
                f"This sequence aligns equally well to {len(tied)} locus/loci "
                f"at {best_matches} matching bases"
                + (f" and minimap2 reports mapq={top.get('mapq')} "
                   f"(repetitive/ambiguous mapping)" if top.get("mapq") == 0 else "")
                + ". 'coordinate' is one of several equally good placements, not "
                  "a unique assignment -- report the ambiguity rather than a "
                  "single position."
            )

        return ToolResult(
            success=True,
            data=data,
            metadata={"genome": genome, "execution": "local_minimap2",
                      "references_searched": len(refs)},
        )

    def _identify_species(self, seq: str) -> ToolResult:
        """Scan every locally indexed genome and pick the best-supported species."""
        refs = [
            (g, common, sci)
            for g, common, sci in SPECIES_REFS
            if _ref_paths(g, require_indexed=True)
        ]
        if not refs:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"No local genome indexes in {GENOME_DIR}. Build them with "
                    f"data/genomes/build_species_indexes.sh, or use "
                    f"identify_species (SILVA rRNA) / blast_nucleotide instead."
                ),
                metadata={"available_references": []},
            )

        def _one(entry):
            g, common, sci = entry
            best, errs = None, []
            for ref in _ref_paths(g, require_indexed=True):
                got, err = _run_minimap2(ref, seq)
                if err:
                    errs.append(err)
                if got and (best is None
                            or _alignment_rank(got[0]) < _alignment_rank(best)):
                    best = got[0]
            if best is None:
                # Distinguish "searched, nothing there" from "could not search".
                # Swallowing the difference let a timeout look like absence of
                # homology, which is how a real mouse sequence came back
                # unidentified while a direct minimap2 run matched it perfectly.
                return {"genome": g, "common_name": common,
                        "scientific_name": sci, "failed": errs[0]} if errs else None
            return {
                "genome": g, "common_name": common, "scientific_name": sci,
                "identity_pct": best["identity_pct"],
                "query_coverage_pct": best.get("query_coverage_pct"),
                "matches": best.get("matches"),
                "coordinate": best.get("coordinate"),
            }

        matches, failed = [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(refs)) as pool:
            for m in pool.map(_one, refs):
                if not m:
                    continue
                if m.get("failed"):
                    failed.append({"genome": m["genome"], "error": m["failed"]})
                else:
                    matches.append(m)

        matches.sort(key=_alignment_rank)
        confident = [
            m for m in matches
            if m["identity_pct"] >= MIN_SPECIES_IDENTITY
            and (m.get("query_coverage_pct") or 0) >= MIN_SPECIES_COVERAGE
        ]

        if not confident:
            best_seen = matches[0]["identity_pct"] if matches else 0.0
            best_cov = (matches[0].get("query_coverage_pct") or 0.0) if matches else 0.0
            return ToolResult(
                success=False, data=None,
                error=(
                    f"No confident species match across {len(refs)} genomes. "
                    f"Best was {best_seen:.1f}% identity at "
                    f"{best_cov:.1f}% query coverage; a call requires "
                    f">={MIN_SPECIES_IDENTITY}% identity AND "
                    f">={MIN_SPECIES_COVERAGE}% coverage. Hits below those "
                    f"floors are alignment noise, not identification -- naming "
                    f"a species from them would be a false positive. The species "
                    f"may not be among the local genomes; try identify_species "
                    f"(SILVA rRNA) or blast_nucleotide for a broader search."
                    + (f" NOTE: {len(failed)} genome(s) could not be searched "
                       f"({failed[0]['genome']}: {failed[0]['error'][:80]}) -- "
                       f"this result is incomplete, not evidence of absence."
                       if failed else "")
                ),
                metadata={"genomes_searched": [g for g, _, _ in refs],
                          "best_identity_below_floor": best_seen,
                          "genomes_failed": failed,
                          "all_matches": matches[:5]},
            )

        best = confident[0]
        return ToolResult(
            success=True,
            data={
                "best_match_common": best["common_name"],
                "best_match_scientific": best["scientific_name"],
                "best_identity_pct": best["identity_pct"],
                "genome": best["genome"],
                "coordinate": best.get("coordinate"),
                "all_matches": confident,
                "min_identity_threshold": MIN_SPECIES_IDENTITY,
                "min_coverage_threshold": MIN_SPECIES_COVERAGE,
            },
            metadata={"execution": "local_minimap2",
                      "genomes_searched": len(refs),
                      "genomes_failed": failed},
        )

    # ----------------------------------------------------------------- remote

    def _align_remote(self, seq: str, genome: str) -> ToolResult:
        """
        Fall back to NCBI BLAST restricted to the assembly's organism.

        This is the only remote multi-species aligner still available (see module
        docstring). Coverage is far broader than our local index set -- every
        organism in `nt` -- but it is minutes rather than seconds and depends on
        NCBI's public queue, which was congested enough on 2026-10-04 to exhaust
        a 600s budget.
        """
        organism = next(
            (sci for g, _, sci in SPECIES_REFS if g == genome), None
        )
        if not organism:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"Unknown assembly '{genome}': no local index and no known "
                    f"organism mapping for a remote search. Known assemblies: "
                    f"{[g for g, _, _ in SPECIES_REFS]}"
                ),
            )

        from .blast_tools import BlastNucleotideTool

        res = BlastNucleotideTool().execute(
            sequence=seq, database="nt", max_hits=10,
            evalue_threshold=1e-10,
            entrez_query=f"{organism}[Organism]",
        )
        if not res.success:
            return ToolResult(
                success=False, data=None,
                error=f"No local index for '{genome}' and the remote BLAST "
                      f"fallback failed: {res.error}",
                metadata={"genome": genome, "execution": "remote_ncbi_blast"},
            )

        data = res.data or {}
        hits = data.get("hits", [])
        top = hits[0] if hits else None
        coordinate = None
        if top and top.get("hsps"):
            hsp = top["hsps"][0]
            if hsp.get("hit_from") and hsp.get("hit_to"):
                coordinate = (
                    f"{top.get('accession', '?')}:"
                    f"{hsp['hit_from']}-{hsp['hit_to']}"
                )
        return ToolResult(
            success=True,
            data={
                "genome": genome,
                "organism": organism,
                "coordinate": coordinate,
                "identity_pct": (top["hsps"][0].get("identity_percent")
                                 if top and top.get("hsps") else None),
                "num_hits": len(hits),
                "hits": hits[:10],
                "note": (
                    f"No local minimap2 index for {genome}; answered by NCBI "
                    f"BLAST restricted to {organism}. Coordinates are relative "
                    f"to the matched NCBI accession, not a UCSC assembly."
                ),
            },
            metadata={"genome": genome, "execution": "remote_ncbi_blast"},
        )
