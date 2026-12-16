"""
MMseqs2 search tools for fast sequence similarity analysis.

MMseqs2 is significantly faster than BLAST (1-10s vs 4-6 minutes) while
maintaining comparable sensitivity for homology detection.

Database Setup:
    cd /path/to/sequora/mmseqs_databases
    mmseqs databases UniProtKB/Swiss-Prot swissprot tmp --threads 4

Two Swiss-Prot databases coexist in mmseqs_databases/, deliberately:
  - `swissprot` (UniProt 2023_03): FROZEN. This is the CAFA cutoff benchmark's T0
    snapshot -- benchmark/01_cafa/cutoff_study/ explicitly pins MMSEQS_DB to this
    exact path, and CutoffGuard's temporal-safety argument for mmseqs_protein
    depends on it never changing. Never overwrite or rebuild it in place.
  - `swissprot_2026_03` (current release, refreshed 2026-09-29 via
    mmseqs_databases/build_swissprot_2026_03.sh): the DEFAULT for everything else.
    Better cnidarian/non-model-organism coverage than the 2023 snapshot.
Anything that needs the frozen snapshot must set MMSEQS_DB explicitly, as CAFA
already does; everything else gets the refreshed one automatically below.
"""
import subprocess
import tempfile
import os
import re
from pathlib import Path
from typing import Dict, Optional, List
from sequora_mcp.paths import MMSEQS_DB_DIR, find_binary
from .base import BioinformaticsTool, ToolResult


def get_mmseqs_bin_path() -> Optional[str]:
    """
    Get path to MMseqs2 binary.

    Checks in order:
    1. Environment variable MMSEQS_BIN
    2. The running Python environment's bin/, then PATH
    3. User home directory: ~/mmseqs/bin/mmseqs
    4. Sequora project directory: sequora/../mmseqs/bin/mmseqs

    Returns None if binary not found.
    """
    # Check environment variable
    if "MMSEQS_BIN" in os.environ:
        bin_path = os.environ["MMSEQS_BIN"]
        if os.path.exists(bin_path):
            return bin_path

    found = find_binary("mmseqs", prefer_env=True)
    if found:
        return found

    # Check user home directory
    home_bin = Path.home() / "mmseqs" / "bin" / "mmseqs"
    if home_bin.exists():
        return str(home_bin)

    # Check sequora parent directory (where we installed it)
    sequora_bin = Path(__file__).parent.parent.parent.parent / "mmseqs" / "bin" / "mmseqs"
    if sequora_bin.exists():
        return str(sequora_bin)

    return None


def get_mmseqs_db_dir() -> Path:
    """Directory holding all locally-built MMseqs2 databases."""
    return MMSEQS_DB_DIR


# Named databases callers may request by short name. Swiss-Prot is curated but
# thin on non-model lineages, which is exactly where Sequora's queries often land
# (marine invertebrates, environmental bacteria), so the broader sets below are
# built by mmseqs_databases/build_marine_bacterial_dbs.sh and selected by name.
DB_ALIASES = {
    "swissprot": "swissprot_2026_03",
    "swissprot_2023": "swissprot",          # frozen CAFA T0 snapshot
    "swissprot_2023_01": "swissprot_2023_01",  # strictly pre-2023-03-01 (experiments/28)
    "uniref50": "uniref50",                 # broad clustered UniProtKB
    "gtdb": "gtdb",                         # bacterial + archaeal proteomes
    "silva": "silva",                       # 16S/18S/23S rRNA (nucleotide)
}


def available_mmseqs_dbs() -> List[str]:
    """Short names of every database actually present on disk."""
    db_dir = get_mmseqs_db_dir()
    return [
        alias for alias, stem in DB_ALIASES.items()
        if (db_dir / stem).exists() or (db_dir / f"{stem}.dbtype").exists()
    ]


def get_mmseqs_db_path(database: Optional[str] = None) -> Optional[str]:
    """
    Resolve an MMseqs2 database to an on-disk path.

    With `database` given, resolves that short name (see DB_ALIASES) and returns
    None if it is not built yet -- callers can then fall back rather than
    silently searching a different database than they asked for.

    With `database` omitted, keeps the historical default-resolution order:
    1. Environment variable MMSEQS_DB (e.g. CAFA's cutoff study pins this to the
       frozen 2023_03 snapshot -- see module docstring)
    2. sequora/mmseqs_databases/swissprot_2026_03 (current UniProt release, default)
    3. sequora/mmseqs_databases/swissprot (2023_03 fallback, only if the refreshed
       snapshot is somehow missing)
    4. ~/.mmseqs/swissprot
    """
    db_dir = get_mmseqs_db_dir()

    if database:
        stem = DB_ALIASES.get(database.lower(), database)
        candidate = db_dir / stem
        if candidate.exists() or (db_dir / f"{stem}.dbtype").exists():
            return str(candidate)
        return None

    # Check environment variable
    if "MMSEQS_DB" in os.environ:
        db_path = os.environ["MMSEQS_DB"]
        if os.path.exists(db_path):
            return db_path

    # Check sequora project directory -- refreshed snapshot is the default
    current_db = db_dir / "swissprot_2026_03"
    if current_db.exists():
        return str(current_db)

    # Fall back to the older frozen snapshot only if the refresh is unavailable
    legacy_db = db_dir / "swissprot"
    if legacy_db.exists():
        return str(legacy_db)

    # Check home directory
    home_db = Path.home() / ".mmseqs" / "swissprot"
    if home_db.exists():
        return str(home_db)

    return None


class MMseqsProteinTool(BioinformaticsTool):
    """
    MMseqs2 protein search tool for fast sequence similarity search.

    Uses local MMseqs2 installation with Swiss-Prot database for rapid
    protein identification. ~100x faster than NCBI BLAST.
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "mmseqs_protein",
            "description": "FAST protein sequence search using MMseqs2 (1-10 seconds vs 4-6 minutes for BLAST). Searches a local Swiss-Prot database (current UniProt release by default). Returns top hits with accessions, descriptions, E-values, and identity percentages. Use this as the PRIMARY tool for protein homology searches - Swiss-Prot is manually curated but has sparse coverage for non-model organisms (e.g. cnidarians, other invertebrates). If this returns zero or only marginal hits, follow up with blast_protein (database='nr' for broadest coverage) and/or trembl_uniref_search before concluding no homology exists.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single letter amino acid codes)"
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of hits to return (default 10)",
                        "default": 10
                    },
                    "sensitivity": {
                        "type": "number",
                        "description": "Sensitivity level: higher is more sensitive but slower (1-7.5, default 5.7)",
                        "default": 5.7
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold for significance (default 0.001)",
                        "default": 0.001
                    },
                    "database": {
                        "type": "string",
                        "description": (
                            "Which local database to search. swissprot = curated "
                            "(default, fast, thin on non-model organisms); "
                            "uniref50 = broad clustered UniProtKB (best general "
                            "fallback for marine/invertebrate queries); "
                            "gtdb = bacterial/archaeal proteomes."
                        ),
                        "enum": ["swissprot", "swissprot_2023", "swissprot_2023_01", "uniref50", "gtdb"],
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        max_hits: int = 10,
        sensitivity: float = 5.7,
        evalue_threshold: float = 0.001,
        database: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute MMseqs2 protein search using local installation and database.

        Args:
            timeout: Hard wall-clock budget in seconds for the mmseqs
                subprocess. Defaults to max(120, threads*20); pass an explicit
                value for very large databases.
        """
        try:
            # Clean sequence
            sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

            if len(sequence) < 10:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Sequence too short (minimum 10 residues)"
                )

            # Check for binary
            mmseqs_bin = get_mmseqs_bin_path()
            if mmseqs_bin is None:
                return ToolResult(
                    success=False,
                    data=None,
                    error="MMseqs2 binary not found. Please install MMseqs2:\n"
                           "  wget https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz\n"
                           "  tar xzf mmseqs-linux-avx2.tar.gz\n"
                           "  export PATH=\"$PWD/mmseqs/bin:$PATH\"\n"
                           "Use BLAST as fallback."
                )

            # Check for database
            db_path = get_mmseqs_db_path(database)
            # Label reflects whichever db was actually resolved (env override, refreshed
            # default, or legacy fallback) -- previously hardcoded to "Swiss-Prot" even
            # when a different MMSEQS_DB was in effect, which silently mislabeled results.
            db_label = os.path.basename(db_path) if db_path else "Swiss-Prot"
            if db_path is None:
                if database:
                    built = available_mmseqs_dbs()
                    return ToolResult(
                        success=False,
                        data=None,
                        error=(
                            f"MMseqs2 database '{database}' is not built locally. "
                            f"Available now: {built or 'none'}. Build the broader "
                            f"sets with mmseqs_databases/build_marine_bacterial_dbs.sh, "
                            f"or search a database from the available list."
                        ),
                    )
                return ToolResult(
                    success=False,
                    data=None,
                    error="MMseqs2 database not found. Please set up database:\n"
                           f"  cd {MMSEQS_DB_DIR}\n"
                           "  mmseqs databases UniProtKB/Swiss-Prot swissprot tmp --threads 4\n"
                           "Use BLAST as fallback."
                )

            # Create temporary files
            with tempfile.TemporaryDirectory() as tmpdir:
                query_file = os.path.join(tmpdir, "query.fasta")
                result_file = os.path.join(tmpdir, "results.m8")
                tmp_folder = os.path.join(tmpdir, "tmp")
                os.makedirs(tmp_folder, exist_ok=True)

                # Write query sequence
                with open(query_file, 'w') as f:
                    f.write(f">query\n{sequence}\n")

                # Thread count: MMSEQS_THREADS (explicit) → SLURM_CPUS_PER_TASK (compute node)
                # → 2 (login-node fallback to avoid libgomp thread-creation failures when
                # many MCP subprocesses share a limited OS thread budget)
                _threads = int(
                    os.environ.get("MMSEQS_THREADS")
                    or os.environ.get("SLURM_CPUS_PER_TASK")
                    or 2
                )
                # Caller-supplied budget wins. Needed because database size now
                # varies by three orders of magnitude: Swiss-Prot answers in
                # under a second, while an unindexed GTDB (183GB) can run for
                # many minutes on a no-hit query. search_homologs sets a tier
                # budget so one slow database cannot stall a whole cascade.
                _timeout = timeout or max(120, _threads * 20)

                cmd = [
                    mmseqs_bin, "easy-search",
                    query_file,
                    db_path,
                    result_file,
                    tmp_folder,
                    "--format-mode", "4",  # BLAST-tab format
                    "--format-output", "query,target,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,theader",
                    "-s", str(sensitivity),
                    "-e", str(evalue_threshold),
                    "--max-seqs", str(max_hits * 2),  # Get extra to filter
                    "--threads", str(_threads),
                ]

                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=_timeout,
                )

                if result.returncode != 0:
                    return ToolResult(
                        success=False,
                        data=None,
                        error=f"MMseqs2 search failed: {result.stderr[:500]}"
                    )

                # Parse results
                hits = []
                seen_targets = set()

                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        for line_num, line in enumerate(f):
                            # Skip header line and comments
                            if line_num == 0 or line.startswith('#'):
                                continue

                            if line.strip():
                                parts = line.strip().split('\t')
                                if len(parts) >= 13:
                                    target = parts[1]

                                    # Skip duplicates (same target)
                                    if target in seen_targets:
                                        continue
                                    seen_targets.add(target)

                                    # Extract accession from target ID
                                    # Format: sp|P04637|P53_HUMAN or tr|...
                                    accession = target
                                    if '|' in target:
                                        parts_id = target.split('|')
                                        if len(parts_id) >= 2:
                                            accession = parts_id[1]

                                    # Parse header
                                    header = parts[12] if len(parts) > 12 else target
                                    title = header

                                    # Extract organism
                                    organism = self._extract_organism(header)

                                    evalue = float(parts[10])
                                    identity_pct = float(parts[2])
                                    bits = float(parts[11])
                                    alnlen = int(parts[3])
                                    qstart = int(parts[6])
                                    qend = int(parts[7])

                                    query_coverage = round((qend - qstart + 1) / len(sequence) * 100, 1)

                                    hits.append({
                                        "accession": accession,
                                        "title": title,
                                        "scientific_name": organism,
                                        "hsps": [{
                                            "evalue": evalue,
                                            "bit_score": bits,
                                            "identity_percent": identity_pct,
                                            "query_coverage": query_coverage,
                                            "alignment_length": alnlen
                                        }]
                                    })

                                    if len(hits) >= max_hits:
                                        break

                return ToolResult(
                    success=True,
                    data={
                        "query_length": len(sequence),
                        "program": "mmseqs2",
                        "database": db_label,
                        "num_hits": len(hits),
                        "hits": hits
                    },
                    metadata={"search_mode": "local", "sensitivity": sensitivity, "db_path": db_path}
                )

        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                data=None,
                error=f"MMseqs2 search timed out (>{_timeout}s). Try using BLAST for this sequence."
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"MMseqs2 execution failed: {str(e)}. Use BLAST as fallback."
            )

    def _extract_organism(self, header: str) -> str:
        """Extract organism name from FASTA header."""
        # Swiss-Prot format: sp|P04637|P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens OX=9606 GN=TP53 PE=1 SV=4
        match = re.search(r'OS=([^=]+?)(?:OX=|GN=|PE=|SV=|$)', header)
        if match:
            return match.group(1).strip()

        # TrEMBL format: tr|...
        match = re.search(r'OS=([^=]+?)(?:OX=|GN=|$)', header)
        if match:
            return match.group(1).strip()

        # Fallback: look for organism in square brackets
        match = re.search(r'\[([^\]]+)\]$', header)
        if match:
            return match.group(1).strip()

        return "Unknown"

    def mock_execute(
        self,
        sequence: str,
        max_hits: int = 10,
        sensitivity: float = 5.7,
        evalue_threshold: float = 0.001
    ) -> ToolResult:
        """Mock MMseqs2 execution for testing."""
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence),
                "program": "mmseqs2",
                "database": "Swiss-Prot",
                "num_hits": 1,
                "hits": [
                    {
                        "accession": "P04637",
                        "title": "sp|P04637|P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens OX=9606",
                        "scientific_name": "Homo sapiens",
                        "hsps": [
                            {
                                "evalue": 0.0,
                                "bit_score": 800.0,
                                "identity_percent": 99.0,
                                "query_coverage": 98.0,
                                "alignment_length": min(len(sequence), 400)
                            }
                        ]
                    }
                ]
            },
            metadata={"mock": True}
        )


class MMseqsNucleotideTool(BioinformaticsTool):
    """
    MMseqs2 nucleotide search tool.

    Translates DNA/RNA to protein and searches against protein databases
    for fast identification.
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "mmseqs_nucleotide",
            "description": "FAST nucleotide sequence search using MMseqs2 (translates to protein and searches, 1-10 seconds). Use this as the PRIMARY tool for nucleotide homology searches of coding sequences - only use BLAST nucleotide when you specifically need nucleotide-level alignment or for non-coding RNA.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA or RNA sequence (A, T/U, G, C characters)"
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum number of hits to return (default 10)",
                        "default": 10
                    },
                    "sensitivity": {
                        "type": "number",
                        "description": "Sensitivity level (1-7.5, default 5.7)",
                        "default": 5.7
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value threshold for significance (default 0.001)",
                        "default": 0.001
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        max_hits: int = 10,
        sensitivity: float = 5.7,
        evalue_threshold: float = 0.001,
        database: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute MMseqs2 nucleotide search via translation.

        Translates the sequence in all 6 frames and searches proteins.
        """
        from .translation_tools import TranslateDnaToProteinTool

        try:
            # Clean sequence
            sequence = re.sub(r'[^A-Za-z]', '', sequence.upper())

            if len(sequence) < 30:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Sequence too short (minimum 30 nucleotides)"
                )

            # Genuine 6-frame translation, which is what this tool has always
            # claimed to do.
            #
            # It previously called find_orfs and searched only the single
            # LONGEST complete ORF. That silently gives the wrong answer for any
            # partial CDS, because find_orfs requires an in-frame stop codon: a
            # 316 bp human HBB coding fragment (whose true frame 1 runs
            # MVHLTPEEKSAVTALWGKV..., i.e. beta-globin, with no in-frame stop)
            # yielded exactly one 40 aa spurious ORF in frame 2, and the search
            # ran against that garbage instead of beta-globin -- returning
            # confident unrelated hits rather than HBB. Caught 2026-10-04.
            #
            # Now: translate all six frames, split each on stop codons, keep
            # every segment >= 20 aa, and search them together in one MMseqs2
            # call (one call, not six -- MMseqs2 takes a multi-FASTA query).
            translator = TranslateDnaToProteinTool(use_mock=False)
            segments = []  # (frame, protein_segment)
            for frame in (1, 2, 3, -1, -2, -3):
                try:
                    aa = translator._translate_frame(sequence, frame)
                except Exception:
                    continue
                for piece in aa.replace("*", "\n").split("\n"):
                    if len(piece) >= 20:
                        segments.append((frame, piece))

            if not segments:
                return ToolResult(
                    success=False,
                    data=None,
                    error=(
                        "No translated segment of >=20 aa in any of the 6 frames. "
                        "Sequence may be non-coding -- try blast_nucleotide."
                    ),
                )

            # Longest segment per frame keeps the query set small while still
            # covering every frame.
            best_per_frame = {}
            for frame, piece in segments:
                if len(piece) > len(best_per_frame.get(frame, "")):
                    best_per_frame[frame] = piece

            protein_tool = MMseqsProteinTool(use_mock=False)
            all_hits = []
            frame_of_hit = {}
            for frame, piece in sorted(best_per_frame.items(),
                                       key=lambda kv: -len(kv[1])):
                res = protein_tool.execute(
                    sequence=piece,
                    max_hits=max_hits,
                    sensitivity=sensitivity,
                    evalue_threshold=evalue_threshold,
                    database=database,
                )
                if not res.success:
                    continue
                for hit in (res.data or {}).get("hits", []):
                    acc = hit.get("accession")
                    if acc in frame_of_hit:
                        continue
                    frame_of_hit[acc] = frame
                    hit["translation_frame"] = frame
                    all_hits.append(hit)

            if not all_hits:
                return ToolResult(
                    success=True,
                    data={
                        "query_length": len(sequence),
                        "query_type": "nucleotide",
                        "program": "mmseqs2",
                        "frames_searched": sorted(best_per_frame),
                        "num_hits": 0,
                        "hits": [],
                    },
                    metadata={"nucleotide_length": len(sequence),
                              "search_mode": "6frame"},
                )

            # Rank across frames by best E-value.
            def _ev(h):
                hsps = h.get("hsps") or [{}]
                return min((s.get("evalue", 1e9) or 1e9) for s in hsps)

            all_hits.sort(key=_ev)
            top = all_hits[:max_hits]

            return ToolResult(
                success=True,
                data={
                    "query_length": len(sequence),
                    "query_type": "nucleotide",
                    "program": "mmseqs2",
                    "database": os.path.basename(
                        get_mmseqs_db_path(database) or "swissprot"),
                    "frames_searched": sorted(best_per_frame),
                    "best_frame": top[0].get("translation_frame"),
                    "num_hits": len(top),
                    "hits": top,
                },
                metadata={"nucleotide_length": len(sequence),
                          "search_mode": "6frame"},
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"MMseqs2 nucleotide search failed: {type(e).__name__}: {e}"
            )

    def mock_execute(
        self,
        sequence: str,
        max_hits: int = 10,
        sensitivity: float = 5.7,
        evalue_threshold: float = 0.001
    ) -> ToolResult:
        """Mock MMseqs2 nucleotide execution."""
        return ToolResult(
            success=True,
            data={
                "query_length": len(sequence) // 3,
                "query_type": "nucleotide",
                "translation_frame": 1,
                "orf_length": len(sequence) // 3,
                "program": "mmseqs2",
                "database": "Swiss-Prot",
                "num_hits": 1,
                "hits": [
                    {
                        "accession": "P04637",
                        "title": "sp|P04637|P53_HUMAN Cellular tumor antigen p53 OS=Homo sapiens",
                        "scientific_name": "Homo sapiens",
                        "hsps": [
                            {
                                "evalue": 0.0,
                                "bit_score": 800.0,
                                "identity_percent": 98.5,
                                "query_coverage": 95.0,
                                "alignment_length": len(sequence) // 3
                            }
                        ]
                    }
                ]
            },
            metadata={"mock": True, "nucleotide_length": len(sequence)}
        )
