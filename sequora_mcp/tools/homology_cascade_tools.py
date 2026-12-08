"""
Homology search cascade: one call that escalates until something is found.

Sequora has had the individual pieces (mmseqs_protein, blast_protein,
trembl_uniref_search) for a while, but using them well meant the agent had to
know the escalation order, notice that "0 hits" from curated Swiss-Prot is not
the same as "no homologs exist", and pay for each tier in the right order. In
practice it often stopped at the first tier and concluded a protein was novel.

This tool encodes the escalation once:

  tier 1  mmseqs2 / swissprot    local, ~1s      curated, thin on non-model taxa
  tier 2  mmseqs2 / uniref50     local, ~40s     broad; marine + invertebrate
  tier 3  blastp  / swissprot    local, ~15s     gapped alignment, more sensitive
                                                 than mmseqs at low identity
  tier 4  trembl  / EBI          remote, 90-270s unreviewed UniProtKB, broadest
  tier 5  blastp  / NCBI nr      remote, minutes last resort

  opt-in  mmseqs2 / gtdb         local, >900s    bacteria + archaea, include_gtdb=true

Measured on the 98-protein Acropora coral panel (2026-10-06): Swiss-Prot alone
finds a non-self homolog for 67/98, the local cascade for 97/98 -- 29 of the 30
rescues come from UniRef50 at 57-95% identity, one from local BLASTP, and GTDB
contributes 0 (it holds only prokaryotic proteomes). Order is by measured cost.

Escalation stops at the first tier returning a hit that clears `min_identity`
and `evalue_threshold`. Tiers whose database is not built, or whose binary is
missing, are skipped and reported rather than failing the call -- so this
degrades cleanly on a machine with only Swiss-Prot.

`tiers_attempted` in the result makes the search auditable: a caller can see
that "no homologs" means every tier was exhausted, not that one local database
happened to be empty, and can distinguish `skipped` and `timeout` from
`no_qualifying_hit`.
"""
import re
import time
from typing import Dict, List, Optional

from .base import BioinformaticsTool, ToolResult

# Nucleotide-vs-protein sniffing. A sequence that is >85% ACGTUN is treated as
# nucleotide; real proteins essentially never look like that (even Ala/Cys/Gly/Thr
# rich ones carry other residues), while a short DNA read always does.
_NT_CHARS = set("ACGTUN")


def _looks_nucleotide(seq: str) -> bool:
    if not seq:
        return False
    nt = sum(1 for c in seq if c in _NT_CHARS)
    return nt / len(seq) > 0.85


def _best_hit(hits: List[Dict]) -> Optional[Dict]:
    """Highest-identity hit, tolerating the differing hsp shapes across tools."""
    best, best_id = None, -1.0
    for h in hits or []:
        for hsp in h.get("hsps") or [{}]:
            ident = hsp.get("identity_percent")
            if ident is None:
                continue
            if ident > best_id:
                best_id, best = ident, h
    return best


def _qualifies(hits: List[Dict], min_identity: float, evalue_threshold: float) -> bool:
    for h in hits or []:
        for hsp in h.get("hsps") or []:
            ident = hsp.get("identity_percent")
            ev = hsp.get("evalue")
            if ident is None or ev is None:
                continue
            if ident >= min_identity and ev <= evalue_threshold:
                return True
    return False


class HomologyCascadeTool(BioinformaticsTool):
    """Escalating homology search across local then remote databases."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "search_homologs",
            "description": (
                "PRIMARY homology search. Runs an escalating cascade -- local "
                "MMseqs2 against Swiss-Prot, then UniRef50 (broad, good for "
                "marine/invertebrate queries), then local BLASTP, then remote "
                "TrEMBL (EBI) and finally NCBI nr -- "
                "stopping at the first database that yields a real hit. Use this "
                "instead of calling mmseqs_protein/blast_protein separately when "
                "the question is simply 'does this sequence have homologs, and "
                "what are they'. Returns the hits plus 'tiers_attempted', so a "
                "'no homologs found' answer is backed by an auditable record of "
                "every database searched. Set deep=true to keep escalating to the "
                "remote tiers (slow, minutes) when local databases come up empty."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": (
                            "Protein or nucleotide sequence. Nucleotide input is "
                            "detected automatically and translated before searching."
                        ),
                    },
                    "max_hits": {
                        "type": "integer",
                        "description": "Maximum hits to return (default 10)",
                        "default": 10,
                    },
                    "min_identity": {
                        "type": "number",
                        "description": (
                            "Identity %% a hit must reach to stop escalation "
                            "(default 25, roughly the homology twilight zone)"
                        ),
                        "default": 25.0,
                    },
                    "evalue_threshold": {
                        "type": "number",
                        "description": "E-value a hit must beat (default 1e-3)",
                        "default": 0.001,
                    },
                    "deep": {
                        "type": "boolean",
                        "description": (
                            "Continue into the remote tiers (TrEMBL, NCBI nr) when "
                            "local databases find nothing. Adds minutes. Default true."
                        ),
                        "default": True,
                    },
                    "include_gtdb": {
                        "type": "boolean",
                        "description": (
                            "Also search GTDB (bacterial/archaeal proteomes). Off by "
                            "default: it is 1.9TB, takes >900s per query on this "
                            "hardware, and cannot help a eukaryotic query. Turn on "
                            "only for a prokaryotic sequence where UniRef50 came up "
                            "empty and the wait is acceptable."
                        ),
                        "default": False,
                    },
                },
                "required": ["sequence"],
            },
        }

    def real_execute(
        self,
        sequence: str,
        max_hits: int = 10,
        min_identity: float = 25.0,
        evalue_threshold: float = 0.001,
        deep: bool = True,
        include_gtdb: bool = False,
        **kwargs,
    ) -> ToolResult:
        from .mmseqs_tools import MMseqsProteinTool, available_mmseqs_dbs
        from .blast_tools import BlastProteinTool, _local_db_path
        from .trembl_uniref_tools import TremblUnirefSearchTool

        seq = re.sub(r"[^A-Za-z]", "", (sequence or "").upper())
        if len(seq) < 10:
            return ToolResult(
                success=False, data=None,
                error="Sequence too short (minimum 10 residues)",
            )

        translated_from_nt = False
        if _looks_nucleotide(seq):
            # Translate all six frames and keep the longest stop-free segment,
            # rather than the longest *complete* ORF. find_orfs requires an
            # in-frame stop codon, so on a partial CDS (very common input) it
            # picks a short spurious ORF from the wrong frame -- a 316 bp human
            # HBB fragment yielded a 40 aa frame-2 segment instead of
            # beta-globin's frame 1, and the whole cascade then searched
            # garbage. Same bug class as the one fixed in MMseqsNucleotideTool.
            from .translation_tools import TranslateDnaToProteinTool
            translator = TranslateDnaToProteinTool()
            best = ""
            best_frame = None
            for frame in (1, 2, 3, -1, -2, -3):
                try:
                    aa = translator._translate_frame(seq, frame)
                except Exception:
                    continue
                for piece in aa.replace("*", "\n").split("\n"):
                    if len(piece) > len(best):
                        best, best_frame = piece, frame
            if len(best) < 20:
                return ToolResult(
                    success=False, data=None,
                    error=(
                        "Input looks like nucleotide but no translated segment "
                        ">=20 aa was found in any of the 6 frames, so there is "
                        "nothing to search as protein. Use blast_nucleotide for "
                        "non-coding sequence."
                    ),
                )
            seq = best
            translated_from_nt = True

        built = set(available_mmseqs_dbs())
        tiers_attempted: List[Dict] = []

        def record(name, db, status, n_hits, seconds, note=""):
            tiers_attempted.append({
                "tier": name, "database": db, "status": status,
                "num_hits": n_hits, "seconds": round(seconds, 1),
                **({"note": note} if note else {}),
            })

        # ---- local MMseqs2 tiers, cheapest first ------------------------------
        #
        # Per-tier wall-clock budgets, because the local databases differ in size
        # by three orders of magnitude. Swiss-Prot (210MB) answers in under a
        # second; UniRef50 is 12GB and indexed; GTDB is 183GB and its
        # `mmseqs createindex` did not complete, so it is searchable but slow,
        # and a no-hit query against it ran past 10 minutes in testing and stalled
        # the whole cascade. Budgets keep a cascade responsive and are recorded as
        # a `timeout` tier status so a caller can tell "searched, found nothing"
        # apart from "gave up early".
        tier_budget = {"swissprot": 60, "uniref50": 180, "gtdb": 240}

        mmseqs = MMseqsProteinTool()

        def _mmseqs_tier(db):
            """Run one MMseqs2 tier. Returns hits if it qualifies, else None."""
            if db not in built:
                record(f"mmseqs2/{db}", db, "skipped", 0, 0.0, "database not built")
                return None
            t0 = time.time()
            res = mmseqs.execute(
                sequence=seq, max_hits=max_hits,
                evalue_threshold=evalue_threshold, database=db,
                timeout=tier_budget.get(db),
            )
            if not res.success:
                err = (res.error or "")
                status = "timeout" if "timed out" in err.lower() else "error"
                record(f"mmseqs2/{db}", db, status, 0, time.time() - t0, err[:200])
                return None
            hits = (res.data or {}).get("hits", [])
            if _qualifies(hits, min_identity, evalue_threshold):
                record(f"mmseqs2/{db}", db, "hit", len(hits), time.time() - t0)
                return hits
            record(f"mmseqs2/{db}", db, "no_qualifying_hit", len(hits),
                   time.time() - t0)
            return None

        def _blastp_tier():
            """Local gapped BLASTP -- more sensitive than MMseqs2 at low identity."""
            if not _local_db_path("swissprot"):
                record("blastp/swissprot", "swissprot", "skipped", 0, 0.0,
                       "local BLAST database not built")
                return None
            t0 = time.time()
            res = BlastProteinTool().execute(
                sequence=seq, database="swissprot", max_hits=max_hits,
                evalue_threshold=evalue_threshold,
            )
            if not res.success:
                record("blastp/swissprot", "swissprot", "error", 0,
                       time.time() - t0, (res.error or "")[:200])
                return None
            hits = (res.data or {}).get("hits", [])
            if _qualifies(hits, min_identity, evalue_threshold):
                record("blastp/swissprot", "swissprot", "hit", len(hits),
                       time.time() - t0)
                return hits
            record("blastp/swissprot", "swissprot", "no_qualifying_hit",
                   len(hits), time.time() - t0)
            return None

        # Order is by expected cost, with GTDB demoted below local BLASTP.
        #
        # GTDB was originally tier 3, ahead of BLASTP, which was wrong on two
        # counts: it is 183GB and the slowest local tier by an order of magnitude
        # (240s budget vs BLASTP's ~15s), and it contains only bacterial and
        # archaeal proteomes, so for a eukaryotic query it is both the most
        # expensive tier and the least likely to help. Running it before a fast,
        # more-sensitive BLASTP meant every unmatched eukaryotic protein paid the
        # full GTDB cost first: validating on the 98-protein Acropora coral panel,
        # the cascade stalled at ~290s per unmatched protein and would have taken
        # 7+ hours for the set. UniRef50 (tier 2) already covers prokaryotes via
        # clustered UniProtKB, so demoting GTDB costs little recall and makes the
        # common case far cheaper.
        local_tiers = [
            (lambda: _mmseqs_tier("swissprot"), "mmseqs2/swissprot"),
            (lambda: _mmseqs_tier("uniref50"), "mmseqs2/uniref50"),
            (_blastp_tier, "blastp/swissprot"),
        ]

        # GTDB is OPT-IN, not a default tier, on measured grounds rather than
        # preference. Its index is built and accepted by mmseqs (job 46740781;
        # the earlier "split was set to 4 but at least 11 are required" refusal
        # is gone), but the correctly-sized layout is 47 splits of ~39GB, so one
        # query streams ~1.8TB off Lustre: an uncontended search with a 900s
        # budget still returned nothing (2026-10-06). It is also prokaryote-only,
        # and answered 0 of 98 on the Acropora coral panel. Left on by default it
        # charges every unmatched query ~240s for a tier that cannot finish and,
        # for any eukaryotic query, could not have helped anyway. UniRef50
        # already covers prokaryotes via clustered UniProtKB.
        if include_gtdb:
            local_tiers.append((lambda: _mmseqs_tier("gtdb"), "mmseqs2/gtdb"))

        for run_tier, name in local_tiers:
            hits = run_tier()
            if hits:
                return self._done(seq, hits, name, tiers_attempted,
                                  translated_from_nt, max_hits)

        # Recorded after the loop so tiers_attempted reads in execution order.
        if not include_gtdb:
            record("mmseqs2/gtdb", "gtdb", "skipped", 0, 0.0,
                   "not searched by default: 1.9TB, >900s per query, and "
                   "prokaryote-only. Pass include_gtdb=true for a bacterial or "
                   "archaeal query where that cost is worth paying.")

        if not deep:
            return self._done(seq, [], None, tiers_attempted, translated_from_nt,
                              max_hits,
                              note="Local tiers exhausted; deep=false so remote "
                                   "TrEMBL/nr tiers were not attempted.")

        # ---- remote tiers ----------------------------------------------------
        t0 = time.time()
        res = TremblUnirefSearchTool().execute(
            sequence=seq, database="uniprotkb_trembl", max_hits=max_hits,
            evalue_threshold=evalue_threshold,
        )
        if res.success:
            hits = (res.data or {}).get("hits", [])
            if _qualifies(hits, min_identity, evalue_threshold):
                record("trembl/ebi", "uniprotkb_trembl", "hit", len(hits),
                       time.time() - t0)
                return self._done(seq, hits, "trembl/ebi", tiers_attempted,
                                  translated_from_nt, max_hits)
            record("trembl/ebi", "uniprotkb_trembl", "no_qualifying_hit",
                   len(hits), time.time() - t0)
        else:
            record("trembl/ebi", "uniprotkb_trembl", "error", 0,
                   time.time() - t0, (res.error or "")[:200])

        t0 = time.time()
        res = BlastProteinTool().execute(
            sequence=seq, database="nr", max_hits=max_hits,
            evalue_threshold=evalue_threshold,
        )
        if res.success:
            hits = (res.data or {}).get("hits", [])
            if _qualifies(hits, min_identity, evalue_threshold):
                record("blastp/nr", "nr", "hit", len(hits), time.time() - t0)
                return self._done(seq, hits, "blastp/nr", tiers_attempted,
                                  translated_from_nt, max_hits)
            record("blastp/nr", "nr", "no_qualifying_hit", len(hits),
                   time.time() - t0)
        else:
            record("blastp/nr", "nr", "error", 0, time.time() - t0,
                   (res.error or "")[:200])

        return self._done(seq, [], None, tiers_attempted, translated_from_nt,
                          max_hits)

    def _done(self, seq, hits, source, tiers, translated, max_hits, note=""):
        best = _best_hit(hits)
        data = {
            "query_length": len(seq),
            "found_homologs": bool(hits),
            "resolved_by": source,
            "num_hits": len(hits or []),
            "hits": (hits or [])[:max_hits],
            "best_hit": {
                "accession": best.get("accession"),
                "title": best.get("title"),
                "scientific_name": best.get("scientific_name"),
                "identity_percent": (best.get("hsps") or [{}])[0].get("identity_percent"),
                "evalue": (best.get("hsps") or [{}])[0].get("evalue"),
            } if best else None,
            "tiers_attempted": tiers,
            "translated_from_nucleotide": translated,
        }
        if note:
            data["note"] = note
        if not hits:
            data["interpretation"] = (
                "No qualifying homolog in any searched database. Check "
                "tiers_attempted: tiers marked 'skipped' were not searched, so "
                "this is only evidence of novelty for the databases actually used."
            )
        return ToolResult(
            success=True, data=data,
            metadata={"tool": "search_homologs", "tiers_run": len(tiers)},
        )
