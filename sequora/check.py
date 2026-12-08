"""
Which of Sequora's tools can run on this machine, and what the others are missing.

A static check: it inspects PATH, the data lake, API keys and Python packages,
and never calls a tool, so it is fast, free and works offline. A tool is

    ready        everything it needs is here
    degraded     it runs, but slower or with less (a remote fallback, a rate limit)
    unavailable  something it cannot run without is missing
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from sequora_mcp import paths

from . import datalake

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


# Settings read from the environment or ~/.keys/<file>. Only the Anthropic key is
# needed to run the agent; each of the others enables or speeds up a few tools.
KEYS = {
    "ANTHROPIC_API_KEY": {"file": "anthropic.key", "url": "https://console.anthropic.com/settings/keys"},
    "NCBI_API_KEY": {"file": "ncbi.key", "url": "https://account.ncbi.nlm.nih.gov/settings/"},
    "OMIM_API_KEY": {"file": "omim.key", "url": "https://omim.org/api"},
    "BIOGRID_API_KEY": {"file": "biogrid.key", "url": "https://webservice.thebiogrid.org/"},
    "EBI_CONTACT_EMAIL": {"file": None, "url": "your own email address"},
}

# Which pixi environment provides a program or package, for the fix hint.
PROVIDED_BY = {
    "mmseqs": "standard", "blastp": "standard", "blastn": "standard", "hmmscan": "standard",
    "pysam": "standard", "matplotlib": "standard", "seaborn": "standard", "markdown": "standard",
    "xhtml2pdf": "standard",
    "minimap2": "full", "prodigal": "full", "augustus": "full", "tRNAscan-SE": "full",
    "barrnap": "full", "busco": "full", "liftoff": "full", "agat_convert_sp_gff2gtf.pl": "full",
    "gffutils": "full", "pyfaidx": "full", "torch": "full", "openspliceai": "full",
}

# Requirements per tool. `bin`, `data`, `py` and `keys` are needed to run at all;
# `soft_data` and `soft_keys` only improve the tool. Tools not listed call public
# web APIs and need nothing installed.
TOOLS: Dict[str, dict] = {
    # sequence-search
    "search_homologs": {"bin": ["mmseqs"], "data": ["swissprot"],
                        "soft_data": ["uniref50", "blast_swissprot"], "soft_keys": ["EBI_CONTACT_EMAIL"],
                        "note": "Escalates Swiss-Prot -> UniRef50 -> BLAST -> TrEMBL (EBI) -> NCBI nr; "
                                "each missing tier is skipped."},
    "mmseqs_protein": {"bin": ["mmseqs"], "data": ["swissprot"]},
    "mmseqs_nucleotide": {"bin": ["mmseqs"], "data": ["swissprot"]},
    "blast_protein": {"bin": ["blastp"], "soft_data": ["blast_swissprot"]},
    "blast_nucleotide": {"bin": ["blastn"]},
    "blast_species_id": {"bin": ["blastn"]},
    "identify_species": {"bin": ["blastn"], "soft_data": ["silva"]},
    "identify_species_local": {"bin": ["minimap2"], "soft_data": ["model_genomes", "hg38"]},
    "align_to_human_genome": {"bin": ["minimap2"], "data": ["hg38"]},
    "align_to_genome": {"soft_data": ["model_genomes", "hg38"],
                        "note": "Without a local index it aligns with NCBI BLAST instead."},
    "trembl_uniref_search": {"keys": ["EBI_CONTACT_EMAIL"]},
    # genome-annotation
    "prodigal_gene_prediction": {"bin": ["prodigal"]},
    "augustus_gene_prediction": {"bin": ["augustus"]},
    "td2_gene_prediction": {"bin": ["TD2.LongOrfs", "TD2.Predict"]},
    "trnascan_se": {"bin": ["tRNAscan-SE"]},
    "barrnap_rrna": {"bin": ["barrnap"]},
    "busco_analysis": {"bin": ["busco"], "note": "Downloads BUSCO lineages on first use."},
    "manipulate_gff": {"bin": ["agat_convert_sp_gff2gtf.pl"]},
    "lifton_liftover": {"bin": ["liftoff", "minimap2"]},
    "validate_gene_models": {"py": ["gffutils", "pyfaidx"]},
    "lookup_gene": {"data": ["gene_reference"]},
    # protein-analysis
    "hmmer_domain_search": {"bin": ["hmmscan"], "soft_data": ["pfam"],
                            "note": "Without local Pfam it searches EBI's HMMER service."},
    "search_go_annotations": {"data": ["go"]},
    "search_interpro_domains": {"soft_keys": ["EBI_CONTACT_EMAIL"]},
    "predict_missense_pathogenicity": {"py": ["pysam"], "soft_data": ["alphamissense"],
                                       "note": "Without the local table it asks Ensembl VEP."},
    "openfold_structure": {"py": ["torch", "openfold"],
                           "note": "Needs a manual OpenFold install and AlphaFold2 weights (README)."},
    # variant-regulation
    "predict_genomic_tracks": {"py": ["torch", "alphagenome_pytorch"],
                               "note": "Needs alphagenome-pytorch and its weights (README)."},
    "predict_splice_effects": {"py": ["torch", "openspliceai"], "data": ["openspliceai_weights"]},
    "query_trrust": {"data": ["gene_reference"]},
    "query_clinvar": {"soft_keys": ["NCBI_API_KEY"]},
    # pathways-disease
    "query_omim_diseases": {"keys": ["OMIM_API_KEY"]},
    "query_biogrid_interactions": {"keys": ["BIOGRID_API_KEY"]},
    "gene_set_enrichment": {"data": ["gene_reference"]},
    # literature-utilities
    "search_pubmed": {"soft_keys": ["NCBI_API_KEY"]},
    "search_pmc": {"soft_keys": ["NCBI_API_KEY"]},
    "search_variant_literature": {"soft_keys": ["NCBI_API_KEY"]},
    "create_plot": {"py": ["matplotlib"]},
    "create_sequence_logo": {"py": ["matplotlib"]},
    "create_go_enrichment_plot": {"py": ["matplotlib"]},
    "create_phylogenetic_tree": {"py": ["matplotlib"]},
    "create_expression_heatmap": {"py": ["matplotlib", "seaborn"]},
    "generate_report": {"py": ["markdown", "xhtml2pdf"]},
}


def have_key(name: str) -> bool:
    if os.environ.get(name, "").strip():
        return True
    f = KEYS[name]["file"]
    return bool(f) and (Path.home() / ".keys" / f).is_file()


def have_data(key: str) -> bool:
    return datalake.status(key) in ("present", "external")


def have_py(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def live_tools() -> Dict[str, str]:
    """{tool: server} as the agent sees them."""
    from sequora.agent import get_allowed_tools
    out = {}
    for name in get_allowed_tools():
        parts = name.split("__")
        if len(parts) == 3:
            out[parts[2]] = parts[1]
    return out


def evaluate(tool: str, server: str) -> dict:
    req = TOOLS.get(tool, {})
    hard = ([f"program {b}" for b in req.get("bin", []) if not paths.find_binary(b)]
            + [f"package {p}" for p in req.get("py", []) if not have_py(p)]
            + [f"data {d}" for d in req.get("data", []) if not have_data(d)]
            + [f"setting {k}" for k in req.get("keys", []) if not have_key(k)])
    soft = ([f"data {d}" for d in req.get("soft_data", []) if not have_data(d)]
            + [f"setting {k}" for k in req.get("soft_keys", []) if not have_key(k)])
    state = "unavailable" if hard else "degraded" if soft else "ready"
    return {"tool": tool, "server": server, "status": state, "missing": hard + soft,
            "note": req.get("note")}


def hint(missing: List[str]) -> str:
    out = []
    for m in missing:
        kind, name = m.split(" ", 1)
        if kind == "data":
            out.append(f"{name} (sequora datalake download --only {name})")
        elif kind == "setting":
            out.append(f"{name} ({KEYS[name]['url']})")
        else:
            env = PROVIDED_BY.get(name)
            out.append(f"{name}" + (f" ({env} environment)" if env else ""))
    return ", ".join(out)


def report(show_all: bool = False, server: str = None, as_json: bool = False) -> int:
    results = [evaluate(t, s) for t, s in sorted(live_tools().items(), key=lambda x: (x[1], x[0]))]
    if server:
        results = [r for r in results if r["server"] == server]
    if as_json:
        print(json.dumps({"anthropic_key": have_key("ANTHROPIC_API_KEY"), "tools": results}, indent=2))
        return 0

    groups = {s: [r for r in results if r["status"] == s] for s in ("ready", "degraded", "unavailable")}
    print(_c("1", "Sequora tool status") + f"   {_c('32', str(len(groups['ready'])) + ' ready')}  "
          f"{_c('33', str(len(groups['degraded'])) + ' degraded')}  "
          f"{_c('31', str(len(groups['unavailable'])) + ' unavailable')}   (of {len(results)})")
    print(f"python {sys.executable}\n")
    if not have_key("ANTHROPIC_API_KEY"):
        print(_c("31", "ANTHROPIC_API_KEY is not set: the agent cannot run. See README, step 3.\n"))

    for state, code in (("unavailable", "31"), ("degraded", "33")):
        if groups[state]:
            print(_c(code, state.upper()))
            for r in groups[state]:
                server = _c("2", f"{r['server']:22s}")
                print(f"  {r['tool']:32s} {server}  missing {hint(r['missing'])}")
                if r["note"]:
                    print(_c("2", f"  {'':32s} {r['note']}"))
            print()
    if show_all:
        print(_c("32", "READY"))
        for r in groups["ready"]:
            print(f"  {r['tool']:32s} {_c('2', r['server'])}")
    else:
        print(_c("2", "sequora check --all also lists the ready tools."))
    return 0
