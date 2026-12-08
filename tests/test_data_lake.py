"""
Run the tools that read the data lake against it, on sequences with known answers.

Each test skips when its dataset has not been downloaded, so this file doubles as
a check that `sequora datalake download` built something the tools can use.
Tests marked `network` also call public web services.
"""
import gzip
import json
import os
import sys
from pathlib import Path

import pytest

from sequora import datalake

# Human p53 (UniProt P04637) and the 5' half of E. coli 16S rRNA.
P53 = ("MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSW"
       "PLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHER"
       "CSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSF"
       "EVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPG"
       "GSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD")
ECOLI_16S = ("AGAGTTTGATCATGGCTCAGATTGAACGCTGGCGGCAGGCCTAACACATGCAAGTCGAACGGTAACAGGAAGAAGCTTGCTTCTTTGCTGA"
             "CGAGTGGCGGACGGGTGAGTAATGTCTGGGAAACTGCCTGATGGAGGGGGATAACTACTGGAAACGGTAGCTAATACCGCATAACGTCGC"
             "AAGACCAAAGAGGGGGACCTTCGGGCCTCTTGCCATCGGATGTGCCCAGATGGGATTAGCTAGTAGGTGGGGTAACGGCTCACCTAGGCG"
             "ACGATCCCTAGCTGGTCTGAGAGGATGACCAGCCACACTGGAACTGAGACACGGTCCAGACTCCTACGGGAGGCAGCAGTGGGGAATATT"
             "GCACAATGGGCGCAAGCCTGATGCAGCCATGCCGCGTGTATGAAGAAGGCCTTCGGGTTGTAAAGTACTTTCAGCGGGGAGGAAGG")


def need(*keys):
    missing = [k for k in keys if datalake.status(k) not in ("present", "external")]
    if missing:
        pytest.skip(f"dataset not downloaded: {', '.join(missing)}")


def test_mmseqs_finds_p53_in_swissprot():
    need("swissprot")
    from sequora_mcp.tools.mmseqs_tools import MMseqsProteinTool
    r = MMseqsProteinTool().execute(sequence=P53, max_hits=3)
    assert r.success, r.error
    assert r.data["hits"][0]["accession"] == "P04637"


def test_local_blast_finds_p53_in_swissprot():
    need("blast_swissprot")
    from sequora_mcp.tools.blast_tools import BlastProteinTool
    r = BlastProteinTool().execute(sequence=P53, database="swissprot", max_hits=3)
    assert r.success, r.error
    assert r.metadata["execution"] == "local"
    assert "P04637" in json.dumps(r.data["hits"][0])


def test_hmmer_finds_the_p53_dna_binding_domain():
    need("pfam")
    from sequora_mcp.tools.hmmer_tools import HMMERTool
    r = HMMERTool().execute(sequence=P53)
    assert r.success, r.error
    assert "PF00870" in [h["target_id"] for h in r.data["hits"]]


def test_silva_identifies_e_coli():
    need("silva")
    from sequora_mcp.tools.species_identification_tools import FastSpeciesIdentificationTool
    r = FastSpeciesIdentificationTool().execute(sequence=ECOLI_16S)
    assert r.success, r.error
    assert "local" in r.data["database"]
    assert r.data["best_match"].startswith("Escherichia")


def test_gene_reference_resolves_tp53():
    need("gene_reference")
    from sequora_mcp.tools.gene_reference_tools import GeneReferenceTool
    r = GeneReferenceTool().execute(query="TP53")
    assert r.success, r.error
    assert r.data["matches"][0]["ncbi_gene_id"] == "7157"


def test_trrust_lists_tp53_targets():
    need("gene_reference")
    from sequora_mcp.tools.trrust_tools import TRRUSTTool
    r = TRRUSTTool().execute(tf="TP53")
    assert r.success, r.error
    assert r.data["n_interactions"] > 100


def test_gene_set_enrichment_finds_p53_signaling():
    need("gene_reference")
    from sequora_mcp.tools.gene_set_enrichment_tools import GeneSetEnrichmentTool
    genes = ["TP53", "MDM2", "CDKN1A", "BAX", "BBC3", "PMAIP1", "GADD45A", "SESN1"]
    r = GeneSetEnrichmentTool().execute(genes=genes)
    assert r.success, r.error
    assert "p53" in r.data["results"][0]["term"]


def test_go_ontology_propagates_to_ancestors():
    need("go")
    from sequora_mcp.tools.go_propagation import get_ontology
    # DNA-binding transcription factor activity sits under molecular_function.
    assert "GO:0003674" in get_ontology().get_ancestors("GO:0003700")


def test_human_genome_alignment_places_a_chr21_fragment(monkeypatch):
    need("hg38")
    from sequora_mcp import paths
    from sequora_mcp.tools.minimap2_tools import LocalHumanAlignmentTool
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    # 250 bp starting at chr21:30,000,001, read from the downloaded FASTA.
    seq, pos = "", 0
    with gzip.open(paths.DATA_DIR / "genomes" / "chr21.fa.gz", "rt") as fh:
        next(fh)
        for line in fh:
            line = line.strip()
            if pos + len(line) > 30_000_000:
                seq += line[max(0, 30_000_000 - pos):]
                if len(seq) >= 250:
                    break
            pos += len(line)
    r = LocalHumanAlignmentTool().execute(sequence=seq[:250].upper())
    assert r.success, r.error
    assert r.data["coordinate"] == "chr21:30000001-30000250"


def test_splice_model_weights_load_and_score():
    need("openspliceai_weights")
    pytest.importorskip("openspliceai")
    from sequora_mcp.tools.openspliceai_tools import OpenSpliceAITool
    r = OpenSpliceAITool().execute(sequence="ACGT" * 150, flanking_size=80)
    assert r.success, r.error
    assert 0 <= r.data["max_donor_score"] <= 1


@pytest.mark.network
def test_alphamissense_scores_a_known_pathogenic_variant():
    need("alphamissense")
    from sequora_mcp.tools.alphamissense_tools import AlphaMissenseTool
    r = AlphaMissenseTool().execute(protein_id="P04637", position=175, reference_aa="R", alternate_aa="H")
    assert r.success, r.error
    assert "local" in r.data["alphamissense_source"]
    assert r.data["alphamissense_score"] > 0.9


@pytest.mark.network
def test_uniprot_search():
    from sequora_mcp.tools.database_tools import SearchUniProtTool
    r = SearchUniProtTool().execute(query="TP53", organism="human")
    assert r.success, r.error
    assert "P04637" in json.dumps(r.data)
