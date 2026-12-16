"""Frozen target-withheld training resources for retrospective CAFA inference.

This mode makes no historical-cutoff claim. It never falls back to a live
annotation service. The benchmark preparation step removes target accessions
and exact target-sequence duplicates before creating these resources.
"""
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from .go_snapshot import ROOTS


def resource_directory():
    value = os.environ.get("SEQUORA_CAFA_REFERENCE_DIR")
    return Path(value).resolve() if value else None


@lru_cache(maxsize=2)
def load_reference(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("protocol") != "cafa6_target_withheld_v1":
        raise ValueError("Unrecognized CAFA reference protocol")
    for filename, expected in manifest["files"].items():
        if Path(filename).name != filename:
            raise ValueError("Reference files must be local filenames")
        digest = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Reference checksum mismatch: {filename}")
    withheld = set(manifest["excluded_accessions"])
    labels = defaultdict(set)
    for row in csv.DictReader((directory / "annotations.tsv").open(), delimiter="\t"):
        if row["EntryID"] in withheld:
            raise ValueError("Held-out target found in reference annotations")
        labels[row["EntryID"]].add(row["term"])
    return manifest, dict(labels)


@lru_cache(maxsize=2)
def reference_ontology(directory):
    load_reference(directory)
    import networkx as nx
    import obonet
    source = obonet.read_obo(str(Path(directory) / "go-basic.obo"))
    graph = nx.DiGraph()
    graph.add_nodes_from(source.nodes(data=True))
    graph.graph["alt_id_map"] = {alias: term for term, node in source.nodes(data=True)
                                 for alias in node.get("alt_id", [])}
    graph.add_edges_from((u, v) for u, v, k in source.edges(keys=True) if k in {"is_a", "part_of"})
    return graph


def local_ontology():
    """Select the historical or retrospective local ontology explicitly."""
    cutoff = os.environ.get("SEQUORA_KNOWLEDGE_CUTOFF")
    if cutoff:
        if resource_directory():
            raise ValueError("Historical and retrospective CAFA modes cannot be combined")
        from .go_snapshot import load_ontology
        return load_ontology(cutoff)
    directory = resource_directory()
    if directory:
        return reference_ontology(str(directory))
    return None


def term_metadata(term, graph):
    term = graph.graph.get("alt_id_map", {}).get(term, term)
    if term not in graph or not graph.nodes[term].get("name"):
        raise ValueError(f"GO term absent from pinned ontology: {term}")
    node = graph.nodes[term]
    return {"go_id": term, "id": term, "name": node["name"],
            "definition": node.get("def", ""), "aspect": node.get("namespace", ""),
            "parents": sorted(graph.successors(term)), "source": "pinned_local_ontology"}


def reference_terms(accession, propagate=False):
    directory = str(resource_directory())
    manifest, labels = load_reference(directory)
    if accession in set(manifest["excluded_accessions"]):
        raise ValueError("Target accession withheld from all reference resources")
    direct = labels.get(accession, set()) - ROOTS
    graph = reference_ontology(directory)
    terms = set(direct)
    if propagate:
        import networkx as nx
        for term in direct:
            if term in graph:
                terms.update(nx.descendants(graph, term))
    terms -= ROOTS
    return {"uniprot_id": accession, "go_terms": sorted(terms),
            "annotations": [term_metadata(t, graph) for t in sorted(direct) if t in graph],
            "n_direct": len(direct), "n_total": len(terms),
            "source": "cafa6_target_withheld_training", "historical_cutoff": None,
            "reference_sha256": manifest["files"]["annotations.tsv"]}
