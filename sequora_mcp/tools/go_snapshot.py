"""Validated, cached GO resources for historical inference.

A filename is not provenance. Each resource requires a sibling
``<filename>.manifest.json`` with schema_version=1, kind, source_url,
release_date (ISO), and sha256. The release, header and row dates are checked
independently. This validates declared provenance; it cannot authenticate a
fraudulent declaration. Keep upstream download receipts alongside manifests.
"""
from collections import Counter, defaultdict
from datetime import date, datetime
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re

EXPERIMENTAL_CODES = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP",
                              "HTP", "HDA", "HMP", "HGI", "HEP", "TAS", "IC"})
INPUT_CODES = EXPERIMENTAL_CODES | {"IBA", "IBD", "IKR", "IRD", "ISS", "ISO",
                                   "ISA", "ISM", "IGC", "RCA", "NAS", "IEA"}
ROOTS = frozenset({"GO:0008150", "GO:0003674", "GO:0005575"})


class SnapshotError(ValueError):
    """A resource cannot substantiate the requested historical cutoff."""


def snapshot_path(cutoff):
    if os.environ.get("SEQUORA_GO_SNAPSHOT"):
        return Path(os.environ["SEQUORA_GO_SNAPSHOT"])
    directory = Path(os.environ.get("SEQUORA_SNAPSHOT_DIR", str(
        Path(__file__).resolve().parents[2] / "benchmark/01_cafa/cutoff_study/data/snapshots")))
    return directory / f"goa_{cutoff[:7].replace('-', '')}.gaf"


def _signature(path):
    try:
        stat = path.stat()
        return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError as exc:
        raise SnapshotError(f"Required historical resource missing: {path}") from exc


def _manifest(path, kind, cutoff):
    try:
        data = json.loads(Path(str(path) + ".manifest.json").read_text())
        if data["schema_version"] != 1 or data["kind"] != kind:
            raise ValueError("wrong manifest schema or resource kind")
        if date.fromisoformat(data["release_date"]) > date.fromisoformat(cutoff):
            raise ValueError("resource release is later than cutoff")
        if not data["source_url"].startswith("https://"):
            raise ValueError("upstream HTTPS source URL required")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != data["sha256"]:
            raise ValueError("resource SHA256 does not match manifest")
        return data
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SnapshotError(f"Invalid provenance for {path}: {exc}") from exc


def load_snapshot(cutoff, path=None):
    """Validate once per file revision; index all accessions in a single pass."""
    date.fromisoformat(cutoff)
    path = (Path(path) if path is not None else snapshot_path(cutoff)).resolve()
    manifest = Path(str(path) + ".manifest.json")
    return _load_snapshot(str(path), cutoff, _signature(path), _signature(manifest))


@lru_cache(maxsize=2)
def _load_snapshot(filename, cutoff, file_signature, manifest_signature):
    path = Path(filename)
    manifest = _manifest(path, "historical_goa", cutoff)
    ceiling = date.fromisoformat(cutoff)
    entries = defaultdict(set)
    counts = Counter()
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            if line.startswith("!"):
                if "date-generated:" in line or "go-version:" in line:
                    for value in re.findall(r"\d{4}-\d{2}-\d{2}", line):
                        if date.fromisoformat(value) > ceiling:
                            raise SnapshotError(f"Post-cutoff GAF header at line {number}")
                continue
            if not line.strip():
                continue
            c = line.rstrip("\r\n").split("\t")
            if len(c) != 17 or not c[2] or not re.fullmatch(r"taxon:\d+(\|taxon:\d+)?", c[12]):
                raise SnapshotError(f"Malformed or synthetic GAF record at line {number}")
            if not re.fullmatch(r"GO:\d{7}", c[4]) or c[8] not in "PFC" or len(c[8]) != 1:
                raise SnapshotError(f"Invalid GO ID/aspect at line {number}")
            try:
                annotated = datetime.strptime(c[13], "%Y%m%d").date()
            except ValueError as exc:
                raise SnapshotError(f"Invalid annotation date at line {number}") from exc
            counts["records"] += 1
            if "NOT" in c[3].split("|"):
                counts["excluded_NOT"] += 1
            elif annotated > ceiling:
                counts["excluded_post_cutoff"] += 1
            elif c[6] in INPUT_CODES:
                entries[c[1]].add((c[4], c[8], c[6]))
            elif c[6] != "ND":
                raise SnapshotError(f"Unknown evidence code at line {number}: {c[6]}")
    if not counts["records"]:
        raise SnapshotError("Empty GAF snapshot")
    return dict(entries), {**manifest, "validation_counts": dict(counts)}


def snapshot_terms(accession, cutoff, propagate=False):
    entries, provenance = load_snapshot(cutoff)
    policy = os.environ.get("SEQUORA_GO_EVIDENCE_POLICY", "all")
    if policy not in {"all", "experimental"}:
        raise SnapshotError("SEQUORA_GO_EVIDENCE_POLICY must be all or experimental")
    codes = INPUT_CODES if policy == "all" else EXPERIMENTAL_CODES
    records = sorted(r for r in entries.get(accession, ()) if r[2] in codes)
    direct = {r[0] for r in records}
    terms = set(direct)
    if propagate:
        graph = load_ontology(cutoff)
        import networkx as nx
        for term in direct:
            if term in graph:
                terms.update(nx.descendants(graph, term))
    terms -= ROOTS
    return {"uniprot_id": accession, "go_terms": sorted(terms), "n_direct": len(direct - ROOTS),
            "n_total": len(terms), "source": "goa_snapshot", "cutoff": cutoff,
            "evidence_policy": policy, "annotations": [
                {"go_id": term, "aspect": aspect, "evidence": code} for term, aspect, code in records],
            "provenance": provenance}


def load_ontology(cutoff):
    filename = os.environ.get("SEQUORA_GO_ONTOLOGY")
    if not filename:
        raise SnapshotError("SEQUORA_GO_ONTOLOGY must name a dated local ontology for historical GO metadata/propagation")
    path = Path(filename).resolve()
    return _load_ontology(str(path), cutoff, _signature(path), _signature(Path(str(path) + ".manifest.json")))


@lru_cache(maxsize=2)
def _load_ontology(filename, cutoff, file_signature, manifest_signature):
    _manifest(Path(filename), "historical_go_ontology", cutoff)
    import networkx as nx
    import obonet
    source = obonet.read_obo(filename)
    graph = nx.DiGraph()
    graph.add_nodes_from(source.nodes(data=True))
    graph.graph["alt_id_map"] = {alias: term for term, node in source.nodes(data=True)
                                 for alias in node.get("alt_id", [])}
    graph.add_edges_from((u, v) for u, v, relation in source.edges(keys=True)
                         if relation in {"is_a", "part_of"})
    return graph
