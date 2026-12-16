"""
The Sequora data lake: the reference databases and model weights its tools read.

Everything is public and is fetched from the original source, then built locally
(MMseqs2 and BLAST databases, HMMER and tabix indexes, minimap2 genome indexes).
Files land where the tools look for them, which is resolved by sequora_mcp.paths:
``data/`` and ``mmseqs_databases/`` inside the checkout unless ``data_dir`` and
``mmseqs_db_dir`` are set in sequora_site.toml or as SEQUORA_DATA_DIR and
SEQUORA_MMSEQS_DB_DIR.

Each finished dataset writes a record to ``<data_dir>/.datalake/<key>.json`` with
the date, sources and release. A dataset whose files exist but has no record was
built some other way and is left alone unless ``--force`` is given.
"""
from __future__ import annotations

import gzip
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

from sequora_mcp import paths

TIERS = ("required", "recommended", "optional", "on-request")

UNIPROT = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete"
PFAM = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release"
GENCODE = "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human"
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath"
OPENSPLICEAI = "https://raw.githubusercontent.com/Kuanhao-Chao/OpenSpliceAI/main/models/openspliceai-mane"

# GENCODE releases from 2013 to 2024, so retired clone-based gene names still resolve.
GENCODE_RELEASES = (19, 24, 27, 32, 38, 44, 47)
MSIGDB_GO_BP = {
    "c5.go.bp.v2023.1.Hs.symbols.gmt": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.1.Hs/",
    "c5.go.bp.v2025.1.Hs.symbols.gmt": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/",
    "c5.go.bp.v7.5.1.symbols.gmt": "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/7.5.1/",
}
HG38_CHROMOSOMES = [f"chr{c}" for c in [*range(1, 23), "X", "Y", "M"]]
# Must match SPECIES_REFS in sequora_mcp/tools/minimap2_tools.py (hg38 is its own dataset).
MODEL_GENOMES = ("sacCer3", "ce11", "dm6", "xenTro10", "danRer11", "galGal6", "rn7", "mm39", "bosTau9")
SPLICE_FLANKS = (80, 400, 2000, 10000)

USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def data_dir() -> Path:
    return paths.DATA_DIR


def mmseqs_dir() -> Path:
    return paths.MMSEQS_DB_DIR


def record_dir() -> Path:
    return data_dir() / ".datalake"


@dataclass
class Context:
    threads: int = max(1, min(os.cpu_count() or 4, 16))
    dry_run: bool = False
    force: bool = False


# ------------------------------------------------------------------- helpers
def _say(msg: str) -> None:
    print(f"    {msg}", flush=True)


def run(cmd: List[str], ctx: Context, **kw) -> None:
    _say(_c("2", "$ " + " ".join(str(c) for c in cmd)))
    if not ctx.dry_run:
        subprocess.run([str(c) for c in cmd], check=True, **kw)


def download(url: str, dest: Path, ctx: Context, attempts: int = 8) -> Path:
    """Fetch ``url`` to ``dest``, resuming a partial ``.part`` file and retrying.

    EBI's and UniProt's servers drop connections often enough that a long
    download rarely finishes in one go. A dropped connection that still made
    progress resumes straight away; ``attempts`` counts only tries that got no
    further, with a growing pause between them (about ten minutes in all). After
    that, running the command again resumes from the partial file.
    """
    if dest.exists() and not ctx.force:
        return dest
    _say(f"download {url}")
    if ctx.dry_run:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    failures = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "sequora-datalake"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if have and resp.status != 206:
                    have = 0  # the server ignored the range; start over
                length = resp.headers.get("Content-Length")
                total = int(length) + have if length else None
                done, last = have, time.time()
                with open(part, "ab" if have else "wb") as fh:
                    while chunk := resp.read(1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 10:
                            pct = f" ({100 * done / total:.0f}%)" if total else ""
                            _say(f"  {done / 1e6:,.0f} MB{pct}")
                            last = time.time()
            if total is not None and part.stat().st_size != total:
                raise ConnectionError(f"got {part.stat().st_size:,} of {total:,} bytes")
            part.replace(dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 416:  # range past the end: the partial file is bad
                part.unlink(missing_ok=True)
            elif exc.code in (401, 403, 404, 410):
                raise RuntimeError(f"{url}: HTTP {exc.code}") from exc
            error = f"HTTP {exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError,
                TimeoutError, OSError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if part.exists() and part.stat().st_size > have:
            failures = 0
            _say(_c("33", f"  connection lost ({error}); resuming"))
            time.sleep(5)
            continue
        failures += 1
        if failures >= attempts:
            raise RuntimeError(f"could not download {url} ({error}); run the command again to resume")
        wait = min(120, 15 * failures)
        _say(_c("33", f"  attempt {failures}/{attempts} failed ({error}); retrying in {wait}s"))
        time.sleep(wait)


def gunzip(src: Path, dest: Path, ctx: Context) -> Path:
    _say(f"decompress {src.name}")
    if not ctx.dry_run:
        tmp = dest.with_name(dest.name + ".part")
        with gzip.open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 22)
        tmp.replace(dest)
    return dest


def remove(ctx: Context, *files: Path) -> None:
    if ctx.dry_run:
        return
    for f in files:
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            f.unlink(missing_ok=True)


def _first_line(url: str, pattern: str) -> Optional[str]:
    """First match of ``pattern`` in a small text file at ``url``; None if unreachable."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                raw = resp.read(1 << 16)
            text = gzip.decompress(raw).decode() if url.endswith(".gz") else raw.decode()
            m = re.search(pattern, text, re.M)
            return m.group(1).strip() if m else None
        except Exception:
            time.sleep(5 * (attempt + 1))
    return None


def uniprot_release(ctx: Context) -> Optional[str]:
    if ctx.dry_run:
        return None
    return _first_line(f"{UNIPROT}/reldate.txt", r"Release (\S+)")


# ----------------------------------------------------------------- builders
# Each builder fetches and builds one dataset in place and returns what to record.

def _mmseqs_databases(name: str, remote: str, ctx: Context, index: bool) -> None:
    """`mmseqs databases` downloads, converts and records the release itself."""
    out = mmseqs_dir()
    tmp = out / f"tmp_{name}"
    if not ctx.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        # A rebuild starts clean: mmseqs refuses to write over a half-built database.
        remove(ctx, *[p for p in out.glob(f"{name}*") if p.name == name or p.name[len(name)] in "._"])
    run(["mmseqs", "databases", remote, out / name, tmp, "--threads", ctx.threads], ctx)
    if index:
        run(["mmseqs", "createindex", out / name, tmp, "--threads", ctx.threads], ctx)
    remove(ctx, tmp)


def build_swissprot(ctx: Context) -> dict:
    # The tools look for this exact name; the real release is recorded alongside.
    _mmseqs_databases("swissprot_2026_03", "UniProtKB/Swiss-Prot", ctx, index=True)
    return {"release": uniprot_release(ctx), "sources": ["mmseqs databases UniProtKB/Swiss-Prot"]}


def build_uniref50(ctx: Context) -> dict:
    _mmseqs_databases("uniref50", "UniRef50", ctx, index=True)
    return {"release": uniprot_release(ctx), "sources": ["mmseqs databases UniRef50"]}


def build_trembl(ctx: Context) -> dict:
    # No index: at this size that is a cluster job of its own.
    _mmseqs_databases("trembl", "UniProtKB/TrEMBL", ctx, index=False)
    return {"release": uniprot_release(ctx), "sources": ["mmseqs databases UniProtKB/TrEMBL"]}


def build_pfam(ctx: Context) -> dict:
    out = data_dir() / "hmmer_databases"
    gz = download(f"{PFAM}/Pfam-A.hmm.gz", out / "Pfam-A.hmm.gz", ctx)
    hmm = gunzip(gz, out / "Pfam-A.hmm", ctx)
    run(["hmmpress", "-f", hmm], ctx, stdout=subprocess.DEVNULL)
    remove(ctx, gz)
    release = None if ctx.dry_run else _first_line(f"{PFAM}/Pfam.version.gz", r"Pfam release\s*:\s*(\S+)")
    return {"release": release and f"Pfam {release}", "sources": [f"{PFAM}/Pfam-A.hmm.gz"]}


def build_go(ctx: Context) -> dict:
    url = "https://purl.obolibrary.org/obo/go/go-basic.obo"
    dest = data_dir() / "go-basic.obo"
    download(url, dest, ctx)
    release = None
    if dest.exists():
        with open(dest) as fh:
            head = "".join(next(fh, "") for _ in range(10))
        m = re.search(r"^data-version:\s*(\S+)", head, re.M)
        release = m.group(1) if m else None
    return {"release": release, "sources": [url]}


def _gencode_genes(gtf_gz: Path, out: Path) -> None:
    """gene_id, gene_name, gene_type, chromosome, start, end for every gene row."""
    attr = {k: re.compile(rf'{k} "([^"]+)"') for k in ("gene_id", "gene_name", "gene_type")}
    tmp = out.with_name(out.name + ".part")
    with gzip.open(gtf_gz, "rt") as fin, gzip.open(tmp, "wt") as fout:
        for line in fin:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t", 8)
            if len(cols) < 9 or cols[2] != "gene":
                continue
            vals = [(m.group(1) if (m := attr[k].search(cols[8])) else "") for k in attr]
            fout.write("\t".join(vals + [cols[0], cols[3], cols[4]]) + "\n")
    tmp.replace(out)


def build_gene_reference(ctx: Context) -> dict:
    out = data_dir() / "gene_reference"
    sources = []

    url = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
    download(url, out / "Homo_sapiens.gene_info.gz", ctx)
    sources.append(url)

    for rel in GENCODE_RELEASES:
        url = f"{GENCODE}/release_{rel}/gencode.v{rel}.annotation.gtf.gz"
        sources.append(url)
        table = out / f"gencode_genes_v{rel}.tsv.gz"
        if table.exists() and not ctx.force:
            continue
        gtf = download(url, out / f"gencode.v{rel}.annotation.gtf.gz", ctx)
        _say(f"extract genes from {gtf.name}")
        if not ctx.dry_run:
            _gencode_genes(gtf, table)
        remove(ctx, gtf)

    url = "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv"
    download(url, out / "trrust_rawdata.human.tsv", ctx)
    sources.append(url)

    for name, base in MSIGDB_GO_BP.items():
        download(base + name, out / name, ctx)
        sources.append(base + name)
    return {"release": f"GENCODE v{'/'.join(map(str, GENCODE_RELEASES))}", "sources": sources}


def build_blast_swissprot(ctx: Context) -> dict:
    out = data_dir() / "blast_databases"
    gz = download(f"{UNIPROT}/uniprot_sprot.fasta.gz", out / "uniprot_sprot.fasta.gz", ctx)
    fasta = gunzip(gz, out / "uniprot_sprot.fasta", ctx)
    # BLAST+ >= 2.16 writes and reads this (v5) format; older BLAST cannot read it.
    run(["makeblastdb", "-in", fasta, "-dbtype", "prot", "-parse_seqids",
         "-out", out / "swissprot", "-title", "UniProtKB/Swiss-Prot"], ctx,
        stdout=subprocess.DEVNULL)
    remove(ctx, gz, fasta)
    return {"release": uniprot_release(ctx), "sources": [f"{UNIPROT}/uniprot_sprot.fasta.gz"]}


def build_silva(ctx: Context) -> dict:
    # MMseqs2's own SILVA build stores bases as numeric codes and never hits, so
    # this takes SILVA's FASTA and writes DNA (U -> T) that blastn can search.
    url = ("https://www.arb-silva.de/fileadmin/silva_databases/release_138_2/Exports/"
           "SILVA_138.2_SSURef_NR99_tax_silva.fasta.gz")
    out = data_dir() / "blast_databases"
    gz = download(url, out / "silva_raw.fasta.gz", ctx)
    fasta = out / "silva_dna.fasta"
    _say("transcribe U -> T")
    if not ctx.dry_run:
        with gzip.open(gz, "rt") as fin, open(fasta, "w") as fout:
            for line in fin:
                fout.write(line if line.startswith(">") else line.replace("U", "T").replace("u", "t"))
    run(["makeblastdb", "-in", fasta, "-dbtype", "nucl", "-out", out / "silva",
         "-title", "SILVA 138.2 SSU Ref NR99"], ctx, stdout=subprocess.DEVNULL)
    remove(ctx, gz, fasta)
    return {"release": "SILVA 138.2 SSU Ref NR99", "sources": [url]}


def build_alphamissense(ctx: Context) -> dict:
    url = "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_aa_substitutions.tsv.gz"
    out = data_dir() / "alphamissense"
    src = download(url, out / "AlphaMissense_aa_substitutions.tsv.gz", ctx)
    table = out / "am_aa_subst.tsv.bgz"
    # Columns: accession, position, ref, alt, am_pathogenicity, am_class, indexed by
    # accession and residue position.
    awk = ("BEGIN{OFS=\"\\t\"} /^#/ || $1==\"uniprot_id\" {next} "
           "{v=$2; print $1, substr(v,2,length(v)-2), substr(v,1,1), substr(v,length(v),1), $3, $4}")
    pipeline = (f"gzip -dc '{src}' | awk -F'\\t' '{awk}' "
                f"| bgzip -@ {ctx.threads} -c > '{table}.part' && mv '{table}.part' '{table}'")
    _say("convert to a tabix-indexed table (a few minutes)")
    run(["bash", "-o", "pipefail", "-c", pipeline], ctx)
    run(["tabix", "-f", "-s1", "-b2", "-e2", table], ctx)
    remove(ctx, src)
    return {"release": "AlphaMissense (Cheng et al. 2023), CC BY-NC-SA 4.0", "sources": [url]}


def _minimap2_index(fa_gz: Path, ctx: Context) -> None:
    # -x sr must match the preset the tools align with, or minimap2 rejects the index.
    mmi = fa_gz.with_name(fa_gz.name.replace(".fa.gz", ".mmi"))
    if mmi.exists() and not ctx.force:
        return
    part = mmi.with_name(mmi.name + ".part")
    run(["minimap2", "-x", "sr", "-t", ctx.threads, "-d", part, fa_gz], ctx,
        stderr=subprocess.DEVNULL)
    if not ctx.dry_run:
        part.replace(mmi)


def build_hg38(ctx: Context) -> dict:
    out = data_dir() / "genomes"
    for chrom in HG38_CHROMOSOMES:
        fa = download(f"{UCSC}/hg38/chromosomes/{chrom}.fa.gz", out / f"{chrom}.fa.gz", ctx)
        _minimap2_index(fa, ctx)
    return {"release": "UCSC hg38", "sources": [f"{UCSC}/hg38/chromosomes/"]}


def build_model_genomes(ctx: Context) -> dict:
    out = data_dir() / "genomes"
    for asm in MODEL_GENOMES:
        fa = download(f"{UCSC}/{asm}/bigZips/{asm}.fa.gz", out / f"{asm}.fa.gz", ctx)
        _minimap2_index(fa, ctx)
    return {"release": "UCSC " + ", ".join(MODEL_GENOMES), "sources": [f"{UCSC}/<assembly>/bigZips/"]}


def build_openspliceai(ctx: Context) -> dict:
    for flank in SPLICE_FLANKS:
        for seed in range(10, 15):
            name = f"model_{flank}nt_rs{seed}.pt"
            download(f"{OPENSPLICEAI}/{flank}nt/{name}",
                     paths.OPENSPLICEAI_DIR / "mane" / f"{flank}nt" / name, ctx)
    return {"release": "OpenSpliceAI MANE (GRCh38)", "sources": [OPENSPLICEAI]}


# ------------------------------------------------------------------ catalog
@dataclass
class Dataset:
    key: str
    label: str
    tier: str
    disk_gb: float                      # on disk once built
    used_by: str
    outputs: Callable[[], List[Path]]   # all present = built
    build: Optional[Callable[[Context], dict]]
    needs: tuple = ()                   # programs the build runs
    note: str = ""


def _mm(name: str, index: bool = True) -> Callable[[], List[Path]]:
    return lambda: [mmseqs_dir() / f"{name}.dbtype"] + ([mmseqs_dir() / f"{name}.idx.dbtype"] if index else [])


DATASETS: Dict[str, Dataset] = {d.key: d for d in [
    Dataset("swissprot", "UniProtKB/Swiss-Prot for MMseqs2", "required", 3.6,
            "search_homologs (tier 1), mmseqs_protein, mmseqs_nucleotide",
            _mm("swissprot_2026_03"), build_swissprot, ("mmseqs",)),
    Dataset("pfam", "Pfam-A HMM profiles", "required", 7.3, "hmmer_domain_search",
            lambda: [data_dir() / "hmmer_databases" / "Pfam-A.hmm.h3p"], build_pfam, ("hmmpress",)),
    Dataset("go", "Gene Ontology (go-basic.obo)", "required", 0.03,
            "GO term lookup and propagation", lambda: [data_dir() / "go-basic.obo"], build_go),
    Dataset("gene_reference", "Human gene tables (NCBI Gene, GENCODE, TRRUST, MSigDB GO)", "required",
            0.03, "lookup_gene, query_trrust, gene_set_enrichment",
            lambda: [data_dir() / "gene_reference" / f for f in
                     ["Homo_sapiens.gene_info.gz", "trrust_rawdata.human.tsv", *MSIGDB_GO_BP,
                      *(f"gencode_genes_v{r}.tsv.gz" for r in GENCODE_RELEASES)]],
            build_gene_reference),
    Dataset("blast_swissprot", "Swiss-Prot BLAST database", "recommended", 0.34,
            "blast_protein, search_homologs (tier 3)",
            lambda: [data_dir() / "blast_databases" / "swissprot.pdb"], build_blast_swissprot,
            ("makeblastdb",), "Without it blast_protein queries NCBI remotely (minutes per query)."),
    Dataset("silva", "SILVA 138.2 SSU rRNA BLAST database", "recommended", 0.29, "identify_species",
            lambda: [data_dir() / "blast_databases" / "silva.nin"], build_silva, ("makeblastdb",)),
    Dataset("alphamissense", "AlphaMissense substitution scores", "recommended", 1.2,
            "predict_missense_pathogenicity",
            lambda: [data_dir() / "alphamissense" / "am_aa_subst.tsv.bgz.tbi"], build_alphamissense,
            ("bgzip", "tabix"), "CC BY-NC-SA 4.0 (non-commercial). Downloads 1.2 GB. "
            "Without it the tool asks Ensembl VEP instead."),
    Dataset("uniref50", "UniRef50 for MMseqs2", "optional", 121, "search_homologs (tier 2)",
            _mm("uniref50"), build_uniref50, ("mmseqs",),
            "The tier that covers non-model organisms. Building it takes hours and about "
            "100 GB of RAM; run it as a batch job on a cluster."),
    Dataset("hg38", "Human genome minimap2 indexes (per chromosome)", "optional", 9.2,
            "align_to_human_genome, align_to_genome, identify_species_local",
            lambda: [data_dir() / "genomes" / f"{c}.mmi" for c in HG38_CHROMOSOMES], build_hg38,
            ("minimap2",)),
    Dataset("model_genomes", "Nine model-organism genome indexes (yeast to cow)", "optional", 38,
            "align_to_genome, identify_species_local",
            lambda: [data_dir() / "genomes" / f"{g}.mmi" for g in MODEL_GENOMES], build_model_genomes,
            ("minimap2",), "Indexing the larger genomes needs ~30 GB of RAM."),
    Dataset("openspliceai_weights", "OpenSpliceAI MANE model weights", "optional", 0.03,
            "predict_splice_effects (full environment)",
            lambda: [paths.OPENSPLICEAI_DIR / "mane" / f"{f}nt" / f"model_{f}nt_rs{seed}.pt"
                     for f in SPLICE_FLANKS for seed in range(10, 15)], build_openspliceai),
    Dataset("trembl", "UniProtKB/TrEMBL for MMseqs2", "on-request", 450, "mmseqs_protein (offline)",
            _mm("trembl", index=False), build_trembl, ("mmseqs",),
            "Not used by search_homologs, which queries TrEMBL at EBI. Only for offline or bulk "
            "searches of unreviewed UniProt."),
    Dataset("gtdb", "GTDB bacterial and archaeal proteomes", "on-request", 1900,
            "search_homologs(include_gtdb=True)", _mm("gtdb"), None, ("mmseqs",),
            "Not built by this script: 1.9 TB with its index. Build it yourself with "
            "`mmseqs databases GTDB` and `mmseqs createindex --split-memory-limit` sized "
            "for the machine that will search it."),
]}


# ------------------------------------------------------------------- status
def status(key: str) -> str:
    """'present', 'external' (built elsewhere, no record), 'partial' or 'absent'."""
    ds = DATASETS[key]
    built = all(p.exists() for p in ds.outputs())
    if (record_dir() / f"{key}.building").exists():
        return "partial"
    if built:
        return "present" if (record_dir() / f"{key}.json").exists() else "external"
    return "absent"


def record(key: str) -> Optional[dict]:
    f = record_dir() / f"{key}.json"
    return json.loads(f.read_text()) if f.exists() else None


def fetch(key: str, ctx: Context, force: bool = False) -> str:
    """Build one dataset. Returns 'ok', 'skipped', 'manual' or 'failed'."""
    ds = DATASETS[key]
    state = status(key)
    if state in ("present", "external") and not force:
        print(f"{_c('32', 'present')}  {key}  (--force to rebuild)")
        return "skipped"
    print(_c("1", f"{key}: {ds.label}") + f"  ~{_size(ds.disk_gb)} on disk")
    if ds.build is None:
        _say(_c("33", ds.note))
        return "manual"
    missing = [b for b in ds.needs if paths.find_binary(b) is None]
    if missing and not ctx.dry_run:
        _say(_c("31", f"needs {', '.join(missing)} on PATH; install the standard or full "
                      "environment first (see README)"))
        return "failed"
    if ds.note:
        _say(_c("2", ds.note))
    marker = record_dir() / f"{key}.building"
    if not ctx.dry_run:
        record_dir().mkdir(parents=True, exist_ok=True)
        marker.touch()
    # MMseqs2 and friends find helper programs through PATH.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    started = time.time()
    try:
        info = ds.build(replace(ctx, force=force))
    except KeyboardInterrupt:
        print("\ninterrupted; run the same command again to resume")
        raise
    except Exception as exc:
        _say(_c("31", f"failed: {exc}"))
        return "failed"
    if ctx.dry_run:
        return "ok"
    if not all(p.exists() for p in ds.outputs()):
        _say(_c("31", "build finished but expected files are missing"))
        return "failed"
    rec = {"key": key, "label": ds.label,
           "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "minutes": round((time.time() - started) / 60, 1), **info}
    (record_dir() / f"{key}.json").write_text(json.dumps(rec, indent=2) + "\n")
    marker.unlink(missing_ok=True)
    _say(_c("32", f"done in {rec['minutes']} min" + (f" ({info['release']})" if info.get("release") else "")))
    return "ok"


def _size(gb: float) -> str:
    return f"{gb * 1000:.0f} MB" if gb < 1 else f"{gb:,.0f} GB" if gb >= 10 else f"{gb:.1f} GB"


def print_list() -> None:
    print(_c("1", "Sequora data lake") + f"\n  data:   {data_dir()}\n  mmseqs: {mmseqs_dir()}\n")
    marks = {"present": _c("32", "present  "), "external": _c("32", "present* "),
             "partial": _c("33", "partial  "), "absent": _c("2", "absent   ")}
    for tier in TIERS:
        print(_c("1", tier))
        for ds in (d for d in DATASETS.values() if d.tier == tier):
            st = status(ds.key)
            rec = record(ds.key) or {}
            release = f"  [{rec['release']}]" if rec.get("release") else ""
            print(f"  {ds.key:20s} {_size(ds.disk_gb):>8s}  {marks[st]}  {ds.label}{release}")
            print(_c("2", f"  {'':20s} {'':8s}  {'':9s}  used by {ds.used_by}"))
        print()
    if any(status(k) == "external" for k in DATASETS):
        print(_c("2", "present* = files found but not built by this tool, so their release is unknown\n"))


def select(tiers: List[str], only: List[str]) -> List[str]:
    """Dataset keys for the requested tiers (cumulative) and explicit keys."""
    keys: List[str] = []
    for tier in tiers:
        if tier == "on-request":
            raise ValueError("on-request datasets are fetched by name: --only trembl")
        upto = TIERS.index(tier)
        keys += [k for k, d in DATASETS.items() if TIERS.index(d.tier) <= upto]
    unknown = [k for k in only if k not in DATASETS]
    if unknown:
        raise ValueError(f"unknown dataset(s): {', '.join(unknown)}; see `sequora datalake list`")
    keys += only
    return list(dict.fromkeys(keys))


def download_datasets(keys: List[str], ctx: Context, force: bool = False) -> int:
    total = sum(DATASETS[k].disk_gb for k in keys if force or status(k) not in ("present", "external"))
    free = shutil.disk_usage(_existing_parent(data_dir())).free / 1e9
    print(f"Datasets: {', '.join(keys)}\nNeeds about {_size(total)}; "
          f"{_size(free)} free at {data_dir()}\n")
    if total > free and not ctx.dry_run:
        print(_c("31", "Not enough free space. Free some up or point data_dir elsewhere (README)."))
        return 1
    results = {}
    for k in keys:
        results[k] = fetch(k, ctx, force)
        print()
    print(_c("1", "Summary"))
    for k, v in results.items():
        colour = {"ok": "32", "skipped": "32", "manual": "33"}.get(v, "31")
        print(f"  {_c(colour, f'{v:8s}')} {k}")
    return 0 if all(v != "failed" for v in results.values()) else 1


def _existing_parent(p: Path) -> Path:
    while not p.exists():
        p = p.parent
    return p
