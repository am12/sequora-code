"""
Offline checks of the release: the command line, the data lake downloader, the
tool check, and the guarantees the agent depends on. No model or network calls.
"""
import gzip
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from sequora_mcp import paths
from sequora import cli, datalake

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples"


# ---------------------------------------------------------------- command line
def test_read_sequence_accepts_raw_and_fasta(tmp_path):
    assert cli.read_sequence("A" * 3000) == "A" * 3000
    assert cli.read_sequence("ACGT acgt\nAC") == "ACGTacgtAC"
    seq = cli.read_sequence(str(EXAMPLES / "candida_auris_KAK8443184.fasta"))
    assert seq.startswith("MAIKANPNRK") and len(seq) == 480


def test_read_sequence_rejects_multi_record_and_junk(tmp_path):
    multi = tmp_path / "two.fasta"
    multi.write_text(">a\nACGT\n>b\nACGT\n")
    with pytest.raises(SystemExit, match="2 sequences"):
        cli.read_sequence(str(multi))
    with pytest.raises(SystemExit):
        cli.read_sequence("not/a/file.fasta")


def test_parser_covers_every_command():
    parser = cli.build_parser()
    assert parser.parse_args(["analyze", "ACGT", "-q", "what?"]).func is cli.cmd_analyze
    assert parser.parse_args(["datalake", "download", "recommended"]).tiers == ["recommended"]
    assert parser.parse_args(["datalake", "download"]).tiers == []
    assert parser.parse_args(["check", "--all"]).all


def test_command_runs_as_module():
    out = subprocess.run([sys.executable, "-m", "sequora", "--version"],
                         capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0 and out.stdout.startswith("sequora ")


# -------------------------------------------------------------------- data lake
@pytest.fixture
def lake(tmp_path, monkeypatch):
    """Point the data lake at an empty temporary directory."""
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(paths, "MMSEQS_DB_DIR", tmp_path / "mmseqs")
    monkeypatch.setattr(paths, "OPENSPLICEAI_DIR", tmp_path / "models" / "openspliceai")
    return tmp_path


def test_catalog_is_consistent():
    for key, ds in datalake.DATASETS.items():
        assert ds.key == key and ds.tier in datalake.TIERS
        assert ds.outputs(), key
        assert ds.build is not None or ds.note, f"{key} has neither a build nor instructions"


def test_tiers_are_cumulative():
    required = datalake.select(["required"], [])
    recommended = datalake.select(["recommended"], [])
    assert set(required) == {"swissprot", "pfam", "go", "gene_reference"}
    assert set(required) < set(recommended)
    assert "uniref50" not in recommended and "uniref50" in datalake.select(["optional"], [])
    assert datalake.select([], ["hg38"]) == ["hg38"]
    with pytest.raises(ValueError):
        datalake.select([], ["no_such_dataset"])
    with pytest.raises(ValueError):
        datalake.select(["on-request"], [])


def test_status_tracks_records_and_interrupted_builds(lake):
    assert datalake.status("go") == "absent"
    obo = paths.DATA_DIR / "go-basic.obo"
    obo.parent.mkdir(parents=True)
    obo.write_text("format-version: 1.2\n")
    assert datalake.status("go") == "external"          # built some other way
    (datalake.record_dir()).mkdir()
    (datalake.record_dir() / "go.building").touch()
    assert datalake.status("go") == "partial"            # interrupted: rebuild
    (datalake.record_dir() / "go.building").unlink()
    (datalake.record_dir() / "go.json").write_text("{}")
    assert datalake.status("go") == "present"


def test_mmseqs_outputs_need_the_index(lake):
    mm = paths.MMSEQS_DB_DIR
    mm.mkdir()
    (mm / "swissprot_2026_03.dbtype").touch()
    assert datalake.status("swissprot") == "absent"
    (mm / "swissprot_2026_03.idx.dbtype").touch()
    assert datalake.status("swissprot") == "external"


def test_hg38_needs_all_chromosomes(lake):
    genomes = paths.DATA_DIR / "genomes"
    genomes.mkdir(parents=True)
    for chrom in datalake.HG38_CHROMOSOMES[:-1]:
        (genomes / f"{chrom}.mmi").touch()
    assert datalake.status("hg38") == "absent"
    (genomes / "chrM.mmi").touch()
    assert datalake.status("hg38") == "external"


def test_dry_run_writes_nothing(lake, capsys):
    ctx = datalake.Context(dry_run=True)
    assert datalake.download_datasets(["go", "gene_reference", "openspliceai_weights"], ctx) == 0
    assert "purl.obolibrary.org" in capsys.readouterr().out
    assert not paths.DATA_DIR.exists() or not any(paths.DATA_DIR.rglob("*"))


def test_dry_run_preserves_intermediates_and_never_uses_network(lake, monkeypatch):
    cache = paths.MMSEQS_DB_DIR / "tmp_swissprot_2026_03" / "checkpoint"
    archive = paths.DATA_DIR / "hmmer_databases" / "Pfam-A.hmm.gz"
    for file in [cache, archive]:
        file.parent.mkdir(parents=True)
        file.write_bytes(b"resume me")
    monkeypatch.setattr(datalake, "_first_line", lambda *args: pytest.fail("network during preview"))
    monkeypatch.setattr(paths, "find_binary", lambda name: None)
    assert datalake.download_datasets(["pfam", "swissprot"], datalake.Context(dry_run=True)) == 0
    assert cache.read_bytes() == archive.read_bytes() == b"resume me"


def test_force_refreshes_existing_download(lake, monkeypatch):
    import io
    dest = lake / "go.obo"
    dest.write_bytes(b"old")
    response = io.BytesIO(b"fresh")
    response.headers = {"Content-Length": "5"}
    monkeypatch.setattr(datalake.urllib.request, "urlopen", lambda *args, **kwargs: response)
    datalake.download("https://example.org/go", dest, datalake.Context(force=True))
    assert dest.read_bytes() == b"fresh"


def test_missing_program_is_reported_not_attempted(lake, monkeypatch, capsys):
    monkeypatch.setattr(paths, "find_binary", lambda name, prefer_env=False: None)
    assert datalake.fetch("pfam", datalake.Context()) == "failed"
    assert "needs hmmpress" in capsys.readouterr().out
    assert datalake.status("pfam") == "absent"


def test_gencode_gene_table(tmp_path):
    gtf = tmp_path / "x.gtf.gz"
    with gzip.open(gtf, "wt") as fh:
        fh.write("##comment\n")
        fh.write('chr1\tHAVANA\tgene\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000290825.1"; '
                 'gene_type "lncRNA"; gene_name "DDX11L2"; level 2;\n')
        fh.write('chr1\tHAVANA\ttranscript\t11869\t14409\t.\t+\t.\tgene_id "ENSG00000290825.1";\n')
    out = tmp_path / "genes.tsv.gz"
    datalake._gencode_genes(gtf, out)
    with gzip.open(out, "rt") as fh:
        assert fh.read() == "ENSG00000290825.1\tDDX11L2\tlncRNA\tchr1\t11869\t14409\n"


class _FlakyRangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves PAYLOAD with Range support, cutting the first response short."""
    payload = os.urandom(300_000)
    calls = 0

    def do_GET(self):
        cls = type(self)
        cls.calls += 1
        start = 0
        if "Range" in self.headers:
            start = int(self.headers["Range"].split("=")[1].split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        body = cls.payload[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.calls == 1:
            self.wfile.write(body[:100_000])   # drop the connection part-way
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_download_resumes_after_a_dropped_connection(tmp_path, monkeypatch):
    monkeypatch.setattr(datalake.time, "sleep", lambda s: None)
    server = http.server.HTTPServer(("127.0.0.1", 0), _FlakyRangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/file.bin"
        dest = datalake.download(url, tmp_path / "file.bin", datalake.Context())
    finally:
        server.shutdown()
    assert dest.read_bytes() == _FlakyRangeHandler.payload
    assert _FlakyRangeHandler.calls == 2
    assert not (tmp_path / "file.bin.part").exists()


def test_download_gives_up_without_progress_and_keeps_the_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(datalake.time, "sleep", lambda s: None)
    part = tmp_path / "file.bin.part"
    part.write_bytes(b"x" * 10)
    # Nothing listens on port 9 (discard), so every attempt is refused.
    with pytest.raises(RuntimeError, match="run the command again"):
        datalake.download("http://127.0.0.1:9/file.bin", tmp_path / "file.bin", datalake.Context(), attempts=3)
    assert part.read_bytes() == b"x" * 10
    assert not (tmp_path / "file.bin").exists()


# --------------------------------------------------------- agent and tool setup
def test_six_servers_and_75_tools(monkeypatch):
    monkeypatch.setattr("sequora.agent.get_paperclip_key", lambda: None)
    from sequora.check import live_tools
    tools = live_tools()
    assert len(tools) == 75
    assert sorted(set(tools.values())) == ["genome-annotation", "literature-utilities",
                                           "pathways-disease", "protein-analysis",
                                           "sequence-search", "variant-regulation"]


def test_check_registry_names_only_real_tools():
    from sequora.check import TOOLS, live_tools
    assert set(TOOLS) <= set(live_tools())


def test_check_registry_names_only_real_datasets():
    from sequora.check import TOOLS
    for tool, req in TOOLS.items():
        for key in req.get("data", []) + req.get("soft_data", []):
            assert key in datalake.DATASETS, (tool, key)


def test_system_prompt_matches_the_calibration_study():
    """Calibration applies only to the studied prompt; the rename from GenEx is the one allowed change."""
    from sequora.agent import SYSTEM_PROMPT
    from sequora.presets import ALL_PRESETS, PAPER_SONNET_4_6
    options = PAPER_SONNET_4_6.to_kwargs()
    assert all("system_prompt" not in preset.to_kwargs() for preset in ALL_PRESETS.values())
    assert len(options["mcp_servers_subset"]) == 6 and "paperclip" not in options["mcp_servers_subset"]
    from sequora.confidence_postprocessor import study_prompt_sha256
    bundle = json.loads(gzip.decompress((REPO / "sequora/data/confidence_calibration.json.gz").read_bytes()))
    assert study_prompt_sha256(SYSTEM_PROMPT) == bundle["study_system_prompt_sha256"]
    assert study_prompt_sha256(SYSTEM_PROMPT + " ") != bundle["study_system_prompt_sha256"]


def test_settings_reach_the_tool_servers(monkeypatch):
    from sequora.agent import get_mcp_server_configs
    monkeypatch.setenv("EBI_CONTACT_EMAIL", "someone@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "abc")
    monkeypatch.setenv("SEQUORA_DATA_DIR", "/elsewhere/data")
    configs = get_mcp_server_configs()
    env = configs["sequence-search"]["env"] if isinstance(configs["sequence-search"], dict) \
        else configs["sequence-search"].env
    assert env["EBI_CONTACT_EMAIL"] == "someone@example.org"
    assert env["NCBI_API_KEY"] == "abc"
    assert env["SEQUORA_DATA_DIR"] == "/elsewhere/data"
    # Programs from this environment resolve even if it was never activated.
    assert env["PATH"].split(os.pathsep)[0] == str(Path(sys.executable).parent)


def test_ebi_searches_need_a_contact_email(monkeypatch):
    from sequora_mcp.tools import trembl_uniref_tools
    monkeypatch.delenv("EBI_CONTACT_EMAIL", raising=False)
    assert trembl_uniref_tools._get_contact_email() is None
    result = trembl_uniref_tools.TremblUnirefSearchTool().execute(sequence="MKTAYIAKQRQISFVKSHFSRQ")
    assert not result.success and "EBI_CONTACT_EMAIL" in result.error


def test_interpro_job_fallback_needs_a_contact_email(monkeypatch):
    from sequora_mcp.tools.interpro_tools import InterProDomainTool
    monkeypatch.delenv("EBI_CONTACT_EMAIL", raising=False)
    out = run_async_call(InterProDomainTool()._sequence_via_job("MKTAYIAKQRQISFVKSHFSRQ", False))
    assert "EBI_CONTACT_EMAIL" in out["error"]


def run_async_call(coro):
    import asyncio
    return asyncio.run(coro)


def test_every_tool_reads_the_configured_data_dir(tmp_path):
    """A relocated data lake is found by every tool, not only those using paths.py directly."""
    code = """
import json
from sequora_mcp.tools import (blast_tools, species_identification_tools, gene_reference_tools,
    gene_set_enrichment_tools, trrust_tools, alphamissense_tools, esm_atlas_tools, minimap2_tools,
    openfold_tools, hmmer_tools)
from sequora_mcp import paths
print(json.dumps([str(p) for p in [
    blast_tools.BLAST_DB_DIR, species_identification_tools.FastSpeciesIdentificationTool._SILVA_DB,
    gene_reference_tools.REF_DIR, gene_set_enrichment_tools.REF_DIR, trrust_tools.TRRUST_FILE,
    alphamissense_tools.DEFAULT_AM_INDEX, esm_atlas_tools.CACHE_DIR, minimap2_tools.GENOME_DIR,
    openfold_tools.OPENFOLD_OUT_DIR, paths.DATA_DIR]]))
"""
    env = {**os.environ, "SEQUORA_DATA_DIR": str(tmp_path)}
    env.pop("SEQUORA_ESM_ATLAS_CACHE", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=REPO)
    assert out.returncode == 0, out.stderr
    for p in json.loads(out.stdout.strip().splitlines()[-1]):
        assert p.startswith(str(tmp_path)), p
