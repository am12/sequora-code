"""
OpenSpliceAI tool for de novo splice site prediction.

Wraps the real, installed `openspliceai` PyPI package (v0.0.7 -- pip install openspliceai),
a PyTorch reimplementation/extension of SpliceAI. Upstream: Chao, Mao, Liu, Pertea &
Salzberg, "OpenSpliceAI provides an efficient modular implementation of SpliceAI enabling
easy retraining across nonhuman species", eLife 14:RP107454.
https://github.com/Kuanhao-Chao/OpenSpliceAI

Real CLI (six subcommands, `openspliceai <subcommand> --help`): create-data, train,
calibrate, transfer, predict, variant. This tool uses two genuinely real, non-mocked
code paths, both backed by the same installed package -- no subprocess needed for the
common case:

  - No `annotation_gff`: calls the package's own in-process API,
    `openspliceai.predict.predict.predict(sequence, model_dir, flanking_size)`,
    directly on the raw sequence: one-hot encode -> sliding-window SpliceAI CNN
    ensemble -> real per-base [neither, acceptor, donor] probabilities, cropped to
    len(sequence). This matches this tool's `sequence`-only contract.
  - `annotation_gff` given: shells out to the real installed `openspliceai predict`
    CLI with `-a/--annotation-file`. The real semantics here: `sequence` is treated as
    a genome/contig FASTA and the GFF supplies per-gene coordinates within it (the CLI
    extracts + strand-corrects each gene before scoring); this tool writes `sequence`
    to a temp FASTA and parses the real `acceptor_predictions.bed` /
    `donor_predictions.bed` output.

Pretrained weights: OpenSpliceAI's human model, OSAI_MANE-<flanking>nt (retrained on
GRCh38/MANE), ships as real PyTorch state_dict checkpoints checked directly into the
GitHub repo (models/openspliceai-mane/<flanking>nt/model_<flanking>nt_rs1{0-4}.pt --
5 replicate seeds per flanking size, ~2.9MB each at 10000nt). Downloaded 2026-08-18 to
<openspliceai_dir>/mane/<flanking>nt/ (sequora_mcp/paths.py) for all four
architectures OpenSpliceAI supports (80/400/2000/10000nt). `real_execute` ensembles
across every `*.pt` file present in the resolved directory (mean of softmax outputs),
matching upstream's own directory-based ensembling in `load_pytorch_models`.

No mocks: `real_execute` only returns success on a genuine forward pass through the
real installed model (or a genuine real CLI subprocess run); every score is model
output, not a constant or a guess.
"""

import os
import io
import shutil
import subprocess
import tempfile
import contextlib
from pathlib import Path
from typing import Dict, List, Optional

from sequora_mcp.paths import OPENSPLICEAI_DIR
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult

# The OpenSpliceAI/SpliceAI CNN architecture only exists in these four context sizes
# (enforced upstream by openspliceai.predict.utils.initialize_constants's assert) --
# each needs its own pretrained weights, there is no arbitrary flanking_size.
VALID_FLANKING_SIZES = (80, 400, 2000, 10000)

# Real pretrained OSAI_MANE weights staged on disk (see module docstring), one
# subdirectory of *.pt replicate checkpoints per supported flanking size.
DEFAULT_MODEL_ROOT = str(OPENSPLICEAI_DIR / "mane")


class OpenSpliceAITool(BioinformaticsTool):
    """OpenSpliceAI splice site prediction tool (real openspliceai==0.0.7 package)."""

    def __init__(self, use_mock: bool = False, model_root: str = DEFAULT_MODEL_ROOT):
        super().__init__(use_mock=use_mock)
        self.openspliceai_bin = "openspliceai"  # real CLI entry point; used only for the annotation_gff path
        self.model_root = model_root

    def _model_dir_for(self, flanking_size: int) -> str:
        return os.path.join(self.model_root, f"{flanking_size}nt")

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_splice_sites_openspliceai",
            "description": "Predict splice donor and acceptor sites using OpenSpliceAI, a real "
                          "PyTorch reimplementation of SpliceAI (Chao et al., eLife 2026). Runs an "
                          "actual pretrained CNN ensemble over the input sequence and returns "
                          "per-position donor/acceptor probabilities above threshold.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (raw or FASTA-formatted). For accurate "
                                        "scores near the ends, supply >= flanking_size/2 bp of real "
                                        "flanking sequence on each side of the region of interest -- "
                                        "shorter inputs are N-padded internally, which suppresses "
                                        "donor/acceptor scores near the edges."
                    },
                    "annotation_gff": {
                        "type": "string",
                        "description": "Optional: path to a GFF file with gene coordinates. If given, "
                                        "`sequence` is treated as a genome/contig FASTA and the real "
                                        "`openspliceai predict -a` CLI extracts and scores each gene "
                                        "region named in the GFF (minus-strand genes are automatically "
                                        "reverse-complemented)."
                    },
                    "threshold": {
                        "type": "number",
                        "default": 0.5,
                        "description": "Minimum donor/acceptor probability (0-1) for a position to be "
                                        "reported as a predicted splice site."
                    },
                    "flanking_size": {
                        "type": "integer",
                        "default": 80,
                        "enum": list(VALID_FLANKING_SIZES),
                        "description": "OpenSpliceAI context window (total flanking, e.g. 80 = 40+40). "
                                        "Must be one of 80/400/2000/10000 -- the only architectures "
                                        "OpenSpliceAI's SpliceAI CNN supports. Larger = more context = "
                                        "generally more accurate, at more compute."
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, annotation_gff: Optional[str] = None,
                     threshold: float = 0.5, flanking_size: int = 80,
                     **kwargs) -> ToolResult:
        """Execute real OpenSpliceAI splice site prediction (no mocks, no placeholders)."""
        if flanking_size not in VALID_FLANKING_SIZES:
            return ToolResult(
                success=False, data=None,
                error=f"flanking_size must be one of {VALID_FLANKING_SIZES} -- OpenSpliceAI's "
                      f"SpliceAI CNN architecture only exists in these four context sizes "
                      f"(got {flanking_size})."
            )

        model_dir = self._model_dir_for(flanking_size)
        if not os.path.isdir(model_dir) or not any(Path(model_dir).glob("*.pt")):
            return ToolResult(
                success=False, data=None,
                error=f"No OpenSpliceAI pretrained weights staged for flanking_size={flanking_size} "
                      f"at {model_dir}. Fetch model_{flanking_size}nt_rs1{{0-4}}.pt from "
                      f"github.com/Kuanhao-Chao/OpenSpliceAI models/openspliceai-mane/{flanking_size}nt/."
            )

        raw_sequence = self._extract_raw_sequence(sequence)
        if not raw_sequence:
            return ToolResult(success=False, data=None, error="No sequence data found in input")

        try:
            if annotation_gff:
                return self._execute_via_cli(raw_sequence, annotation_gff, model_dir,
                                              threshold, flanking_size)
            return self._execute_in_process(raw_sequence, model_dir, threshold, flanking_size)
        except SystemExit as e:
            # openspliceai's own load_pytorch_models() calls exit() on a bad/mismatched
            # checkpoint rather than raising -- convert that into a normal failure so it
            # can't kill the calling process (e.g. an MCP server).
            return ToolResult(success=False, data=None,
                               error=f"OpenSpliceAI model loading aborted (checkpoint/flanking_size "
                                     f"mismatch at {model_dir}): {e}")
        except Exception as e:
            return ToolResult(success=False, data=None,
                               error=f"OpenSpliceAI error: {type(e).__name__}: {e}")

    def _execute_in_process(self, sequence: str, model_dir: str, threshold: float,
                             flanking_size: int) -> ToolResult:
        """Real in-process prediction via openspliceai.predict.predict.predict().

        This calls the actual installed package's own simplified Python entry point:
        one-hot encodes `sequence`, builds a fresh SpliceAI model for `flanking_size`,
        loads every `*.pt` state_dict in `model_dir` as an ensemble (OpenSpliceAI's own
        directory-based ensembling -- mean of per-model softmax outputs), and returns
        real per-base [neither, acceptor, donor] probabilities cropped to len(sequence).
        """
        from openspliceai.predict.predict import predict as osai_predict

        n_models = len(list(Path(model_dir).glob("*.pt")))

        # openspliceai's predict()/load_model() print progress/info lines straight to
        # stdout. sequora's MCP servers run over stdio transport, where stdout is the
        # JSON-RPC channel -- letting a dependency print raw text there would corrupt
        # the protocol stream. Capture it instead of losing it silently.
        stdout_capture = io.StringIO()
        with contextlib.redirect_stdout(stdout_capture):
            y_pred = osai_predict(sequence, model_dir, flanking_size)

        acceptor_scores = y_pred[:, 1].numpy()
        donor_scores = y_pred[:, 2].numpy()

        splice_sites: List[Dict] = []
        for pos in range(len(sequence)):
            a_score = float(acceptor_scores[pos])
            d_score = float(donor_scores[pos])
            if a_score >= threshold:
                splice_sites.append({"position": pos, "type": "acceptor", "score": round(a_score, 6)})
            if d_score >= threshold:
                splice_sites.append({"position": pos, "type": "donor", "score": round(d_score, 6)})
        splice_sites.sort(key=lambda s: s["position"])

        return ToolResult(
            success=True,
            data={
                "splice_sites": splice_sites,
                "total_donors": sum(1 for s in splice_sites if s["type"] == "donor"),
                "total_acceptors": sum(1 for s in splice_sites if s["type"] == "acceptor"),
                "threshold": threshold,
                "sequence_length": len(sequence),
                "max_acceptor_score": round(float(acceptor_scores.max()), 6),
                "max_donor_score": round(float(donor_scores.max()), 6),
            },
            metadata={
                "tool": "OpenSpliceAI",
                "package_version": "0.0.7",
                "model": f"OSAI_MANE-{flanking_size}nt (ensemble of {n_models} replicate checkpoint(s))",
                "model_dir": model_dir,
                "flanking_size": flanking_size,
                "execution_mode": "in_process_python_api",
                "library_log_tail": stdout_capture.getvalue()[-500:],
            }
        )

    def _execute_via_cli(self, sequence: str, annotation_gff: str, model_dir: str,
                          threshold: float, flanking_size: int) -> ToolResult:
        """Real GFF-guided prediction via the actual installed `openspliceai predict` CLI.

        Only used when `annotation_gff` is supplied. Real semantics: `sequence` is
        written out as a FASTA and treated as a genome/contig; the real CLI's
        `-a/--annotation-file` extracts each gene's coordinates from the GFF (plus
        flanking_size/2 of real genomic context, reverse-complementing minus-strand
        genes) before scoring. This tool does not reimplement that extraction --
        it calls the real binary and parses its real BED output.
        """
        if not shutil.which(self.openspliceai_bin):
            return ToolResult(
                success=False, data=None,
                error="annotation_gff was provided but the 'openspliceai' CLI is not on PATH "
                      "(pip install openspliceai). The sequence-only path (no annotation_gff) "
                      "does not need the CLI and works without it."
            )
        if not os.path.isfile(annotation_gff):
            return ToolResult(success=False, data=None, error=f"annotation_gff not found: {annotation_gff}")

        tmp_dir = tempfile.mkdtemp(prefix="openspliceai_")
        try:
            input_fasta = os.path.join(tmp_dir, "input.fasta")
            with open(input_fasta, "w") as f:
                # ':+' suffix: when a header doesn't match the internal chr:start-end(strand)
                # pattern, openspliceai's write_batch_to_bed() falls back to using the last
                # header character as the strand -- give it an explicit, valid '+' so output
                # coordinates aren't silently mislabeled.
                f.write(">input_sequence:+\n")
                f.write(sequence + "\n")

            output_dir = os.path.join(tmp_dir, "out")
            cmd = [
                self.openspliceai_bin, "predict",
                "--input-sequence", input_fasta,
                "--model", model_dir,
                "--flanking-size", str(flanking_size),
                "--output-dir", output_dir,
                "--annotation-file", annotation_gff,
                "--threshold", str(threshold),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

            if result.returncode != 0:
                return ToolResult(
                    success=False, data=None,
                    error=f"openspliceai predict failed (exit {result.returncode}): "
                          f"{result.stderr[-2000:] or result.stdout[-2000:]}"
                )

            predictions = self._parse_bed_outputs(output_dir)

            return ToolResult(
                success=True,
                data={
                    "splice_sites": predictions,
                    "total_donors": sum(1 for p in predictions if p["type"] == "donor"),
                    "total_acceptors": sum(1 for p in predictions if p["type"] == "acceptor"),
                    "threshold": threshold,
                },
                metadata={
                    "tool": "OpenSpliceAI",
                    "package_version": "0.0.7",
                    "model": f"OSAI_MANE-{flanking_size}nt",
                    "flanking_size": flanking_size,
                    "execution_mode": "cli_subprocess_with_annotation",
                    "command": " ".join(cmd),
                }
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @staticmethod
    def _parse_bed_outputs(output_dir: str) -> List[Dict]:
        """Parse the real CLI's acceptor_predictions.bed / donor_predictions.bed.

        Written under a nested `{output_dir}/SpliceAI_5000_{flanking_size}/` directory
        by openspliceai.predict.predict.initialize_paths(); search recursively rather
        than assume the exact nesting.

        openspliceai's write_batch_to_bed() uses asymmetric windows around the 0-based
        model position `pos` -- ACCEPTOR_WINDOW=(-1,0) => BED (start,end)=(pos-1,pos),
        DONOR_WINDOW=(0,1) => BED (start,end)=(pos,pos+1). So the canonical position
        (matching this tool's in-process path, and confirmed against real GT/AG splice
        sites) is BED `end` for acceptors but BED `start` for donors -- NOT the same
        column for both. Verified empirically: parsing BED `start` for acceptors gave
        positions off by -1 versus the in-process path and versus real known GAPDH
        acceptor coordinates; BED `end` matches exactly.
        """
        predictions: List[Dict] = []
        for bed_path in Path(output_dir).rglob("*_predictions.bed"):
            label = "acceptor" if bed_path.name.startswith("acceptor") else "donor"
            with open(bed_path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 6:
                        continue
                    bed_start, bed_end = int(parts[1]), int(parts[2])
                    position = bed_end if label == "acceptor" else bed_start
                    predictions.append({
                        "region": parts[0],
                        "position": position,
                        "bed_start": bed_start,
                        "bed_end": bed_end,
                        "name": parts[3],
                        "type": label,
                        "score": float(parts[4]),
                        "strand": parts[5],
                    })
        predictions.sort(key=lambda p: (p["region"], p["position"]))
        return predictions

    @staticmethod
    def _extract_raw_sequence(sequence: str) -> str:
        """Collapse a possibly-FASTA-formatted `sequence` into one raw uppercase nucleotide string.

        Uppercasing matters: openspliceai's create_datapoints() only recognizes
        uppercase A/C/G/T and silently maps everything else (including lowercase
        acgt!) to 'N', which would zero out real signal without any error.
        """
        if not sequence:
            return ""
        text = sequence.strip()
        if text.startswith(">"):
            lines = text.splitlines()
            return "".join(l.strip() for l in lines[1:] if not l.startswith(">")).upper()
        return "".join(sequence.split()).upper()

    def mock_execute(self, threshold: float = 0.5, **kwargs) -> ToolResult:
        """Mock OpenSpliceAI output (test-suite path only -- never used by real_execute)."""
        return ToolResult(
            success=True,
            data={
                "splice_sites": [
                    {"position": 1000, "type": "donor", "score": 0.95},
                    {"position": 1500, "type": "acceptor", "score": 0.92},
                    {"position": 2000, "type": "donor", "score": 0.88},
                    {"position": 2800, "type": "acceptor", "score": 0.91}
                ],
                "total_donors": 2,
                "total_acceptors": 2,
                "threshold": threshold,
                "note": "Mock data"
            }
        )
