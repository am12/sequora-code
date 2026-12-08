"""
AlphaGenome: Regulatory variant effect prediction from DNA sequence.

AlphaGenome is a unified DNA sequence model developed by Google DeepMind (Nature 2026)
that predicts thousands of functional genomic tracks at single-base-pair resolution.

This tool runs **local inference** using the open-weights PyTorch port of AlphaGenome
(https://github.com/genomicsxai/alphagenome-pytorch, package name ``alphagenome_pytorch``).
There is no AlphaGenome REST API to call — an earlier version of this file POSTed to
``https://alphagenome.deepmind.com/api/v1``, a hostname that has never resolved in DNS,
using an invented submit/poll/results job protocol. That implementation never worked and
has been removed. Predictions now come from a real local forward pass through the ported
model, loaded from open weights on Hugging Face (no API key of any kind is required).

Key capabilities:
- Predicts chromatin accessibility (ATAC-seq, DNase-seq)
- Predicts gene expression (RNA-seq), transcription initiation (CAGE, PRO-cap)
- Predicts histone modifications and TF binding (ChIP-seq, 128bp resolution)
- Predicts 3D chromatin contact maps
- Predicts splice site classification (donor/acceptor); splice junction usage is
  supported but only as a coarse summary (see ``_summarize_splice_junctions``)

Model: one-hot DNA sequence, window padded/rounded up to a multiple of 2048bp
(canonically 131,072bp, the model's trained window) -> per-track genomic signal.

Reference:
- Paper: Nature (2026) https://www.nature.com/articles/s41586-025-10014-0
- Original JAX model: https://github.com/google-deepmind/alphagenome_research
- PyTorch port used here: https://github.com/genomicsxai/alphagenome-pytorch
- Pretrained weights: https://huggingface.co/gtca/alphagenome_pytorch (open, Apache 2.0
  code license; weights remain subject to Google DeepMind's AlphaGenome Model Terms)

Note: PyPI's ``alphagenome-pytorch`` package is a *different, unrelated* project (an
older, independent port with a much smaller API surface). Installing this tool's backend
requires cloning genomicsxai/alphagenome-pytorch and installing from source; see
``sequora/logs/LOG.md`` (2026-08-18 entry) for the exact commands used.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from sequora_mcp.paths import MODELS_DIR
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult

# The model's trained/canonical operating window. CPU benchmarking (Sherlock,
# jamesz partition, no GPU) showed a full forward pass at this window costs only
# ~8s for most heads at 128bp resolution and ~20-25s including 1bp splice heads
# -- i.e. there is no latency reason to use a smaller window for short inputs.
_CANONICAL_WINDOW = 131_072

# Maps this tool's existing public "logical" track vocabulary (unchanged, so the
# MCP schema and server call site stay backward compatible) onto the real
# alphagenome_pytorch model's head names.
_LOGICAL_TRACK_TO_HEADS = {
    "gene_expression": ("rna_seq",),
    "chromatin_accessibility": ("atac", "dnase"),
    "transcription_initiation": ("cage", "procap"),
    "histone_modifications": ("chip_histone",),
    "tf_binding": ("chip_tf",),
    "chromatin_contacts": ("contact_maps",),
    "splice_sites": ("splice_sites",),
    "splice_junctions": ("splice_junctions",),
}

# Heads computed when the caller doesn't specify `tracks`. `splice_junctions` is
# deliberately excluded from the default bundle: its raw pairwise output tensor is
# (B, 512, 512, 734) float32 -- around 770 MB for a single sequence -- so it is only
# computed when a caller explicitly asks for it by name.
_DEFAULT_LOGICAL_TRACKS = [
    "gene_expression",
    "chromatin_accessibility",
    "transcription_initiation",
    "histone_modifications",
    "tf_binding",
    "chromatin_contacts",
    "splice_sites",
]

_SIMPLE_HEADS = {"atac", "dnase", "procap", "cage", "rna_seq", "chip_tf", "chip_histone"}
_HEADS_NEEDING_1BP = {"splice_sites", "splice_site_usage", "splice_junctions"}

# genome_build is a coordinate-system label from the caller, not a literal model
# input -- but the model does need to know human vs. mouse, so it doubles as the
# organism selector (organism_index 0=human, 1=mouse).
_GENOME_BUILD_TO_ORGANISM = {"hg38": 0, "hg19": 0, "mm10": 1}

# Splice classification classes, in output-channel order. Confirmed directly against
# source (not just prose docs): alphagenome_pytorch/heads.py's SpliceSitesClassificationHead
# docstring states "Classes: Donor+, Acceptor+, Donor-, Acceptor-, Not a splice site".
_SPLICE_CLASSES = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus", "none"]

_DEFAULT_WEIGHTS_PATH = str(MODELS_DIR / "alphagenome_pytorch" / "model_all_folds.safetensors")


class AlphaGenomeTool(BioinformaticsTool):
    """
    Predict functional genomic tracks from DNA sequence using AlphaGenome-PyTorch.

    Runs real local inference (CPU or GPU) via the ``alphagenome_pytorch`` package
    -- no network calls, no API key. Weights are loaded once per process and
    cached on the instance.

    Usage:
        tool = AlphaGenomeTool(use_mock=False)
        result = tool.execute(
            sequence="ATGCGTACG...",
            tracks=["gene_expression", "chromatin_accessibility"],
            genome_build="hg38"
        )
    """

    def __init__(self, use_mock: bool = False, **kwargs):
        """
        Initialize AlphaGenome tool.

        Args:
            use_mock: If True, use mock execution for testing
            **kwargs: weights_path (override the default checkpoint location) and
                device ('cpu' or 'cuda'; default 'cpu' -- CPU inference has been
                verified to run the full model in well under a minute, see LOG.md)
        """
        super().__init__(use_mock=use_mock, **kwargs)
        self.weights_path = kwargs.get("weights_path") or self._resolve_weights_path()
        self.device = kwargs.get("device", "cpu")
        self._model = None  # lazy-loaded singleton; torch/model only loaded on first real call

    def _resolve_weights_path(self) -> Optional[str]:
        """
        Locate the AlphaGenome-PyTorch checkpoint.

        Checks:
        1. Environment variable: ALPHAGENOME_WEIGHTS_PATH
        2. <models_dir>/alphagenome_pytorch/ (sequora_mcp/paths.py)

        Returns:
            Path string if the file exists, else None (real_execute reports this
            plainly rather than falling back to fabricated output).
        """
        env_path = os.environ.get("ALPHAGENOME_WEIGHTS_PATH")
        if env_path:
            return env_path
        if Path(_DEFAULT_WEIGHTS_PATH).exists():
            return _DEFAULT_WEIGHTS_PATH
        return None

    def _get_model(self):
        """Lazily load and cache the AlphaGenome model (heavy: torch + ~900MB weights)."""
        if self._model is not None:
            return self._model

        if not self.weights_path or not Path(self.weights_path).exists():
            raise FileNotFoundError(
                "AlphaGenome-PyTorch weights not found. Download "
                "'model_all_folds.safetensors' from "
                "https://huggingface.co/gtca/alphagenome_pytorch, place it at "
                f"{_DEFAULT_WEIGHTS_PATH}, or set ALPHAGENOME_WEIGHTS_PATH to its "
                "location. Requires 'alphagenome_pytorch' to be installed from "
                "https://github.com/genomicsxai/alphagenome-pytorch (NOT the "
                "unrelated PyPI package of the same name -- install from a repo "
                "clone; see sequora/logs/LOG.md, 2026-08-18)."
            )

        from alphagenome_pytorch import AlphaGenome

        model = AlphaGenome.from_pretrained(self.weights_path, device=self.device)
        model.eval()
        self._model = model
        return self._model

    @staticmethod
    def _compute_window(seq_len: int) -> int:
        """Round up to the model's canonical window, or the next valid multiple of
        2048bp for longer sequences (see alphagenome_pytorch.model.validate_sequence_length)."""
        from alphagenome_pytorch.model import MAX_SEQUENCE_LENGTH, SEQUENCE_LENGTH_MULTIPLE

        if seq_len <= _CANONICAL_WINDOW:
            return _CANONICAL_WINDOW
        window = ((seq_len + SEQUENCE_LENGTH_MULTIPLE - 1) // SEQUENCE_LENGTH_MULTIPLE) * SEQUENCE_LENGTH_MULTIPLE
        return min(window, MAX_SEQUENCE_LENGTH)

    @staticmethod
    def _subsample_1d(values: List[float], max_points: int = 500) -> List[float]:
        """Bin-average a long series down to at most `max_points` points."""
        n = len(values)
        if n <= max_points:
            return [float(v) for v in values]
        factor = -(-n // max_points)  # ceil division
        out = []
        for i in range(0, n, factor):
            chunk = values[i:i + factor]
            out.append(float(sum(chunk) / len(chunk)))
        return out

    def _summarize_simple_head(
        self,
        raw_out: Dict[str, Any],
        named_out: Any,
        head_name: str,
        cell_type: Optional[str],
        bin_start: int,
        bin_end: int,
    ) -> Dict[str, Any]:
        """Summarize a GenomeTracksHead-style output (atac/dnase/procap/cage/rna_seq/chip_tf/chip_histone)."""
        tensor = raw_out[head_name][128][0]  # (positions, raw_tracks) -- includes padding tracks
        track_names = None
        cell_type_filtered = False

        if named_out is not None and head_name in named_out.heads():
            head_view = named_out[head_name]
            if cell_type:
                try:
                    filtered = head_view.select(biosample_name=cell_type, allow_empty=True)
                    if filtered.num_tracks > 0:
                        head_view = filtered
                        cell_type_filtered = True
                except Exception:
                    pass
            ntt = head_view[128]
            tensor = ntt.tensor[0]  # padding stripped, real tracks only
            track_names = [t.track_name for t in ntt.tracks]

        total_positions = tensor.shape[0]
        crop = tensor[bin_start:bin_end] if bin_end > bin_start else tensor
        mean_per_position = crop.mean(dim=-1) if crop.shape[0] else crop.new_zeros(0)
        values = self._subsample_1d(mean_per_position.tolist(), max_points=500)

        per_track_mean = tensor.mean(dim=0)
        k = min(5, per_track_mean.shape[0])
        top_tracks = []
        if k > 0:
            top_vals, top_idx = per_track_mean.topk(k)
            for v, i in zip(top_vals.tolist(), top_idx.tolist()):
                name = track_names[i] if track_names else f"track_index_{i}"
                top_tracks.append({"track": name, "mean_value": v})

        return {
            "resolution_bp": 128,
            "num_positions_total": total_positions,
            "num_positions_returned": len(values),
            "num_tracks": int(tensor.shape[1]),
            "cell_type_filtered": cell_type_filtered,
            "values": values,
            "mean": float(tensor.mean()),
            "std": float(tensor.std()),
            "min": float(tensor.min()),
            "max": float(tensor.max()),
            "top_tracks": top_tracks,
        }

    @staticmethod
    def _summarize_contact_maps(raw_out: Dict[str, Any]) -> Dict[str, Any]:
        tensor = raw_out["contact_maps"][0]  # (64, 64, 28) -- no resolution dict for this head
        return {
            "shape": list(tensor.shape),
            "mean": float(tensor.mean()),
            "std": float(tensor.std()),
            "min": float(tensor.min()),
            "max": float(tensor.max()),
        }

    @staticmethod
    def _summarize_splice_sites(
        raw_out: Dict[str, Any], pad_left: int, seq_len: int, threshold: float = 0.5, max_sites: int = 50
    ) -> Dict[str, Any]:
        probs = raw_out["splice_sites"]["probs"][0]  # (positions, 5): D+, A+, D-, A-, none
        region = probs[pad_left:pad_left + seq_len, :4]  # exclude "none" class; input-region only
        if region.shape[0] == 0:
            return {"resolution_bp": 1, "threshold": threshold, "num_detected": 0, "sites": []}

        max_prob, max_class = region.max(dim=-1)
        hit_positions = (max_prob > threshold).nonzero(as_tuple=True)[0]

        sites = []
        for idx in hit_positions.tolist()[:max_sites]:
            sites.append({
                "position_in_input": idx,  # 0-based, relative to the caller's original sequence
                "class": _SPLICE_CLASSES[int(max_class[idx])],
                "probability": float(max_prob[idx]),
            })

        return {
            "resolution_bp": 1,
            "threshold": threshold,
            "num_detected": len(hit_positions),
            "num_detected_truncated": len(hit_positions) > max_sites,
            "sites": sites,
        }

    @staticmethod
    def _summarize_splice_junctions(raw_out: Dict[str, Any]) -> Dict[str, Any]:
        """Coarse summary only. pred_counts is (B, 512, 512, 734) float32 (~770MB) -- far
        too large to serialize; this reports shape + summary statistics, not the full matrix."""
        pred_counts = raw_out["splice_junctions"]["pred_counts"][0]
        return {
            "shape": list(pred_counts.shape),
            "mean": float(pred_counts.mean()),
            "max": float(pred_counts.max()),
            "note": (
                "Coarse summary only: the full pairwise junction-count tensor "
                f"({list(pred_counts.shape)}, ~{pred_counts.numel() * 4 / 1e6:.0f}MB) "
                "is not serialized."
            ),
        }

    @property
    def schema(self) -> Dict:
        return {
            "name": "predict_genomic_tracks",
            "description": (
                "Predict functional genomic tracks from DNA sequence using AlphaGenome, "
                "run as real local PyTorch inference (genomicsxai/alphagenome-pytorch port, "
                "open weights, no API key, no network calls). Returns predictions for gene "
                "expression, chromatin accessibility, TF binding, histone modifications, "
                "splicing, and chromatin contacts. Supports sequences up to 1 Mb (internally "
                "padded/rounded to the model's required window). Published in Nature 2026 by "
                "Google DeepMind."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": (
                            "DNA sequence (A, T, G, C, N). Maximum 1 Mb (1,000,000 bp). "
                            "For regulatory variant analysis, center the variant in the sequence. "
                            "Shorter sequences are automatically padded with N to the model's "
                            "required window; only positions covering your input are returned."
                        )
                    },
                    "tracks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Specific genomic tracks to predict. Available tracks: "
                            "gene_expression, chromatin_accessibility, transcription_initiation, "
                            "histone_modifications, tf_binding, chromatin_contacts, splice_sites, "
                            "splice_junctions. If not specified, returns all of the above EXCEPT "
                            "splice_junctions (its raw output is a large pairwise tensor, ~770MB, "
                            "and must be requested explicitly)."
                        ),
                        "default": None
                    },
                    "genome_build": {
                        "type": "string",
                        "description": (
                            "Reference genome build. Also selects the model's organism "
                            "embedding (hg38/hg19 -> human, mm10 -> mouse)."
                        ),
                        "enum": ["hg38", "hg19", "mm10"],
                        "default": "hg38"
                    },
                    "cell_type": {
                        "type": "string",
                        "description": (
                            "Optional cell type / biosample name for context-specific predictions "
                            "(matched against the model's built-in track metadata catalog, e.g. "
                            "'K562', 'GM12878'). If no tracks match, falls back to all tracks for "
                            "the head and reports cell_type_filtered=false."
                        ),
                        "default": None
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        tracks: Optional[List[str]] = None,
        genome_build: str = "hg38",
        cell_type: Optional[str] = None,
        track_types: Optional[List[str]] = None,
        genome_version: Optional[str] = None,
        **kwargs
    ) -> ToolResult:
        """
        Execute AlphaGenome prediction via real local PyTorch inference.

        Args:
            sequence: DNA sequence (A, T, G, C, N; max 1 Mb)
            tracks: Specific logical tracks to predict (None = default bundle, see schema)
            genome_build: Reference genome (hg38, hg19, mm10) -- also selects organism
            cell_type: Optional cell type / biosample name for context-specific predictions

        Returns:
            ToolResult with predicted genomic tracks computed by a real forward pass.
        """
        if track_types is not None and tracks is None:
            tracks = track_types
        if genome_version is not None:
            genome_build = genome_version

        # Uppercase and strip whitespace only. Unlike the old implementation, unknown
        # characters are NOT silently deleted (that would shift every downstream
        # coordinate); an explicit error is raised instead.
        sequence = re.sub(r"\s", "", sequence).upper()

        if len(sequence) < 100:
            return ToolResult(success=False, data=None, error="Sequence too short (minimum 100 bp for meaningful predictions)")
        if len(sequence) > 1_000_000:
            return ToolResult(success=False, data=None, error=f"Sequence too long ({len(sequence)} bp, max 1 Mb)")
        invalid_chars = sorted(set(sequence) - set("ACGTN"))
        if invalid_chars:
            return ToolResult(
                success=False, data=None,
                error=f"Sequence contains invalid characters {invalid_chars} (only A,C,G,T,N allowed)"
            )

        requested_logical = list(tracks) if tracks else list(_DEFAULT_LOGICAL_TRACKS)
        unknown_tracks = [t for t in requested_logical if t not in _LOGICAL_TRACK_TO_HEADS]
        if unknown_tracks:
            return ToolResult(
                success=False, data=None,
                error=f"Unknown track name(s): {unknown_tracks}. Available: {sorted(_LOGICAL_TRACK_TO_HEADS)}"
            )

        try:
            model = self._get_model()
        except FileNotFoundError as e:
            return ToolResult(success=False, data=None, error=str(e))
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"Failed to load AlphaGenome model: {e}")

        organism_index = _GENOME_BUILD_TO_ORGANISM.get(genome_build, 0)
        heads_needed = sorted({h for t in requested_logical for h in _LOGICAL_TRACK_TO_HEADS[t]})
        resolutions = (1, 128) if any(h in _HEADS_NEEDING_1BP for h in heads_needed) else (128,)

        window = self._compute_window(len(sequence))
        pad_left = (window - len(sequence)) // 2
        pad_right = window - len(sequence) - pad_left
        padded_seq = ("N" * pad_left) + sequence + ("N" * pad_right)

        try:
            import torch
            from alphagenome_pytorch.utils.sequence import sequence_to_onehot_tensor

            dna = sequence_to_onehot_tensor(padded_seq, device=self.device).unsqueeze(0)
            with torch.no_grad():
                raw_out = model.predict(
                    dna, organism_index=organism_index, named_outputs=False,
                    heads=tuple(heads_needed), resolutions=resolutions,
                )
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"AlphaGenome inference failed: {type(e).__name__}: {e}")

        named_out = None
        if any(h in _SIMPLE_HEADS for h in heads_needed):
            try:
                named_out = model.named_outputs(raw_out, organism=organism_index)
            except Exception:
                named_out = None  # fall back to raw (padded, unnamed) tracks below

        real_bin_start = pad_left // 128
        real_bin_end = -(-(pad_left + len(sequence)) // 128)  # ceil division

        predictions: Dict[str, Any] = {}
        for logical_name in requested_logical:
            per_head = {}
            for head_name in _LOGICAL_TRACK_TO_HEADS[logical_name]:
                if head_name not in raw_out:
                    continue  # e.g. splice heads dropped when resolutions didn't include 1bp
                if head_name in _SIMPLE_HEADS:
                    per_head[head_name] = self._summarize_simple_head(
                        raw_out, named_out, head_name, cell_type, real_bin_start, real_bin_end
                    )
                elif head_name == "contact_maps":
                    per_head[head_name] = self._summarize_contact_maps(raw_out)
                elif head_name == "splice_sites":
                    per_head[head_name] = self._summarize_splice_sites(raw_out, pad_left, len(sequence))
                elif head_name == "splice_junctions":
                    per_head[head_name] = self._summarize_splice_junctions(raw_out)
            if not per_head:
                continue
            predictions[logical_name] = per_head[next(iter(per_head))] if len(per_head) == 1 else per_head

        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "genome_build": genome_build,
                "predictions": predictions,
                "tracks_predicted": list(predictions.keys()),
                "metadata": {
                    "model_version": "alphagenome_pytorch (genomicsxai, local weights)",
                    "cell_type": cell_type,
                    "organism_index": organism_index,
                    "model_window_bp": window,
                    "pad_left_bp": pad_left,
                    "pad_right_bp": pad_right,
                    "resolutions_computed": list(resolutions),
                    "heads_computed": heads_needed,
                },
            },
            metadata={"backend": "alphagenome_pytorch", "device": self.device, "mock": False},
        )

    def mock_execute(
        self,
        sequence: str,
        tracks: Optional[List[str]] = None,
        genome_build: str = "hg38",
        cell_type: Optional[str] = None
    ) -> ToolResult:
        """
        Mock AlphaGenome execution for unit-test infrastructure only.

        Returns fabricated predictions shaped like real_execute's output. NEVER used
        by execute() in production -- see BioinformaticsTool.execute(), which always
        calls real_execute(). This method exists solely so test suites can exercise
        the tool without paying for model load + CPU inference.
        """
        import random

        sequence = re.sub(r"\s", "", sequence).upper()

        if len(sequence) < 100:
            return ToolResult(success=False, data=None, error="Sequence too short (minimum 100 bp)")
        if len(sequence) > 1_000_000:
            return ToolResult(success=False, data=None, error=f"Sequence too long ({len(sequence)} bp, max 1 Mb)")

        requested_tracks = tracks if tracks else list(_DEFAULT_LOGICAL_TRACKS)
        subsample_factor = max(1, len(sequence) // 500)
        num_predictions = max(1, len(sequence) // subsample_factor)

        predictions = {}
        for track in requested_tracks:
            predictions[track] = {
                "resolution_bp": 128,
                "num_positions_total": len(sequence),
                "num_positions_returned": num_predictions,
                "values": [random.uniform(0.1, 0.9) for _ in range(num_predictions)],
                "mean": 0.5, "std": 0.2, "min": 0.1, "max": 0.9,
                "top_tracks": [{"track": "mock_track", "mean_value": 0.5}],
            }

        return ToolResult(
            success=True,
            data={
                "sequence_length": len(sequence),
                "genome_build": genome_build,
                "predictions": predictions,
                "tracks_predicted": list(predictions.keys()),
                "metadata": {"model_version": "mock_v1", "cell_type": cell_type, "subsample_factor": subsample_factor},
            },
            metadata={"mock": True}
        )
