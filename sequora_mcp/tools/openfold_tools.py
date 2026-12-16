"""
OpenFold: AlphaFold2 structure prediction via the trainable PyTorch reimplementation.

OpenFold (Ahdritz et al., Nature Methods 2024) is a faithful PyTorch port of
AlphaFold2 that loads DeepMind's released AF2 parameters directly. It sits
alongside the other two structure tools rather than replacing either:

  esmfold_structure    single-sequence, seconds, no MSA -- fastest, lowest ceiling
  alphafold_structure  retrieves a PRECOMPUTED AFDB model -- instant, but only
                       for sequences already in AlphaFold DB
  openfold_structure   runs AF2 inference HERE, on an MSA, for any sequence --
                       slowest, highest accuracy for novel sequences

The gap this closes: a designed, engineered, or non-model-organism sequence is
not in AFDB, and ESMFold's single-sequence accuracy degrades exactly where
evolutionary signal matters. OpenFold with a real MSA is the accurate option
for those.

MSA GENERATION SENDS THE QUERY OFF-CLUSTER. Per 2026-10-04 configuration, MSAs
come from ColabFold's hosted MMseqs2 service (api.colabfold.com), because no
local UniRef90/BFD alignment databases are built here. The query sequence is
transmitted to a third party. That is recorded in every result's
`metadata.msa_source` and stated in the tool description so it is visible in
agent traces -- it matters for sequences under review, and callers who cannot
accept it should set msa_mode="single_sequence" (much lower accuracy) or use
esmfold_structure instead.

Execution: GPU SLURM job preferred, in-process CPU fallback for short sequences.
AF2 inference on CPU is minutes-to-tens-of-minutes; on a GPU it is seconds.

Citations:
  Ahdritz et al. (2024) Nature Methods -- OpenFold
  Jumper et al. (2021) Nature -- AlphaFold2
  Mirdita et al. (2022) Nature Methods -- ColabFold / MMseqs2 MSA server
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from sequora_mcp.paths import DATA_DIR, JOBS_DIR, MODELS_DIR, TORCH_HOME, slurm_python
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult, run_async

SEQUORA_ROOT = Path(__file__).parent.parent.parent
OPENFOLD_PARAMS_DIR = MODELS_DIR / "openfold" / "params"
OPENFOLD_OUT_DIR = DATA_DIR / "openfold_structures"

COLABFOLD_API = "https://api.colabfold.com"

# AF2 model presets OpenFold can load. model_1 is the standard monomer model;
# the _ptm variants additionally emit predicted-TM and PAE, which is what makes
# a per-domain confidence readout possible.
_SUPPORTED_PRESETS = ("model_1", "model_1_ptm", "model_2_ptm", "model_3_ptm")


def _openfold_importable() -> bool:
    """
    Can openfold's model be imported in this interpreter?

    openfold unconditionally does importlib.import_module("attn_core_inplace_cuda")
    at the top of two modules. That compiled extension is built against a
    specific torch ABI, and the copy installed here was built against a
    different one -- it raises
    "undefined symbol: _ZNK3c1010TensorImpl15decref_pyobjectEv" against
    torch 2.6. The kernel is only a fused-attention fast path, so stubbing it
    (see _install_kernel_stub) lets the model run correctly, just without that
    optimization. Verified 2026-10-04: the 93.2M-parameter AlphaFold module
    builds and runs on CPU with the stub in place.
    """
    try:
        _install_kernel_stub()
        _install_biopython_shim()
        import openfold.model.model  # noqa: F401
        return True
    except Exception:
        return False


def _install_kernel_stub() -> None:
    """
    Pre-register a no-op `attn_core_inplace_cuda` so openfold can import.

    Deliberately does NOT try importing the real extension first. The copy
    installed here is built against a different torch ABI, and *attempting* the
    import is not a harmless failed probe: the partially-loaded .so links
    against torch's C++ API and leaves torch itself broken, so a later
    `import torch._export` dies with
    "module 'torch.fx.experimental.sym_node' has no attribute 'DynamicInt'"
    in the same process -- which presents as an OpenFold bug but is really
    collateral damage from the probe (diagnosed 2026-10-04: `import
    torch._export` succeeds in a fresh interpreter and fails only after the
    probe runs).

    The kernel is only a fused-attention optimization, so stubbing it costs
    speed, not correctness. On an environment where the extension is built
    against the installed torch (e.g. a GPU node with a matching build), set
    SEQUORA_OPENFOLD_USE_CUDA_KERNEL=1 to use the real one.
    """
    import types

    if "attn_core_inplace_cuda" in sys.modules:
        return

    if os.environ.get("SEQUORA_OPENFOLD_USE_CUDA_KERNEL") == "1":
        try:
            import attn_core_inplace_cuda  # noqa: F401
            return
        except Exception:
            pass  # fall through to the stub

    stub = types.ModuleType("attn_core_inplace_cuda")

    def forward_(tensor, _n_rows=None, _n_cols=None):
        """
        In-place softmax over the last dimension, in pure PyTorch.

        This is the real semantics of the fused kernel, not a placeholder.
        openfold calls `attn_core_inplace_cuda.forward_(a, rows, cols)` in
        exactly two places, and in both the surrounding non-fused branch does
        the identical computation out of place:

            model/structure_module.py:373   a = self.softmax(a)   # nn.Softmax(dim=-1)
            utils/kernel/attention_core.py  softmax over attention_logits[..., -1]

        So computing softmax(dim=-1) and writing it back in place is
        mathematically equivalent to the CUDA kernel; it is slower and uses
        more memory because it is unfused. The row/col arguments are the
        kernel's flattened-shape hints and carry no extra information.
        """
        import torch

        tensor.copy_(torch.softmax(tensor, dim=-1))
        return tensor

    def backward_(*_args, **_kwargs):
        # Only needed for training; this tool runs inference under no_grad.
        raise RuntimeError(
            "attn_core_inplace_cuda.backward_ is unavailable without the "
            "compiled kernel; OpenFold training is not supported here."
        )

    stub.forward_ = forward_
    stub.backward_ = backward_
    sys.modules["attn_core_inplace_cuda"] = stub


def _install_biopython_shim() -> None:
    """
    Restore `Bio.Data.SCOPData` for openfold on Biopython >= 1.80.

    openfold/data/mmcif_parsing.py does `from Bio.Data import SCOPData` at module
    scope and uses exactly one attribute, `SCOPData.protein_letters_3to1`.
    Biopython removed that module in 1.80 (this env has 1.87), so importing
    anything under openfold.data fails with
    "cannot import name 'SCOPData' from 'Bio.Data'" -- even though the mmCIF
    parser is never used on the sequence+MSA path this tool takes.

    The mapping lives on in Biopython as
    Bio.Data.PDBData.protein_letters_3to1_extended (1032 three-letter residue
    codes, including non-standard residues), so the shim is backed by real
    Biopython data rather than a hand-written table.
    """
    import types

    if "Bio.Data.SCOPData" in sys.modules:
        return
    try:
        from Bio.Data import SCOPData  # noqa: F401
        return  # old enough Biopython; nothing to do
    except ImportError:
        pass

    try:
        from Bio.Data import PDBData
    except ImportError:
        return  # no Biopython at all; let the original error surface

    mapping = getattr(PDBData, "protein_letters_3to1_extended", None)
    if mapping is None:
        return

    shim = types.ModuleType("Bio.Data.SCOPData")
    shim.protein_letters_3to1 = dict(mapping)
    sys.modules["Bio.Data.SCOPData"] = shim

    # `from Bio.Data import SCOPData` reads the attribute off the package, so
    # registering in sys.modules alone is not enough.
    import Bio.Data
    Bio.Data.SCOPData = shim


class _numpy_legacy_aliases:
    """
    Temporarily restore `np.object` / `np.bool` while openfold is imported.

    openfold/data/templates.py uses `np.object` (2x) and `np.bool` (1x) in its
    module-level TEMPLATE_FEATURES dtype table. NumPy removed those aliases in
    1.24 (this env has 1.26.4), so `import openfold.data.data_pipeline` -- which
    pulls in templates.py -- dies with "module 'numpy' has no attribute
    'object'", even though template-based modeling is not used on this tool's
    sequence+MSA path.

    Scoped as a context manager rather than set once at module load: leaving
    deprecated aliases on the global numpy module would change behavior for
    every other tool sharing this process (several of which do their own numpy
    work), and would mask the same deprecation elsewhere. Restores the previous
    state on exit, including removing attributes that did not exist before.
    """

    _ALIASES = {"object": object, "bool": bool}

    def __enter__(self):
        import numpy as np
        self._np = np
        self._previous = {}
        for name, value in self._ALIASES.items():
            self._previous[name] = getattr(np, name, _MISSING)
            if self._previous[name] is _MISSING:
                setattr(np, name, value)
        return self

    def __exit__(self, *exc):
        for name, prior in self._previous.items():
            if prior is _MISSING:
                try:
                    delattr(self._np, name)
                except AttributeError:
                    pass
            else:
                setattr(self._np, name, prior)
        return False


_MISSING = object()


def _params_available() -> List[str]:
    """AF2 parameter presets present on disk."""
    if not OPENFOLD_PARAMS_DIR.is_dir():
        return []
    found = []
    for npz in OPENFOLD_PARAMS_DIR.glob("params_*.npz"):
        found.append(npz.stem.replace("params_", ""))
    return sorted(found)


class OpenFoldTool(BioinformaticsTool):
    """AlphaFold2 inference via OpenFold, with ColabFold-generated MSAs."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "openfold_structure",
            "description": (
                "Predict a protein structure by running AlphaFold2 inference locally "
                "via OpenFold, using a real multiple-sequence alignment. Use this "
                "when accuracy matters for a sequence that is NOT in AlphaFold DB "
                "(designed/engineered proteins, non-model organisms) -- try "
                "alphafold_structure first for anything likely already in AFDB, and "
                "esmfold_structure when speed matters more than accuracy. Returns "
                "pLDDT, PAE and a PDB path. SLOW: a GPU SLURM job takes minutes; the "
                "CPU fallback takes tens of minutes. IMPORTANT: MSA generation sends "
                "the query sequence to ColabFold's external MMseqs2 service "
                "(api.colabfold.com), i.e. off this cluster to a third party. Set "
                "msa_mode='single_sequence' to keep the sequence local at a large "
                "accuracy cost."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single-letter amino acids)",
                    },
                    "model_preset": {
                        "type": "string",
                        "description": (
                            "AF2 model to run. The _ptm variants also return PAE and "
                            "predicted TM-score."
                        ),
                        "enum": list(_SUPPORTED_PRESETS),
                        "default": "model_1_ptm",
                    },
                    "msa_mode": {
                        "type": "string",
                        "description": (
                            "colabfold = fetch an MSA from ColabFold's hosted MMseqs2 "
                            "(accurate, but transmits the query off-cluster); "
                            "single_sequence = no MSA, nothing leaves the cluster, "
                            "substantially less accurate"
                        ),
                        "enum": ["colabfold", "single_sequence"],
                        "default": "colabfold",
                    },
                    "execution": {
                        "type": "string",
                        "description": (
                            "auto = GPU SLURM job, falling back to in-process CPU for "
                            "short sequences; gpu = always submit a GPU job; "
                            "cpu = always run in-process on CPU"
                        ),
                        "enum": ["auto", "gpu", "cpu"],
                        "default": "auto",
                    },
                },
                "required": ["sequence"],
            },
        }

    # Sequences at or below this length are cheap enough to fold in-process on
    # CPU when the scheduler is unavailable. Above it, CPU inference is slow
    # enough (tens of minutes, superlinear in length) that failing with a clear
    # message beats silently blocking an agent turn.
    CPU_LENGTH_LIMIT = 300

    def real_execute(
        self,
        sequence: str,
        model_preset: str = "model_1_ptm",
        msa_mode: str = "colabfold",
        execution: str = "auto",
        **kwargs,
    ) -> ToolResult:
        seq = re.sub(r"[^A-Za-z]", "", (sequence or "").upper())
        if len(seq) < 10:
            return ToolResult(
                success=False, data=None,
                error="Sequence too short (minimum 10 residues)",
            )
        if model_preset not in _SUPPORTED_PRESETS:
            return ToolResult(
                success=False, data=None,
                error=f"Unknown model_preset '{model_preset}'. "
                      f"Options: {list(_SUPPORTED_PRESETS)}",
            )

        available = _params_available()
        if not available:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"No AlphaFold2 parameters found in {OPENFOLD_PARAMS_DIR}. "
                    f"Download them with:\n"
                    f"  mkdir -p {OPENFOLD_PARAMS_DIR} && cd {OPENFOLD_PARAMS_DIR}/.. && \\\n"
                    f"  curl -LO https://storage.googleapis.com/alphafold/"
                    f"alphafold_params_2022-12-06.tar && \\\n"
                    f"  tar -xf alphafold_params_2022-12-06.tar -C params\n"
                    f"OpenFold loads DeepMind's released AF2 weights directly."
                ),
            )
        if model_preset not in available:
            return ToolResult(
                success=False, data=None,
                error=f"Parameters for '{model_preset}' not present. "
                      f"Available on disk: {available}",
            )

        if not _openfold_importable():
            return ToolResult(
                success=False, data=None,
                error=(
                    "openfold is installed but its model cannot be imported even "
                    "with the attention-kernel stub. Check that torch and openfold "
                    "are both present in this environment."
                ),
            )

        # --- MSA ---------------------------------------------------------
        a3m = f">query\n{seq}\n"
        msa_depth = 1
        if msa_mode == "colabfold":
            try:
                a3m = run_async(self._fetch_colabfold_msa(seq))
                msa_depth = sum(1 for ln in a3m.splitlines() if ln.startswith(">"))
            except Exception as e:
                return ToolResult(
                    success=False, data=None,
                    error=(
                        f"ColabFold MSA generation failed: {str(e)[:300]}. "
                        f"Retry, or use msa_mode='single_sequence' to fold without "
                        f"an MSA (lower accuracy, nothing leaves the cluster)."
                    ),
                )

        # --- execution path ----------------------------------------------
        OPENFOLD_OUT_DIR.mkdir(parents=True, exist_ok=True)

        gpu_here = self._gpu_visible()
        if execution == "cpu" or (execution == "auto" and gpu_here):
            # 'cpu' is explicit; in 'auto', a GPU already visible in-process
            # means there is no reason to queue a separate job.
            return self._run_inprocess(
                seq, a3m, model_preset, msa_mode, msa_depth,
                device="cuda" if gpu_here and execution != "cpu" else "cpu",
            )

        if execution == "gpu" or execution == "auto":
            result = self._run_slurm_gpu(seq, a3m, model_preset, msa_mode, msa_depth)
            if result.success or execution == "gpu":
                return result
            # auto: fall back to in-process CPU for short sequences
            if len(seq) <= self.CPU_LENGTH_LIMIT:
                cpu = self._run_inprocess(
                    seq, a3m, model_preset, msa_mode, msa_depth, device="cpu"
                )
                if cpu.success:
                    cpu.metadata = {**(cpu.metadata or {}),
                                    "slurm_fallback_reason": result.error}
                return cpu
            return ToolResult(
                success=False, data=None,
                error=(
                    f"GPU SLURM submission failed ({result.error}) and the sequence "
                    f"is {len(seq)} residues, above the {self.CPU_LENGTH_LIMIT}-residue "
                    f"CPU fallback limit. Resubmit when the GPU partition is "
                    f"available, or use esmfold_structure."
                ),
            )

        return ToolResult(success=False, data=None,
                          error=f"Unknown execution mode '{execution}'")

    # ------------------------------------------------------------------ MSA

    async def _fetch_colabfold_msa(self, sequence: str) -> str:
        """
        Fetch an MSA from ColabFold's hosted MMseqs2 service.

        Real documented endpoints (api.colabfold.com): POST /ticket/msa to
        submit, GET /ticket/{id} to poll until status == COMPLETE, GET
        /result/download/{id} for a tar.gz of the a3m alignments. This is the
        same service the ColabFold notebooks use.
        """
        async with httpx.AsyncClient(timeout=60.0) as client:
            submit = await client.post(
                f"{COLABFOLD_API}/ticket/msa",
                data={"q": f">query\n{sequence}", "mode": "env"},
                headers={"User-Agent": "sequora-openfold/1.0"},
            )
            submit.raise_for_status()
            payload = submit.json()
            ticket = payload.get("id")
            if not ticket:
                raise RuntimeError(f"no ticket id in response: {str(payload)[:200]}")

            deadline = time.monotonic() + 600
            interval = 5.0
            status = payload.get("status")
            while time.monotonic() < deadline:
                if status == "COMPLETE":
                    break
                if status in ("ERROR", "MAINTENANCE"):
                    raise RuntimeError(f"ColabFold MSA ticket {ticket} status {status}")
                await _async_sleep(interval)
                interval = min(interval * 1.3, 20.0)
                poll = await client.get(f"{COLABFOLD_API}/ticket/{ticket}")
                poll.raise_for_status()
                status = poll.json().get("status")
            else:
                raise RuntimeError(
                    f"ColabFold MSA ticket {ticket} did not complete within 600s"
                )

            dl = await client.get(
                f"{COLABFOLD_API}/result/download/{ticket}", timeout=180.0
            )
            dl.raise_for_status()

        return _extract_a3m(dl.content)

    # ------------------------------------------------------- execution paths

    @staticmethod
    def _gpu_visible() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _run_inprocess(
        self, seq: str, a3m: str, preset: str, msa_mode: str,
        msa_depth: int, device: str,
    ) -> ToolResult:
        if device == "cpu" and len(seq) > self.CPU_LENGTH_LIMIT:
            return ToolResult(
                success=False, data=None,
                error=(
                    f"Sequence is {len(seq)} residues; in-process CPU inference is "
                    f"capped at {self.CPU_LENGTH_LIMIT}. Use execution='gpu'."
                ),
            )
        with tempfile.TemporaryDirectory() as tmp:
            a3m_path = Path(tmp) / "query.a3m"
            a3m_path.write_text(a3m)
            out_pdb = OPENFOLD_OUT_DIR / f"openfold_{_seq_hash(seq)}_{preset}.pdb"
            try:
                data = _predict(
                    seq=seq, a3m_path=str(a3m_path), preset=preset,
                    params_dir=str(OPENFOLD_PARAMS_DIR), out_pdb=str(out_pdb),
                    device=device,
                )
            except Exception as e:
                return ToolResult(
                    success=False, data=None,
                    error=f"OpenFold inference failed on {device}: {str(e)[:400]}",
                )

        data.update({
            "msa_mode": msa_mode,
            "msa_depth": msa_depth,
            "model_preset": preset,
            "sequence_length": len(seq),
        })
        return ToolResult(
            success=True, data=data,
            metadata={
                "tool": "openfold",
                "execution": f"inprocess_{device}",
                "msa_source": (
                    "colabfold_api (query transmitted off-cluster)"
                    if msa_mode == "colabfold" else "none (single sequence)"
                ),
            },
        )

    def _run_slurm_gpu(
        self, seq: str, a3m: str, preset: str, msa_mode: str, msa_depth: int
    ) -> ToolResult:
        """
        Submit a GPU job that runs the same _predict() used in-process.

        Requests `-p gpu -G 1` explicitly: on this cluster a GPU job must name
        both a GPU count and a GPU partition, and `sh_part` is the way to check
        which partitions have them.
        """
        if not _which("sbatch"):
            return ToolResult(success=False, data=None,
                              error="sbatch not found; no scheduler available")

        job_root = JOBS_DIR / f"openfold_{_seq_hash(seq)}_{preset}"
        job_root.mkdir(parents=True, exist_ok=True)
        (job_root / "query.a3m").write_text(a3m)
        out_pdb = OPENFOLD_OUT_DIR / f"openfold_{_seq_hash(seq)}_{preset}.pdb"
        result_json = job_root / "result.json"

        runner = job_root / "run_openfold.py"
        runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {str(SEQUORA_ROOT)!r})\n"
            "from sequora_mcp.tools.openfold_tools import _predict\n"
            "data = _predict(\n"
            f"    seq={seq!r},\n"
            f"    a3m_path={str(job_root / 'query.a3m')!r},\n"
            f"    preset={preset!r},\n"
            f"    params_dir={str(OPENFOLD_PARAMS_DIR)!r},\n"
            f"    out_pdb={str(out_pdb)!r},\n"
            "    device='cuda',\n"
            ")\n"
            f"open({str(result_json)!r}, 'w').write(json.dumps(data))\n"
        )

        script = job_root / "job.sbatch"
        script.write_text(
            "#!/bin/bash\n"
            f"#SBATCH -J openfold_{_seq_hash(seq)}\n"
            "#SBATCH -p gpu\n"
            "#SBATCH -G 1\n"
            "#SBATCH --cpus-per-task=8\n"
            "#SBATCH --mem=64G\n"
            "#SBATCH --time=02:00:00\n"
            f"#SBATCH -o {job_root}/slurm.out\n"
            f"#SBATCH -e {job_root}/slurm.err\n"
            "\n"
            f'export TORCH_HOME="{TORCH_HOME}"\n'
            'mkdir -p "$TORCH_HOME"\n'
            f"{slurm_python()} "
            f"{runner}\n"
        )

        try:
            proc = subprocess.run(
                ["sbatch", str(script)], capture_output=True, text=True, timeout=120
            )
        except Exception as e:
            return ToolResult(success=False, data=None,
                              error=f"sbatch invocation failed: {str(e)[:200]}")
        if proc.returncode != 0:
            return ToolResult(
                success=False, data=None,
                error=f"sbatch rejected the job: {(proc.stderr or '').strip()[:300]}",
            )

        m = re.search(r"(\d+)", proc.stdout or "")
        job_id = m.group(1) if m else "?"

        # Poll for the result file. Interval starts at 20s: the scheduler rule
        # of thumb on this cluster is no tighter than ~60s between status
        # checks, and a queued GPU job can wait minutes.
        deadline = time.monotonic() + 7200
        interval = 20.0
        while time.monotonic() < deadline:
            time.sleep(interval)
            interval = min(interval * 1.2, 60.0)
            if result_json.exists():
                try:
                    data = json.loads(result_json.read_text())
                except Exception:
                    continue
                data.update({
                    "msa_mode": msa_mode, "msa_depth": msa_depth,
                    "model_preset": preset, "sequence_length": len(seq),
                })
                return ToolResult(
                    success=True, data=data,
                    metadata={
                        "tool": "openfold", "execution": "slurm_gpu",
                        "slurm_job_id": job_id,
                        "msa_source": (
                            "colabfold_api (query transmitted off-cluster)"
                            if msa_mode == "colabfold" else "none (single sequence)"
                        ),
                    },
                )
            state = _job_state(job_id)
            if state in ("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"):
                err = ""
                errf = job_root / "slurm.err"
                if errf.exists():
                    err = errf.read_text()[-500:]
                return ToolResult(
                    success=False, data=None,
                    error=f"OpenFold GPU job {job_id} ended {state}. {err}",
                )

        return ToolResult(
            success=False, data=None,
            error=f"OpenFold GPU job {job_id} did not finish within 2h; "
                  f"check `squeue -j {job_id}` and {job_root}",
        )


# --------------------------------------------------------------- helpers


def _seq_hash(seq: str) -> str:
    import hashlib
    return hashlib.md5(seq.encode()).hexdigest()[:12]


def _which(name: str) -> Optional[str]:
    import shutil
    return shutil.which(name)


def _job_state(job_id: str) -> str:
    try:
        p = subprocess.run(
            ["sacct", "-j", job_id, "-n", "-o", "State", "--parsable2"],
            capture_output=True, text=True, timeout=30,
        )
        states = [s.strip() for s in (p.stdout or "").splitlines() if s.strip()]
        return states[0].split()[0] if states else "UNKNOWN"
    except Exception:
        return "UNKNOWN"


async def _async_sleep(seconds: float) -> None:
    import asyncio
    await asyncio.sleep(seconds)


def _extract_a3m(tar_bytes: bytes) -> str:
    """Pull the a3m alignment out of ColabFold's result tarball."""
    import io
    import tarfile

    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".a3m")]
        if not members:
            raise RuntimeError(
                f"no .a3m in ColabFold result (members: "
                f"{[m.name for m in tf.getmembers()][:5]})"
            )
        # uniref.a3m is the primary alignment; prefer it when several are present.
        members.sort(key=lambda m: (0 if "uniref" in m.name else 1, m.name))
        fh = tf.extractfile(members[0])
        if fh is None:
            raise RuntimeError(f"could not read {members[0].name}")
        return fh.read().decode("utf-8", errors="replace")


def _parse_a3m(a3m: str, max_seqs: int = 512) -> List[str]:
    """
    a3m -> aligned sequence strings, lowercase insertions removed.

    a3m encodes insertions relative to the query as lowercase letters; AF2's
    feature pipeline wants fixed-width alignment rows, so those columns are
    dropped (standard a3m -> aligned-FASTA handling).
    """
    seqs: List[str] = []
    cur: List[str] = []
    for line in a3m.splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
            if len(seqs) >= max_seqs:
                break
        elif line.strip():
            cur.append(line.strip())
    if cur and len(seqs) < max_seqs:
        seqs.append("".join(cur))
    return [re.sub(r"[a-z]", "", s) for s in seqs if s]


def _predict(
    seq: str, a3m_path: str, preset: str, params_dir: str,
    out_pdb: str, device: str = "cpu",
) -> Dict:
    """
    Run OpenFold inference and write a PDB. Importable standalone so the SLURM
    job script can call exactly the same code path as the in-process run.
    """
    _install_kernel_stub()
    _install_biopython_shim()

    import numpy as np
    import torch
    with _numpy_legacy_aliases():
        from openfold.config import model_config
        from openfold.model.model import AlphaFold
        from openfold.data import data_pipeline, feature_pipeline
        from openfold.np import protein, residue_constants
        from openfold.utils.import_weights import import_jax_weights_

    cfg = model_config(preset, train=False, low_prec=(device == "cuda"))

    # Build and load weights with templates ENABLED, then switch to MSA-only.
    #
    # Templates require template_* features (template_aatype,
    # template_all_atom_positions, ...) that only a structure search against
    # PDB70/PDB-mmCIF can produce, and no template database is configured here.
    # MSA-only is a real, standard AF2 mode, so templates are turned off -- but
    # the sequencing of that is genuinely tricky and cost two wrong attempts:
    #
    #  * Disabling before construction skips the template submodules, and then
    #    import_jax_weights_ -> generate_translation_dict unconditionally reads
    #    model.template_pair_stack.blocks (the released .npz always carries
    #    template weights), failing with
    #    "'AlphaFold' object has no attribute 'template_pair_stack'".
    #  * Disabling only cfg.model.template.enabled does not help either:
    #    openfold/config.py:197 defines `templates_enabled` as a single
    #    mlc.FieldReference SHARED by both cfg.data.common.use_templates
    #    (line 301) and cfg.model.template.enabled (line 441), so touching
    #    either one flips both.
    #
    # Correct order: construct and load weights while enabled, then flip the
    # shared reference before features are built. The template submodules then
    # exist (harmlessly unused), the feature pipeline stops demanding template
    # inputs, and forward() -- which re-reads self.config.template.enabled at
    # call time -- skips the template branch.
    model = AlphaFold(cfg)
    model.eval()

    npz = Path(params_dir) / f"params_{preset}.npz"
    if not npz.exists():
        raise FileNotFoundError(f"missing AF2 parameters: {npz}")
    import_jax_weights_(model, str(npz), version=preset)

    cfg.data.common.use_templates = False
    cfg.data.common.use_template_torsion_angles = False

    model = model.to(device)

    msa = _parse_a3m(Path(a3m_path).read_text())
    if not msa or msa[0].replace("-", "") != seq:
        # Always keep the query as row 0 with no gaps; a mismatched first row
        # would silently shift every downstream feature.
        msa = [seq] + [m for m in msa if len(m) == len(seq)]
    msa = [m for m in msa if len(m) == len(seq)] or [seq]

    deletion_matrix = [[0] * len(seq) for _ in msa]
    feats = {
        **data_pipeline.make_sequence_features(seq, "query", len(seq)),
        **data_pipeline.make_msa_features([msa], [deletion_matrix]),
    }

    fp = feature_pipeline.FeaturePipeline(cfg.data)
    processed = fp.process_features(feats, mode="predict")
    processed = {
        k: (v.to(device) if torch.is_tensor(v) else v) for k, v in processed.items()
    }

    with torch.no_grad():
        out = model(processed)

    out = {k: (v.cpu().numpy() if torch.is_tensor(v) else v) for k, v in out.items()}

    # Drop the recycling dimension from the input features before building a
    # structure. FeaturePipeline(mode="predict") stacks `num_recycle` copies of
    # every feature along the LAST axis, and protein.from_prediction indexes
    # features as plain per-residue arrays -- passing them with the recycling
    # axis still attached fails with "only integer scalar arrays can be
    # converted to a scalar index". OpenFold's own run_pretrained_openfold.py
    # does exactly this (`tensor_tree_map(lambda x: np.array(x[..., -1].cpu()),
    # batch)`), taking the final recycling iteration, which is the one the
    # reported coordinates correspond to.
    processed = {
        k: (v[..., -1].cpu().numpy() if torch.is_tensor(v) and v.ndim > 0
            else (v.cpu().numpy() if torch.is_tensor(v) else v))
        for k, v in processed.items()
    }

    plddt = out["plddt"]
    b_factors = np.repeat(
        plddt[..., None], residue_constants.atom_type_num, axis=-1
    )
    unrelaxed = protein.from_prediction(
        features=processed, result=out, b_factors=b_factors
    )
    pdb_str = protein.to_pdb(unrelaxed)
    Path(out_pdb).parent.mkdir(parents=True, exist_ok=True)
    Path(out_pdb).write_text(pdb_str)

    data: Dict = {
        "pdb_path": str(out_pdb),
        "mean_plddt": round(float(np.mean(plddt)), 2),
        "min_plddt": round(float(np.min(plddt)), 2),
        "max_plddt": round(float(np.max(plddt)), 2),
        "plddt_scores": [round(float(x), 2) for x in np.asarray(plddt).tolist()],
        "method": f"OpenFold/{preset}",
        "device": device,
    }
    if "predicted_aligned_error" in out:
        pae = np.asarray(out["predicted_aligned_error"])
        data["mean_pae"] = round(float(np.mean(pae)), 2)
    if "predicted_tm_score" in out:
        data["predicted_tm_score"] = round(float(out["predicted_tm_score"]), 4)
    return data
