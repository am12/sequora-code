"""
Where Sequora looks for its data, databases, model weights and helper tools.

Every location resolves in the same order:

1. the environment variable ``SEQUORA_<KEY>`` (for example ``SEQUORA_DATA_DIR``);
2. ``<key>`` in the site file, ``sequora_site.toml`` at the repository root or
   the file named by ``SEQUORA_SITE_CONFIG`` (start from
   ``sequora_site.example.toml``);
3. a default inside the repository, so a fresh clone runs without either.

Nothing in the code names a particular machine. Locations that only exist on
one cluster (shared model stores, separate conda envs, a Slurm partition)
belong in that machine's site file, which is gitignored.
"""

import logging
import os
import shutil
import sys
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _site() -> dict:
    path = Path(os.environ.get("SEQUORA_SITE_CONFIG", REPO_ROOT / "sequora_site.toml"))
    if not path.is_file():
        return {}
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def setting(key: str, default=None):
    """``SEQUORA_<KEY>`` if set, else the site file's ``key``, else ``default``."""
    value = os.environ.get("SEQUORA_" + key.upper())
    if value:
        return value
    return _site().get(key, default)


def _path(key: str, default: Optional[Path]) -> Optional[Path]:
    value = setting(key)
    if value is None:
        return default
    return Path(os.path.expandvars(os.path.expanduser(str(value))))


SEQUORA_HOME = _path("home", REPO_ROOT)
DATA_DIR = _path("data_dir", SEQUORA_HOME / "data")
MMSEQS_DB_DIR = _path("mmseqs_db_dir", SEQUORA_HOME / "mmseqs_databases")
MODELS_DIR = _path("models_dir", SEQUORA_HOME / "model_weights")
LOG_DIR = _path("log_dir", SEQUORA_HOME / "logs")
JOBS_DIR = _path("jobs_dir", SEQUORA_HOME / "slurm_jobs")

TORCH_HOME = _path("torch_home", MODELS_DIR / "torch_home")
OPENSPLICEAI_DIR = _path("openspliceai_dir", MODELS_DIR / "openspliceai")

# Tools whose bioconda builds conflict with the main environment run from
# their own env; unset means "whatever is on PATH".
AUGUSTUS_ENV = _path("augustus_env", None)
BUSCO_BIN = _path("busco_bin", None)
# A local InterProScan 5 (its interproscan.sh), the middle fallback of
# search_interpro_domains(sequence=...). Unset: the tool skips that step.
INTERPROSCAN = _path("interproscan", None)
# Directory holding Foldseek databases (pdb100, afdb50, ...), used only when the
# hosted Foldseek service is unreachable. Unset: that fallback is skipped.
FOLDSEEK_DB_DIR = _path("foldseek_db_dir", None)


def int_env(name: str, default: int) -> int:
    """``name`` parsed as an int, falling back to ``default`` if it is unusable.

    These knobs are read at import time, so a typo in one of them used to take
    down a whole tool server -- and with it every tool the server offers -- before
    anything could report why. A bad value now warns and uses the default.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger(__name__).warning(
            "%s=%r is not an integer; using %d", name, raw, default)
        return default


def env_bin(name: str) -> Optional[str]:
    """``name`` from the running interpreter's environment, if it is there.

    MCP servers are often launched by absolute interpreter path, which leaves
    that environment's ``bin/`` off PATH; this finds its binaries anyway.
    """
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else None


def find_binary(name: str, prefer_env: bool = False) -> Optional[str]:
    """Locate ``name`` on PATH or in the running environment.

    ``prefer_env`` checks the environment first, for tools whose PATH copy is
    known to be a stale or broken install.
    """
    if prefer_env:
        return env_bin(name) or shutil.which(name)
    return shutil.which(name) or env_bin(name)


def slurm_partition() -> Optional[str]:
    """Partition for jobs Sequora submits; ``None`` leaves it to the cluster."""
    return setting("slurm_partition")


def slurm_python() -> str:
    """Interpreter that Sequora's batch jobs run their Python steps with."""
    return str(setting("slurm_python", sys.executable))


SITE_SHELL = REPO_ROOT / "sequora_site.sh"


def slurm_env_setup() -> str:
    """Shell lines that give a batch job this process's environment.

    The ``slurm_env_setup`` setting wins; otherwise jobs source the repo's
    ``sequora_site.sh`` (shared with the experiment batch scripts) if there is
    one, and otherwise put the running interpreter's ``bin/`` on PATH.
    """
    if SITE_SHELL.is_file():
        default = f'source "{SITE_SHELL}"'
    else:
        default = f'export PATH="{Path(sys.executable).parent}:$PATH"'
    return str(setting("slurm_env_setup", default)).strip()


# Every SEQUORA_* variable above, for launchers that pass an explicit
# environment to child processes (see sequora/agent.py).
ENV_VARS = (
    "SEQUORA_SITE_CONFIG", "SEQUORA_HOME", "SEQUORA_DATA_DIR", "SEQUORA_MMSEQS_DB_DIR",
    "SEQUORA_MODELS_DIR", "SEQUORA_LOG_DIR", "SEQUORA_JOBS_DIR", "SEQUORA_TORCH_HOME",
    "SEQUORA_OPENSPLICEAI_DIR", "SEQUORA_AUGUSTUS_ENV", "SEQUORA_BUSCO_BIN",
    "SEQUORA_INTERPROSCAN", "SEQUORA_INTERPROSCAN_CPUS",
    "SEQUORA_FOLDSEEK_DB_DIR",
    "SEQUORA_SLURM_PARTITION", "SEQUORA_SLURM_PYTHON", "SEQUORA_SLURM_ENV_SETUP",
)
