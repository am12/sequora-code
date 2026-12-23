"""API keys, read from the environment or from files in ~/.keys/."""
import os
from pathlib import Path

# Environment variable -> file in ~/.keys that may hold it instead.
KEY_FILES = {
    "ANTHROPIC_API_KEY": "anthropic.key",
    "NCBI_API_KEY": "ncbi.key",
    "OMIM_API_KEY": "omim.key",
    "BIOGRID_API_KEY": "biogrid.key",
}


def load_keys() -> None:
    """Copy keys from ~/.keys/<name>.key into the environment where they are not set."""
    for var, name in KEY_FILES.items():
        path = Path.home() / ".keys" / name
        if not os.environ.get(var, "").strip() and path.is_file():
            value = path.read_text().strip()
            if value:
                os.environ[var] = value
