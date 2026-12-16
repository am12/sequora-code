"""
API key management for bioinformatics tools.

Handles:
- Loading API keys from ~/.keys/ directory
- Environment variable fallback
- Key validation
- Secure credential management
"""

import os
from pathlib import Path
from typing import Dict, Optional
import logging

import yaml

logger = logging.getLogger(__name__)


class APIKeyManager:
    """
    Manager for API keys used by bioinformatics tools.

    Keys are loaded from:
    1. ~/.keys/<service>.key files (primary)
    2. Environment variables (fallback)

    Supported services:
    - anthropic: Anthropic Claude API
    - openrouter: OpenRouter API
    - ncbi: NCBI E-utilities API key (optional but increases rate limits)
    - uniprot: UniProt API key (optional)
    - esm: ESM/Meta API key for structure prediction
    - alphafold: AlphaFold Server API key
    - cosmic: COSMIC database API key
    """

    # Mapping of service names to environment variable names
    ENV_VAR_MAP = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "ncbi": "NCBI_API_KEY",
        "uniprot": "UNIPROT_API_KEY",
        "esm": "ESM_API_KEY",
        "alphafold": "ALPHAFOLD_API_KEY",
        "cosmic": "COSMIC_API_KEY",
        "europmc": "EUROPMC_API_KEY",
    }

    # Legacy hardcoded mapping of MCP server names to required API keys.
    # Newer installations should prefer the dynamic servers.yaml config.
    LEGACY_SERVER_KEYS = {
        "sequence-similarity": ["ncbi"],
        "protein-annotation": ["uniprot"],
        "structural-prediction": ["esm", "alphafold"],
        "genomic-context": ["ncbi"],
        "domain-motif": [],  # Uses UniProt for InterProScan
        "clinical-variants": ["ncbi", "cosmic"],
        "literature-evidence": ["ncbi", "europmc"],
        "taxonomic-classification": ["ncbi"],
    }

    def __init__(self, keys_dir: str = "~/.keys"):
        """
        Args:
            keys_dir: Directory containing API key files
        """
        self.keys_dir = Path(keys_dir).expanduser()
        self._keys: Dict[str, str] = {}
        self._server_key_cache: Optional[Dict[str, list]] = None
        logger.info(f"APIKeyManager initialized with keys_dir: {self.keys_dir}")

    def _load_server_key_config(self) -> Dict[str, list]:
        """
        Load server -> key mapping from the current MCP config when available.

        Returns:
            Dict mapping server names to the union of required and optional keys.
        """
        if self._server_key_cache is not None:
            return self._server_key_cache

        config_path = Path(__file__).resolve().parents[1] / "config" / "servers.yaml"
        mapping: Dict[str, list] = {}

        try:
            if config_path.exists():
                with open(config_path, encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}

                for server_name, server_config in (config.get("servers") or {}).items():
                    required = list(server_config.get("required_keys") or [])
                    optional = list(server_config.get("optional_keys") or [])
                    mapping[server_name] = list(dict.fromkeys(required + optional))
        except Exception as e:
            logger.warning(f"Failed to load server key config from {config_path}: {e}")

        if not mapping:
            mapping = dict(self.LEGACY_SERVER_KEYS)

        self._server_key_cache = mapping
        return mapping

    def load_key(self, service: str) -> Optional[str]:
        """
        Load API key for a service.

        Tries in order:
        1. Cached key in memory
        2. Key file in ~/.keys/<service>.key
        3. Environment variable

        Args:
            service: Service name (e.g., 'anthropic', 'ncbi', 'uniprot')

        Returns:
            API key string, or None if not found
        """
        # Check cache
        if service in self._keys:
            logger.debug(f"Using cached API key for {service}")
            return self._keys[service]

        # Try key file
        key_file = self.keys_dir / f"{service}.key"
        if key_file.exists():
            try:
                key = key_file.read_text().strip()
                if key:
                    self._keys[service] = key
                    logger.info(f"Loaded API key for {service} from {key_file}")
                    return key
            except Exception as e:
                logger.warning(f"Failed to read key file {key_file}: {e}")

        # Try environment variable
        env_var = self.ENV_VAR_MAP.get(service, f"{service.upper()}_API_KEY")
        key = os.getenv(env_var)
        if key:
            key = key.strip()
            self._keys[service] = key
            logger.info(f"Loaded API key for {service} from environment variable {env_var}")
            return key

        # Not found
        logger.debug(f"No API key found for {service}")
        return None

    def require_key(self, service: str) -> str:
        """
        Load API key and raise exception if not found.

        Args:
            service: Service name

        Returns:
            API key string

        Raises:
            ValueError: If API key not found
        """
        key = self.load_key(service)
        if not key:
            raise ValueError(
                f"API key for {service} not found. "
                f"Please add {self.keys_dir}/{service}.key or set {self.ENV_VAR_MAP.get(service, f'{service.upper()}_API_KEY')}"
            )
        return key

    def has_key(self, service: str) -> bool:
        """
        Check if API key is available for a service.

        Args:
            service: Service name

        Returns:
            True if key is available
        """
        return self.load_key(service) is not None

    def get_keys_for_server(self, server_name: str) -> Dict[str, Optional[str]]:
        """
        Get all API keys needed for an MCP server.

        Args:
            server_name: MCP server name (e.g., 'protein-annotation')

        Returns:
            Dict mapping service names to API keys (or None if not available)
        """
        server_keys = self._load_server_key_config()
        required_services = server_keys.get(server_name, self.LEGACY_SERVER_KEYS.get(server_name, []))
        keys = {}

        for service in required_services:
            key = self.load_key(service)
            keys[service] = key
            if key:
                logger.debug(f"Server {server_name}: {service} key available")
            else:
                logger.warning(f"Server {server_name}: {service} key not found (optional)")

        return keys

    def validate_server_keys(self, server_name: str, required: bool = False) -> bool:
        """
        Validate that required API keys are available for a server.

        Args:
            server_name: MCP server name
            required: If True, raise exception if keys missing

        Returns:
            True if all keys available

        Raises:
            ValueError: If required=True and keys are missing
        """
        keys = self.get_keys_for_server(server_name)
        missing = [service for service, key in keys.items() if key is None]

        if missing:
            msg = f"Server {server_name} missing API keys: {', '.join(missing)}"
            if required:
                raise ValueError(msg)
            else:
                logger.warning(msg)
                return False

        logger.info(f"Server {server_name}: All API keys validated")
        return True

    def get_all_available_keys(self) -> Dict[str, str]:
        """
        Get all available API keys.

        Returns:
            Dict mapping service names to API keys
        """
        available = {}
        for service in self.ENV_VAR_MAP.keys():
            key = self.load_key(service)
            if key:
                available[service] = key

        logger.info(f"Found API keys for {len(available)} services")
        return available

    def clear_cache(self):
        """Clear cached API keys (e.g., for testing)."""
        self._keys.clear()
        logger.debug("Cleared API key cache")

    def __repr__(self) -> str:
        available = [service for service in self.ENV_VAR_MAP.keys() if self.has_key(service)]
        return f"APIKeyManager(keys_dir={self.keys_dir}, available={available})"


# Global instance (singleton pattern)
_global_manager: Optional[APIKeyManager] = None


def get_api_key_manager() -> APIKeyManager:
    """
    Get global APIKeyManager instance.

    Returns:
        Global APIKeyManager singleton
    """
    global _global_manager
    if _global_manager is None:
        _global_manager = APIKeyManager()
    return _global_manager


def load_key(service: str) -> Optional[str]:
    """
    Convenience function to load API key.

    Args:
        service: Service name

    Returns:
        API key or None
    """
    return get_api_key_manager().load_key(service)


def require_key(service: str) -> str:
    """
    Convenience function to require API key.

    Args:
        service: Service name

    Returns:
        API key

    Raises:
        ValueError: If key not found
    """
    return get_api_key_manager().require_key(service)
