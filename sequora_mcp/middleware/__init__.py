"""
Middleware for MCP servers.

Provides:
- APIKeyManager: API credential management
- RateLimiter: Rate limiting for API calls
- Authentication and rate limiting utilities
"""

from .auth import (
    APIKeyManager,
    get_api_key_manager,
    load_key,
    require_key
)
from .rate_limiter import (
    RateLimiter,
    get_rate_limiter,
    acquire,
    acquire_sync,
    RateLimitedClient
)

__all__ = [
    "APIKeyManager",
    "get_api_key_manager",
    "load_key",
    "require_key",
    "RateLimiter",
    "get_rate_limiter",
    "acquire",
    "acquire_sync",
    "RateLimitedClient",
]
