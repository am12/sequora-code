"""
Rate limiting for API calls to bioinformatics services.

Implements token bucket algorithm to respect API rate limits:
- NCBI E-utilities: 3 req/s (10 req/s with API key)
- UniProt/QuickGO: 5 req/s
- EBI InterProScan: 1 req/s
- Local tools: No limit
"""

import time
import asyncio
from collections import defaultdict, deque
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter for API calls.

    Features:
    - Per-service rate limiting
    - Async/await support
    - Request history tracking
    - Statistics and monitoring
    """

    # Default rate limits (requests per second)
    DEFAULT_LIMITS = {
        "ncbi": 3.0,              # NCBI E-utilities (no API key)
        "ncbi_with_key": 10.0,    # NCBI E-utilities (with API key)
        "uniprot": 5.0,           # UniProt REST API
        "quickgo": 5.0,           # QuickGO API
        "interpro": 1.0,          # EBI InterProScan
        "esm": 2.0,               # ESM/Meta API
        "alphafold": 1.0,         # AlphaFold Server API
        "cosmic": 3.0,            # COSMIC REST API
        "europmc": 5.0,           # Europe PMC API
    }

    def __init__(self, rate_limits: Optional[Dict[str, float]] = None):
        """
        Args:
            rate_limits: Custom rate limits (requests per second) per service
        """
        self.rate_limits = {**self.DEFAULT_LIMITS}
        if rate_limits:
            self.rate_limits.update(rate_limits)

        # Last call timestamp per service
        self.last_call: Dict[str, float] = defaultdict(float)

        # Call history for statistics (last 100 calls per service)
        self.call_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))

        # Total calls per service
        self.total_calls: Dict[str, int] = defaultdict(int)

        logger.info(f"RateLimiter initialized with limits: {self.rate_limits}")

    def _get_interval(self, service: str) -> float:
        """
        Get minimum interval between requests for a service.

        Args:
            service: Service name

        Returns:
            Minimum interval in seconds
        """
        rate = self.rate_limits.get(service, 3.0)  # Default 3 req/s
        return 1.0 / rate

    async def acquire(self, service: str):
        """
        Acquire permission to make an API call.

        This will block (sleep) if the rate limit would be exceeded.

        Args:
            service: Service name (e.g., 'ncbi', 'uniprot')
        """
        now = time.time()
        elapsed = now - self.last_call[service]
        interval = self._get_interval(service)

        if elapsed < interval:
            wait_time = interval - elapsed
            logger.debug(f"Rate limit: waiting {wait_time:.3f}s for {service}")
            await asyncio.sleep(wait_time)

        # Update tracking
        self.last_call[service] = time.time()
        self.call_history[service].append(time.time())
        self.total_calls[service] += 1

        logger.debug(f"Rate limit: acquired for {service} (total: {self.total_calls[service]})")

    def acquire_sync(self, service: str):
        """
        Synchronous version of acquire (for non-async code).

        Args:
            service: Service name
        """
        now = time.time()
        elapsed = now - self.last_call[service]
        interval = self._get_interval(service)

        if elapsed < interval:
            wait_time = interval - elapsed
            logger.debug(f"Rate limit: waiting {wait_time:.3f}s for {service}")
            time.sleep(wait_time)

        # Update tracking
        self.last_call[service] = time.time()
        self.call_history[service].append(time.time())
        self.total_calls[service] += 1

        logger.debug(f"Rate limit: acquired for {service} (total: {self.total_calls[service]})")

    def get_stats(self, service: str, window: float = 60.0) -> Dict:
        """
        Get rate limiting statistics for a service.

        Args:
            service: Service name
            window: Time window in seconds for rate calculation (default: 60s)

        Returns:
            Dict with statistics
        """
        history = list(self.call_history[service])
        if not history:
            return {
                "service": service,
                "total_calls": 0,
                "recent_calls": 0,
                "current_rate": 0.0,
                "limit": self.rate_limits.get(service, 3.0),
                "last_call": None
            }

        # Count recent calls within window
        cutoff = time.time() - window
        recent = [t for t in history if t > cutoff]

        return {
            "service": service,
            "total_calls": self.total_calls[service],
            "recent_calls": len(recent),
            "current_rate": len(recent) / window,
            "limit": self.rate_limits.get(service, 3.0),
            "last_call": history[-1] if history else None,
            "time_since_last": time.time() - history[-1] if history else None
        }

    def get_all_stats(self, window: float = 60.0) -> Dict[str, Dict]:
        """
        Get statistics for all services.

        Args:
            window: Time window in seconds

        Returns:
            Dict mapping service names to statistics
        """
        stats = {}
        for service in set(list(self.last_call.keys()) + list(self.rate_limits.keys())):
            stats[service] = self.get_stats(service, window)

        return stats

    def reset(self, service: Optional[str] = None):
        """
        Reset rate limiter state.

        Args:
            service: Service to reset, or None to reset all
        """
        if service:
            self.last_call[service] = 0.0
            self.call_history[service].clear()
            self.total_calls[service] = 0
            logger.info(f"Reset rate limiter for {service}")
        else:
            self.last_call.clear()
            self.call_history.clear()
            self.total_calls.clear()
            logger.info("Reset rate limiter for all services")

    def set_limit(self, service: str, rate: float):
        """
        Update rate limit for a service.

        Args:
            service: Service name
            rate: New rate limit (requests per second)
        """
        old_rate = self.rate_limits.get(service)
        self.rate_limits[service] = rate
        logger.info(f"Updated rate limit for {service}: {old_rate} -> {rate} req/s")

    def __repr__(self) -> str:
        active_services = len([s for s in self.total_calls.values() if s > 0])
        total = sum(self.total_calls.values())
        return f"RateLimiter(services={active_services}, total_calls={total})"


# Global instance (singleton pattern)
_global_limiter: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """
    Get global RateLimiter instance.

    Returns:
        Global RateLimiter singleton
    """
    global _global_limiter
    if _global_limiter is None:
        _global_limiter = RateLimiter()
    return _global_limiter


async def acquire(service: str):
    """
    Convenience function to acquire rate limit permission.

    Args:
        service: Service name
    """
    await get_rate_limiter().acquire(service)


def acquire_sync(service: str):
    """
    Convenience function to acquire rate limit permission (synchronous).

    Args:
        service: Service name
    """
    get_rate_limiter().acquire_sync(service)


class RateLimitedClient:
    """
    HTTP client wrapper with automatic rate limiting.

    Example:
        async with RateLimitedClient('ncbi') as client:
            response = await client.get('https://eutils.ncbi.nlm.nih.gov/...')
    """

    def __init__(self, service: str, limiter: Optional[RateLimiter] = None):
        """
        Args:
            service: Service name for rate limiting
            limiter: RateLimiter instance (default: global limiter)
        """
        self.service = service
        self.limiter = limiter or get_rate_limiter()

    async def __aenter__(self):
        """Enter async context."""
        import httpx
        self.client = httpx.AsyncClient()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context."""
        await self.client.aclose()

    async def get(self, url: str, **kwargs):
        """
        GET request with rate limiting.

        Args:
            url: URL to request
            **kwargs: Additional arguments for httpx.get()

        Returns:
            httpx.Response
        """
        await self.limiter.acquire(self.service)
        return await self.client.get(url, **kwargs)

    async def post(self, url: str, **kwargs):
        """
        POST request with rate limiting.

        Args:
            url: URL to request
            **kwargs: Additional arguments for httpx.post()

        Returns:
            httpx.Response
        """
        await self.limiter.acquire(self.service)
        return await self.client.post(url, **kwargs)
