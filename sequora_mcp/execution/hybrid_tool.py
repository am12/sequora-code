"""
Hybrid execution tool base class supporting API and SLURM execution.

Tools can execute via API (fast) with automatic fallback to SLURM (local compute)
when API is unavailable or rate-limited.
"""

from typing import Dict, Optional
from abc import abstractmethod
import asyncio
import logging

from sequora_mcp.paths import slurm_partition
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult

logger = logging.getLogger(__name__)


class HybridExecutionTool(BioinformaticsTool):
    """
    Base class for tools supporting both API and SLURM execution.

    Execution strategy:
    1. If prefer_api=True and API available -> try API first
    2. If API fails -> fallback to SLURM (if available)
    3. If prefer_api=False -> use SLURM directly
    4. If use_mock=True -> use mock execution (testing)
    """

    def __init__(
        self,
        use_mock: bool = False,
        prefer_api: bool = True,
        slurm_config: Optional[Dict] = None,
        **kwargs
    ):
        """
        Args:
            use_mock: Use mock execution for testing
            prefer_api: Try API execution first before SLURM
            slurm_config: SLURM job configuration (partition, cpus, mem, time)
            **kwargs: Tool-specific configuration
        """
        super().__init__(use_mock=use_mock, **kwargs)
        self.prefer_api = prefer_api
        self.slurm_config = slurm_config or {
            "partition": slurm_partition(),
            "cpus_per_task": 4,
            "mem": "16G",
            "time": "01:00:00"
        }

    def has_api_available(self) -> bool:
        """
        Check if API execution is available.

        Override in subclasses to check for API keys, network, etc.
        Default: assume API is available unless explicitly disabled.
        """
        return True

    def has_local_available(self) -> bool:
        """
        Check if local SLURM execution is available.

        Override in subclasses to check for local tools, databases, etc.
        Default: assume local execution is NOT available.
        """
        return False

    @abstractmethod
    async def api_execute(self, **kwargs) -> ToolResult:
        """
        Execute tool via external API.

        Must be implemented by tools supporting API execution.
        Raises:
            NotImplementedError: If tool doesn't support API execution
            Exception: If API call fails
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support API execution")

    @abstractmethod
    async def slurm_execute(self, **kwargs) -> ToolResult:
        """
        Execute tool via SLURM job submission.

        Must be implemented by tools supporting SLURM execution.
        Raises:
            NotImplementedError: If tool doesn't support SLURM execution
            Exception: If SLURM job fails
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not support SLURM execution")

    async def hybrid_execute(self, **kwargs) -> ToolResult:
        """
        Execute with API-first, SLURM fallback strategy.

        Strategy:
        1. If prefer_api and has_api -> try API
        2. If API fails or unavailable and has_local -> try SLURM
        3. If both fail -> return error

        Returns:
            ToolResult with execution results or error
        """
        errors = []

        # Strategy 1: Try API if preferred and available
        if self.prefer_api and self.has_api_available():
            try:
                logger.info(f"{self.__class__.__name__}: Attempting API execution")
                result = await self.api_execute(**kwargs)
                if result.success:
                    logger.info(f"{self.__class__.__name__}: API execution succeeded")
                    return result
                else:
                    errors.append(f"API execution failed: {result.error}")
                    logger.warning(f"{self.__class__.__name__}: {errors[-1]}")
            except NotImplementedError:
                errors.append("API execution not implemented")
                logger.debug(f"{self.__class__.__name__}: {errors[-1]}")
            except Exception as e:
                errors.append(f"API execution exception: {str(e)}")
                logger.warning(f"{self.__class__.__name__}: {errors[-1]}", exc_info=True)

        # Strategy 2: Fallback to SLURM if available
        if self.has_local_available():
            try:
                logger.info(f"{self.__class__.__name__}: Attempting SLURM execution")
                result = await self.slurm_execute(**kwargs)
                if result.success:
                    logger.info(f"{self.__class__.__name__}: SLURM execution succeeded")
                    return result
                else:
                    errors.append(f"SLURM execution failed: {result.error}")
                    logger.error(f"{self.__class__.__name__}: {errors[-1]}")
            except NotImplementedError:
                errors.append("SLURM execution not implemented")
                logger.debug(f"{self.__class__.__name__}: {errors[-1]}")
            except Exception as e:
                errors.append(f"SLURM execution exception: {str(e)}")
                logger.error(f"{self.__class__.__name__}: {errors[-1]}", exc_info=True)

        # Both strategies failed
        error_msg = "; ".join(errors) if errors else "No execution strategy available"
        logger.error(f"{self.__class__.__name__}: All execution strategies failed: {error_msg}")
        return ToolResult(
            success=False,
            data=None,
            error=f"Hybrid execution failed: {error_msg}"
        )

    async def real_execute(self, **kwargs) -> ToolResult:
        """
        Execute tool with hybrid strategy (async).

        This wraps the hybrid_execute for compatibility with
        the BioinformaticsTool.execute() interface.
        """
        try:
            # Directly await the async execution
            return await self.hybrid_execute(**kwargs)
        except Exception as e:
            logger.error(f"{self.__class__.__name__}: Execution failed: {str(e)}", exc_info=True)
            return ToolResult(
                success=False,
                data=None,
                error=f"Hybrid execution failed: {str(e)}"
            )

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}"
                f"(mock={self.use_mock}, prefer_api={self.prefer_api})")


class APIOnlyTool(HybridExecutionTool):
    """Tool that only supports API execution (no SLURM fallback)."""

    def __init__(self, use_mock: bool = False, **kwargs):
        super().__init__(use_mock=use_mock, prefer_api=True, **kwargs)

    def has_local_available(self) -> bool:
        """API-only tools don't support local execution."""
        return False

    async def slurm_execute(self, **kwargs) -> ToolResult:
        """Not supported for API-only tools."""
        return ToolResult(
            success=False,
            data=None,
            error="SLURM execution not supported for this tool"
        )


class SLURMOnlyTool(HybridExecutionTool):
    """Tool that only supports SLURM execution (no API)."""

    def __init__(self, use_mock: bool = False, slurm_config: Optional[Dict] = None, **kwargs):
        super().__init__(
            use_mock=use_mock,
            prefer_api=False,
            slurm_config=slurm_config,
            **kwargs
        )

    def has_api_available(self) -> bool:
        """SLURM-only tools don't support API execution."""
        return False

    def has_local_available(self) -> bool:
        """SLURM-only tools always have local execution available."""
        return True

    async def api_execute(self, **kwargs) -> ToolResult:
        """Not supported for SLURM-only tools."""
        return ToolResult(
            success=False,
            data=None,
            error="API execution not supported for this tool"
        )
