"""
Base classes for bioinformatics tools.

All tools inherit from BioinformaticsTool and implement:
- schema: Anthropic tool schema for Claude
- real_execute: Actual API implementation
- mock_execute: Mock implementation for testing
"""

import asyncio
from typing import Any, Coroutine, Dict, List, Optional, TypeVar
from dataclasses import dataclass
from abc import ABC, abstractmethod

T = TypeVar('T')


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """
    Run an async coroutine in a way that works both:
    - When called from sync code (no event loop): uses asyncio.run()
    - When called from async context (existing event loop): runs in current loop

    This is needed because MCP servers run in an event loop, but tools
    use asyncio.run() which fails with "cannot be called from a running event loop".

    Args:
        coro: Coroutine to execute

    Returns:
        Result of the coroutine
    """
    try:
        # Try to get the running loop
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop - safe to use asyncio.run()
        return asyncio.run(coro)

    # We're in an async context - need to run in the existing loop
    # Create a new task and run it
    import concurrent.futures

    # Use a thread pool to run the coroutine
    # This avoids nested event loop issues
    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result(timeout=300)  # 5 minute timeout


@dataclass
class ToolResult:
    """Result from a tool execution."""
    success: bool
    data: Any                       # Tool-specific output
    error: Optional[str] = None
    metadata: Optional[Dict] = None

    def __post_init__(self):
        """Validate result."""
        if not self.success and self.error is None:
            self.error = "Tool failed with no error message"


class BioinformaticsTool(ABC):
    """
    Base class for bioinformatics tools.

    Each tool:
    1. Defines a schema for Claude (Anthropic tool format)
    2. Implements real_execute for actual API calls
    3. Implements mock_execute for testing
    4. Provides execute() that chooses real vs mock
    """

    def __init__(self, **kwargs):
        """
        Args:
            **kwargs: Tool-specific configuration
        """
        self.config = kwargs

    @property
    @abstractmethod
    def schema(self) -> Dict:
        """
        Return Anthropic tool schema for Claude.

        Format:
        {
            "name": "tool_name",
            "description": "What this tool does",
            "input_schema": {
                "type": "object",
                "properties": {
                    "param1": {"type": "string", "description": "..."},
                    "param2": {"type": "integer", "description": "..."}
                },
                "required": ["param1"]
            }
        }
        """
        pass

    @abstractmethod
    def real_execute(self, **kwargs) -> ToolResult:
        """
        Execute tool with real API calls or binaries.

        Must be implemented by each tool.
        """
        pass

    def execute(self, **kwargs) -> ToolResult:
        """
        Execute the tool with real data (no mocks).

        Args:
            **kwargs: Parameters matching the tool's input schema

        Returns:
            ToolResult with success status and data
        """
        import asyncio
        import inspect

        try:
            result = self.real_execute(**kwargs)
            # Check if real_execute returned a coroutine (async)
            if inspect.iscoroutine(result):
                # Run the coroutine to completion
                try:
                    loop = asyncio.get_event_loop()
                except RuntimeError:
                    # No event loop in current thread
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                if loop.is_running():
                    # Event loop already running - we need to use run_coroutine_threadsafe
                    # But since we're in sync context, we can't await
                    # Create a new event loop in thread
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(asyncio.run, result)
                        return future.result()
                else:
                    # Event loop not running - safe to run
                    return loop.run_until_complete(result)
            else:
                # Synchronous result
                return result
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Tool execution failed: {type(e).__name__}: {e}"
            )

    def __str__(self) -> str:
        return f"{self.__class__.__name__}()"


class ToolRegistry:
    """Registry for managing bioinformatics tools."""

    _tools: Dict[str, BioinformaticsTool] = {}

    @classmethod
    def register(cls, tool: BioinformaticsTool):
        """Register a tool instance."""
        cls._tools[tool.schema["name"]] = tool

    @classmethod
    def get(cls, name: str) -> Optional[BioinformaticsTool]:
        """Get tool by name."""
        return cls._tools.get(name)

    @classmethod
    def get_all_schemas(cls) -> List[Dict]:
        """Get schemas for all registered tools."""
        return [tool.schema for tool in cls._tools.values()]

    @classmethod
    def clear(cls):
        """Clear all registered tools."""
        cls._tools.clear()
