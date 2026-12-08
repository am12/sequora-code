"""
MCP client for connecting Claude Agent SDK to MCP servers.

Integrates with the Anthropic SDK to enable tool calling via MCP protocol.
"""

import os
import sys
import ast
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logging.warning("MCP SDK not available. Install with: pip install mcp")

from .config import load_config
from sequora_mcp.middleware.auth import APIKeyManager

logger = logging.getLogger(__name__)


class SequoraMCPClient:
    """
    MCP client for Sequora bioinformatics servers.

    Connects to domain-organized MCP servers via stdio and exposes their tools
    to the Claude Agent SDK in Anthropic-compatible format.

    Features:
    - Async server connections via stdio transport
    - Tool schema conversion (MCP → Anthropic format)
    - Tool call routing to appropriate servers
    - Automatic API key injection
    - Connection pooling and lifecycle management
    """

    def __init__(
        self,
        server_configs: Optional[Dict] = None,
        keys_dir: str = "~/.keys"
    ):
        """
        Args:
            server_configs: Server configuration dict (default: load from servers.yaml)
            keys_dir: Directory containing API key files
        """
        if not MCP_AVAILABLE:
            raise ImportError(
                "MCP SDK not installed. Install with: pip install mcp fastmcp"
            )

        self.server_configs = server_configs or self._load_server_configs()
        self.api_key_manager = APIKeyManager(keys_dir=keys_dir)

        # Server connections
        self.sessions: Dict[str, ClientSession] = {}
        self.servers: Dict[str, Dict] = {}

        # Connected flag
        self._connected = False

        logger.info(f"SequoraMCPClient initialized with {len(self.server_configs)} servers")

    def _load_server_configs(self) -> Dict:
        """Load server configurations from servers.yaml."""
        try:
            config_path = Path(__file__).parent.parent / "sequora_mcp" / "config" / "servers.yaml"

            if not config_path.exists():
                logger.warning(f"Server config not found: {config_path}")
                return {}

            import yaml
            with open(config_path) as f:
                config = yaml.safe_load(f)

            return config.get("servers", {})

        except Exception as e:
            logger.error(f"Failed to load server configs: {e}")
            return {}

    async def connect_servers(self, server_names: Optional[List[str]] = None):
        """
        Connect to MCP servers.

        Args:
            server_names: List of server names to connect, or None for all servers
        """
        if self._connected:
            logger.warning("Servers already connected")
            return

        # Determine which servers to connect
        if server_names is None:
            server_names = list(self.server_configs.keys())

        logger.info(f"Connecting to {len(server_names)} MCP servers...")

        # Connect to each server
        for server_name in server_names:
            try:
                await self._connect_server(server_name)
            except Exception as e:
                logger.error(f"Failed to connect to {server_name}: {e}", exc_info=True)
                continue

        self._connected = True
        logger.info(f"Connected to {len(self.sessions)} servers successfully")

    async def _connect_server(self, server_name: str):
        """Connect to a single MCP server."""
        config = self.server_configs.get(server_name)
        if not config:
            raise ValueError(f"No configuration found for server: {server_name}")

        # Get API keys for this server
        api_keys = self.api_key_manager.get_keys_for_server(server_name)

        # Build environment with API keys
        env = os.environ.copy()

        # Ensure PYTHONPATH includes sequora root (critical for MCP servers to import sequora_mcp)
        sequora_root = str(Path(__file__).parent.parent.absolute())
        current_pythonpath = env.get("PYTHONPATH", "")
        if sequora_root not in current_pythonpath:
            env["PYTHONPATH"] = f"{sequora_root}:{current_pythonpath}" if current_pythonpath else sequora_root
            logger.debug(f"Added sequora root to PYTHONPATH: {sequora_root}")

        # Add Anthropic key (always available in environment)
        if "ANTHROPIC_API_KEY" not in env:
            logger.warning("ANTHROPIC_API_KEY not found in environment")

        # Add service-specific API keys
        for service, key in api_keys.items():
            if key:
                env_var = f"{service.upper()}_API_KEY"
                env[env_var] = key
                logger.debug(f"Added API key for {service}")

        # Create server parameters
        # Use the current Python interpreter to ensure conda environment is inherited
        module = config["module"]
        python_executable = sys.executable
        logger.debug(f"Using Python interpreter: {python_executable}")

        server_params = StdioServerParameters(
            command=python_executable,
            args=["-m", module],
            env=env
        )

        logger.info(f"Starting MCP server: {server_name} ({module})")

        # Connect via stdio - store context manager for proper cleanup
        stdio_transport = stdio_client(server_params)

        try:
            # Enter the stdio client context - this starts the server process
            streams = await stdio_transport.__aenter__()

            # MCP SDK 1.x returns (read_stream, write_stream) tuple
            if isinstance(streams, tuple):
                read_stream, write_stream = streams

                # Create and initialize session
                session = ClientSession(read_stream, write_stream)
                # Enter the session context for proper lifecycle management
                await session.__aenter__()
                # Initialize the session (sends initialization request to server)
                await session.initialize()
            else:
                # Fallback for older API
                session = streams

            # Store session
            self.sessions[server_name] = session

            # List available tools
            tools_response = await session.list_tools()
            tools = {tool.name: tool for tool in tools_response.tools}

            self.servers[server_name] = {
                "session": session,
                "tools": tools,
                "config": config,
                "transport": stdio_transport,
                "streams": streams if isinstance(streams, tuple) else None
            }

            logger.info(f"Server {server_name}: {len(tools)} tools available")

        except Exception as e:
            logger.error(f"Failed to connect to {server_name}: {e}")
            try:
                await stdio_transport.__aexit__(None, None, None)
            except BaseException:
                pass
            raise

    async def disconnect_servers(self):
        """Disconnect from all MCP servers."""
        logger.info("Disconnecting from MCP servers...")

        for server_name, server_info in self.servers.items():
            try:
                # First, properly exit the session context
                session = server_info.get("session")
                if session is not None:
                    try:
                        await session.__aexit__(None, None, None)
                    except BaseException as e:
                        logger.debug(f"Error closing session for {server_name}: {e}")

                # Then, close the transport (kills the server process)
                transport = server_info["transport"]
                await transport.__aexit__(None, None, None)
                logger.info(f"Disconnected from {server_name}")
            except BaseException as e:
                logger.error(f"Error disconnecting from {server_name}: {e}")

        self.sessions.clear()
        self.servers.clear()
        self._connected = False

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict:
        """
        Call an MCP tool by name.

        Args:
            tool_name: Name of tool to call
            arguments: Tool arguments dict

        Returns:
            Tool result dict with 'success', 'data', and optionally 'error'
        """
        if not self._connected:
            raise RuntimeError("Not connected to any servers. Call connect_servers() first.")

        # Find which server has this tool
        for server_name, server_info in self.servers.items():
            if tool_name in server_info["tools"]:
                session = server_info["session"]

                logger.debug(f"Calling tool {tool_name} on server {server_name}")

                try:
                    result = await session.call_tool(tool_name, arguments)
                    return self._normalize_tool_response(result)

                except Exception as e:
                    logger.error(f"Tool call failed: {tool_name}: {e}", exc_info=True)
                    return {
                        "success": False,
                        "data": None,
                        "error": str(e)
                    }

        # Tool not found in any server
        return {
            "success": False,
            "data": None,
            "error": f"Tool '{tool_name}' not found in any connected server"
        }

    def _normalize_tool_response(self, result: Any) -> Dict[str, Any]:
        """Convert an MCP response into a normalized success/data/error dict."""
        if not getattr(result, "content", None):
            return {
                "success": False,
                "data": None,
                "error": "No content in MCP response"
            }

        normalized_blocks = []
        for block in result.content:
            normalized = self._normalize_content_block(block)
            normalized_blocks.append(normalized)

            if not normalized["success"]:
                return {
                    "success": False,
                    "data": normalized.get("data"),
                    "error": normalized.get("error")
                }

        if len(normalized_blocks) == 1:
            return normalized_blocks[0]

        return {
            "success": True,
            "data": {"content": [block["data"] for block in normalized_blocks]},
            "error": None
        }

    def _normalize_content_block(self, block: Any) -> Dict[str, Any]:
        """Normalize one MCP content block and inspect nested success/error payloads."""
        if hasattr(block, "text"):
            return self._normalize_text_payload(block.text)

        return {
            "success": True,
            "data": block,
            "error": None
        }

    def _normalize_text_payload(self, text: str) -> Dict[str, Any]:
        """Parse text payloads, including JSON-serialized tool result envelopes."""
        parsed = self._parse_text_payload(text)
        if parsed is None:
            if "Tool execution failed:" in text:
                return {
                    "success": False,
                    "data": {"output": text},
                    "error": text
                }
            return {
                "success": True,
                "data": {"output": text},
                "error": None
            }

        return self._normalize_parsed_payload(parsed)

    def _parse_text_payload(self, text: str) -> Optional[Any]:
        """Best-effort parser for JSON or Python-literal payloads returned by MCP tools."""
        stripped = text.strip()
        if not stripped:
            return None

        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(stripped)
            except Exception:
                continue
        return None

    def _normalize_parsed_payload(self, payload: Any) -> Dict[str, Any]:
        """Handle nested payload shapes used by FastMCP and tool wrappers."""
        if isinstance(payload, list):
            normalized_items = [self._normalize_parsed_payload(item) for item in payload]
            first_failure = next((item for item in normalized_items if not item["success"]), None)
            if first_failure:
                return first_failure
            return {
                "success": True,
                "data": [item["data"] for item in normalized_items],
                "error": None
            }

        if isinstance(payload, dict):
            if payload.get("type") == "text" and "text" in payload:
                return self._normalize_text_payload(payload["text"])

            if "success" in payload:
                success = bool(payload.get("success"))
                error = payload.get("error")
                data = payload.get("data", payload)
                if not success or error:
                    return {
                        "success": False,
                        "data": data,
                        "error": error or "MCP tool reported success=false"
                    }
                return {
                    "success": True,
                    "data": data,
                    "error": None
                }

            return {
                "success": True,
                "data": payload,
                "error": None
            }

        return {
            "success": True,
            "data": payload,
            "error": None
        }

    def get_all_tool_schemas(self) -> List[Dict]:
        """
        Get Anthropic-compatible tool schemas from all connected servers.

        Returns:
            List of tool schemas in Anthropic format
        """
        if not self._connected:
            logger.warning("Not connected to any servers")
            return []

        schemas = []
        for server_name, server_info in self.servers.items():
            for tool_name, tool in server_info["tools"].items():
                schema = self._convert_to_anthropic_schema(tool)
                schemas.append(schema)

        logger.debug(f"Generated {len(schemas)} tool schemas")
        return schemas

    def _convert_to_anthropic_schema(self, mcp_tool) -> Dict:
        """
        Convert MCP tool schema to Anthropic format.

        Args:
            mcp_tool: MCP tool object

        Returns:
            Anthropic-compatible tool schema
        """
        return {
            "name": mcp_tool.name,
            "description": mcp_tool.description or "No description provided",
            "input_schema": mcp_tool.inputSchema or {
                "type": "object",
                "properties": {},
                "required": []
            }
        }

    def get_server_info(self) -> Dict[str, Dict]:
        """
        Get information about connected servers.

        Returns:
            Dict mapping server names to info (tool count, config, etc.)
        """
        info = {}
        for server_name, server_info in self.servers.items():
            info[server_name] = {
                "tool_count": len(server_info["tools"]),
                "tools": list(server_info["tools"].keys()),
                "execution_mode": server_info["config"].get("execution_mode"),
                "rate_limit": server_info["config"].get("rate_limit")
            }

        return info

    async def __aenter__(self):
        """Async context manager entry."""
        await self.connect_servers()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.disconnect_servers()


def create_mcp_client(
    server_names: Optional[List[str]] = None,
    keys_dir: str = "~/.keys"
) -> SequoraMCPClient:
    """
    Factory function to create and connect MCP client.

    Args:
        server_names: List of server names to connect, or None for all
        keys_dir: Directory containing API key files

    Returns:
        SequoraMCPClient instance (not yet connected - call connect_servers())
    """
    client = SequoraMCPClient(keys_dir=keys_dir)
    return client


async def create_and_connect_mcp_client(
    server_names: Optional[List[str]] = None,
    keys_dir: str = "~/.keys"
) -> SequoraMCPClient:
    """
    Factory function to create and connect MCP client (async).

    Args:
        server_names: List of server names to connect, or None for all
        keys_dir: Directory containing API key files

    Returns:
        Connected SequoraMCPClient instance
    """
    client = SequoraMCPClient(keys_dir=keys_dir)
    await client.connect_servers(server_names)
    return client
