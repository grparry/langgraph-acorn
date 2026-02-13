"""
MCP Client for AcornFlow

Provides a Python client that communicates with the AcornFlow MCP server
via stdio transport using the MCP protocol.

Two modes of operation:
1. Direct stdio - spawn the MCP server as a subprocess
2. Gateway mode - use gateway/call to route to any tool
"""

import asyncio
import json
import subprocess
import os
from typing import Any, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MCPResponse:
    """Response from an MCP tool call."""
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None


class MCPClient:
    """
    Client for communicating with AcornFlow MCP server.

    Uses subprocess to spawn the MCP server and communicate via stdio.
    """

    def __init__(
        self,
        acornflow_path: str = "/users/shared/acorn/acornflow",
        use_gateway: bool = True
    ):
        self.acornflow_path = Path(acornflow_path)
        self.mcp_server_path = self.acornflow_path / "packages/mcp/bin/mcp-server.js"
        self.use_gateway = use_gateway
        self._process: Optional[subprocess.Popen] = None
        self._request_id = 0
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Start the MCP server subprocess."""
        if self._process is not None:
            return

        env = os.environ.copy()
        env["ACORN_GATEWAY_MODE"] = "true" if self.use_gateway else "false"

        self._process = subprocess.Popen(
            ["node", str(self.mcp_server_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.acornflow_path),
            env=env,
            text=True,
            bufsize=1
        )

        # Wait for server to be ready (it sends a notification)
        await asyncio.sleep(1)

    async def stop(self) -> None:
        """Stop the MCP server subprocess."""
        if self._process:
            self._process.terminate()
            self._process.wait()
            self._process = None

    async def call_tool(self, tool_name: str, args: dict) -> MCPResponse:
        """
        Call an MCP tool.

        Args:
            tool_name: Name of the tool (e.g., 'graph/shortest_path')
            args: Tool arguments

        Returns:
            MCPResponse with success status and data/error
        """
        if self._process is None:
            await self.start()

        async with self._lock:
            self._request_id += 1
            request_id = self._request_id

            # Build JSON-RPC request
            request = {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "tools/call",
                "params": {
                    "name": tool_name,
                    "arguments": args
                }
            }

            # Send request
            request_json = json.dumps(request) + "\n"
            self._process.stdin.write(request_json)
            self._process.stdin.flush()

            # Read response
            response_line = self._process.stdout.readline()

            try:
                response = json.loads(response_line)

                if "error" in response:
                    return MCPResponse(
                        success=False,
                        error=response["error"].get("message", "Unknown error")
                    )

                result = response.get("result", {})

                # Handle tool result format
                if isinstance(result, dict):
                    if result.get("isError"):
                        return MCPResponse(
                            success=False,
                            error=result.get("content", [{}])[0].get("text", "Tool error")
                        )

                    # Extract content from MCP tool result format
                    content = result.get("content", [])
                    if content and isinstance(content, list):
                        text = content[0].get("text", "{}")
                        try:
                            data = json.loads(text)
                            return MCPResponse(success=True, data=data)
                        except json.JSONDecodeError:
                            return MCPResponse(success=True, data={"text": text})

                return MCPResponse(success=True, data=result)

            except json.JSONDecodeError as e:
                return MCPResponse(success=False, error=f"Invalid JSON response: {e}")

    def call_tool_sync(self, tool_name: str, args: dict) -> dict:
        """
        Synchronous wrapper for call_tool.

        Returns dict in the format expected by the workflow:
        {"success": bool, "data": {...}, "error": str}
        """
        loop = asyncio.new_event_loop()
        try:
            response = loop.run_until_complete(self.call_tool(tool_name, args))
            return {
                "success": response.success,
                "data": response.data,
                "error": response.error,
                "tool": tool_name,
                "args": args
            }
        finally:
            loop.close()

    def __enter__(self):
        """Context manager entry."""
        loop = asyncio.new_event_loop()
        loop.run_until_complete(self.start())
        loop.close()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        loop = asyncio.new_event_loop()
        loop.run_until_complete(self.stop())
        loop.close()


class MCPClientHTTP:
    """
    Alternative HTTP-based MCP client.

    Uses the AcornFlow API server if running, which exposes
    tool execution via HTTP endpoints.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8700",
    ):
        self.base_url = base_url.rstrip("/")

    def call_tool_sync(self, tool_name: str, args: dict) -> dict:
        """Call an MCP tool via HTTP."""
        import urllib.request
        import urllib.error

        url = f"{self.base_url}/api/tools/{tool_name.replace('/', '.')}"

        data = json.dumps(args).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
                return {
                    "success": True,
                    "data": result,
                    "tool": tool_name,
                    "args": args
                }
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8") if e.fp else str(e)
            return {
                "success": False,
                "error": f"HTTP {e.code}: {error_body}",
                "tool": tool_name,
                "args": args
            }
        except urllib.error.URLError as e:
            return {
                "success": False,
                "error": f"Connection error: {e.reason}",
                "tool": tool_name,
                "args": args
            }


# Global client instance
_mcp_client: Optional[MCPClient] = None


def get_mcp_client() -> MCPClient:
    """Get or create the global MCP client."""
    global _mcp_client
    if _mcp_client is None:
        _mcp_client = MCPClient()
    return _mcp_client


def call_mcp_tool(tool_name: str, args: dict) -> dict:
    """
    Call an MCP tool (convenience function).

    This is the main entry point used by the workflows.
    """
    return get_mcp_client().call_tool_sync(tool_name, args)


def set_mcp_client(client: MCPClient) -> None:
    """Set a custom MCP client (for testing or alternative backends)."""
    global _mcp_client
    _mcp_client = client
