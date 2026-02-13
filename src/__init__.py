"""
LangGraph + AcornFlow Integration

Workflows for leveraging the AcornFlow code graph in LangGraph pipelines.
"""

from .mcp_client import (
    MCPClient,
    MCPClientHTTP,
    get_mcp_client,
    call_mcp_tool,
    set_mcp_client,
)

from .mcp_adapter import (
    CODE_INVESTIGATION_TOOLS,
    GRAPH_TOOLS,
    CODE_ANALYSIS_TOOLS,
    ENTRY_POINT_TOOLS,
    SEARCH_TOOLS,
)

__all__ = [
    # MCP Client
    "MCPClient",
    "MCPClientHTTP",
    "get_mcp_client",
    "call_mcp_tool",
    "set_mcp_client",
    # Tool collections
    "CODE_INVESTIGATION_TOOLS",
    "GRAPH_TOOLS",
    "CODE_ANALYSIS_TOOLS",
    "ENTRY_POINT_TOOLS",
    "SEARCH_TOOLS",
]
