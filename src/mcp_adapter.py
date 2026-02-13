"""
MCP Tool Adapter for LangGraph

Wraps AcornFlow MCP tools as LangChain tools for use in LangGraph workflows.
Uses the MCP client to communicate with the MCP server.
"""

import json
from typing import Any, Optional
from langchain_core.tools import tool, StructuredTool
from pydantic import BaseModel, Field

# Import the actual MCP client
from .mcp_client import (
    MCPClient,
    MCPClientHTTP,
    get_mcp_client,
    call_mcp_tool,
    set_mcp_client,
)


# =============================================================================
# Graph Query Tools
# =============================================================================

class ShortestPathInput(BaseModel):
    """Input for finding shortest path between nodes."""
    source_node_id: int = Field(description="Source node ID in the graph")
    target_node_id: int = Field(description="Target node ID in the graph")
    relation_types: Optional[list[str]] = Field(
        default=None,
        description="Filter by relation types (CALLS, IMPORTS, EXTENDS, etc.)"
    )


@tool(args_schema=ShortestPathInput)
def graph_shortest_path(
    source_node_id: int,
    target_node_id: int,
    relation_types: Optional[list[str]] = None
) -> str:
    """Find the shortest path between two nodes in the code graph using BFS."""
    result = call_mcp_tool("graph/shortest_path", {
        "sourceNodeId": source_node_id,
        "targetNodeId": target_node_id,
        "relationTypes": relation_types
    })
    return json.dumps(result, indent=2)


class AllPathsInput(BaseModel):
    """Input for finding all paths between nodes."""
    source_node_id: int = Field(description="Source node ID")
    target_node_id: int = Field(description="Target node ID")
    max_depth: int = Field(default=5, description="Maximum path depth (1-10)")
    relation_types: Optional[list[str]] = Field(default=None, description="Filter relations")


@tool(args_schema=AllPathsInput)
def graph_all_paths(
    source_node_id: int,
    target_node_id: int,
    max_depth: int = 5,
    relation_types: Optional[list[str]] = None
) -> str:
    """Find all paths between two nodes up to a maximum depth."""
    result = call_mcp_tool("graph/all_paths", {
        "sourceNodeId": source_node_id,
        "targetNodeId": target_node_id,
        "maxDepth": max_depth,
        "relationTypes": relation_types
    })
    return json.dumps(result, indent=2)


class ReachableInput(BaseModel):
    """Input for finding reachable nodes."""
    node_id: int = Field(description="Starting node ID")
    max_hops: int = Field(default=3, description="Maximum hops (1-10)")
    direction: str = Field(default="outgoing", description="Direction: outgoing, incoming, or both")
    relation_types: Optional[list[str]] = Field(default=None, description="Filter relations")


@tool(args_schema=ReachableInput)
def graph_reachable(
    node_id: int,
    max_hops: int = 3,
    direction: str = "outgoing",
    relation_types: Optional[list[str]] = None
) -> str:
    """Find all nodes reachable within N hops from a starting node."""
    result = call_mcp_tool("graph/reachable", {
        "nodeId": node_id,
        "maxHops": max_hops,
        "direction": direction,
        "relationTypes": relation_types
    })
    return json.dumps(result, indent=2)


class CentralityInput(BaseModel):
    """Input for centrality analysis."""
    codebase_id: int = Field(description="Codebase ID to analyze")
    algorithm: str = Field(
        default="degree",
        description="Algorithm: degree, betweenness, closeness, or pagerank"
    )
    top_n: int = Field(default=20, description="Return top N central nodes")


@tool(args_schema=CentralityInput)
def graph_centrality(
    codebase_id: int,
    algorithm: str = "degree",
    top_n: int = 20
) -> str:
    """Calculate centrality metrics for nodes in the code graph."""
    result = call_mcp_tool("graph/centrality", {
        "codebaseId": codebase_id,
        "algorithm": algorithm,
        "topN": top_n
    })
    return json.dumps(result, indent=2)


# =============================================================================
# Code Analysis Tools
# =============================================================================

class FindCallersInput(BaseModel):
    """Input for finding function callers."""
    symbol_name: str = Field(description="Name of the symbol to find callers for")
    codebase_id: int = Field(description="Codebase ID to search in")
    max_depth: int = Field(default=3, description="Maximum depth for indirect callers (1-10)")


@tool(args_schema=FindCallersInput)
def code_find_callers(
    symbol_name: str,
    codebase_id: int,
    max_depth: int = 3
) -> str:
    """
    Find all functions/methods that call a specific symbol.
    Returns both direct and indirect callers with call chain information.
    """
    result = call_mcp_tool("code/find_callers", {
        "symbolName": symbol_name,
        "codebaseId": codebase_id,
        "maxDepth": max_depth
    })
    return json.dumps(result, indent=2)


class FindImplementationsInput(BaseModel):
    """Input for finding code implementations."""
    feature_description: str = Field(description="Description of the feature/requirement")
    codebase_id: int = Field(description="Codebase ID to search")
    include_tests: bool = Field(default=False, description="Include test files")


@tool(args_schema=FindImplementationsInput)
def code_find_implementations(
    feature_description: str,
    codebase_id: int,
    include_tests: bool = False
) -> str:
    """Find code that implements a described feature or requirement."""
    result = call_mcp_tool("code/find_implementations", {
        "featureDescription": feature_description,
        "codebaseId": codebase_id,
        "includeTests": include_tests
    })
    return json.dumps(result, indent=2)


class ImpactAnalysisInput(BaseModel):
    """Input for impact analysis."""
    target: str = Field(description="Symbol name or file path to analyze")
    codebase_id: int = Field(description="Codebase ID")
    max_depth: int = Field(default=5, description="Maximum traversal depth")


@tool(args_schema=ImpactAnalysisInput)
def code_impact_analysis(
    target: str,
    codebase_id: int,
    max_depth: int = 5
) -> str:
    """
    Analyze the impact of changing a symbol or file.
    Returns affected components, risk level, and dependency chains.
    """
    result = call_mcp_tool("code/impact_analysis", {
        "target": target,
        "codebaseId": codebase_id,
        "maxDepth": max_depth
    })
    return json.dumps(result, indent=2)


class TraceDataFlowInput(BaseModel):
    """Input for data flow tracing."""
    source_symbol: str = Field(description="Starting symbol for data flow")
    codebase_id: int = Field(description="Codebase ID")
    max_depth: int = Field(default=10, description="Maximum trace depth")


@tool(args_schema=TraceDataFlowInput)
def code_trace_data_flow(
    source_symbol: str,
    codebase_id: int,
    max_depth: int = 10
) -> str:
    """Trace data flow from a source symbol through the codebase."""
    result = call_mcp_tool("code/trace_data_flow", {
        "sourceSymbol": source_symbol,
        "codebaseId": codebase_id,
        "maxDepth": max_depth
    })
    return json.dumps(result, indent=2)


class FindTaintedFlowsInput(BaseModel):
    """Input for security-focused tainted flow analysis."""
    entry_point: str = Field(description="Entry point to analyze (e.g., API endpoint)")
    codebase_id: int = Field(description="Codebase ID")
    sink_types: Optional[list[str]] = Field(
        default=None,
        description="Types of sinks to look for (database, file, network, etc.)"
    )


@tool(args_schema=FindTaintedFlowsInput)
def code_find_tainted_flows(
    entry_point: str,
    codebase_id: int,
    sink_types: Optional[list[str]] = None
) -> str:
    """Find potentially tainted data flows from entry points to sensitive sinks."""
    result = call_mcp_tool("code/find_tainted_flows", {
        "entryPoint": entry_point,
        "codebaseId": codebase_id,
        "sinkTypes": sink_types or ["database", "file", "network"]
    })
    return json.dumps(result, indent=2)


# =============================================================================
# Entry Point Tools
# =============================================================================

class ListEntryPointsInput(BaseModel):
    """Input for listing entry points."""
    codebase_id: int = Field(description="Codebase ID")
    entry_type: Optional[str] = Field(
        default=None,
        description="Filter by type: http_action, controller, hosted_service, yarp_proxy"
    )
    route_pattern: Optional[str] = Field(default=None, description="Filter by route pattern")


@tool(args_schema=ListEntryPointsInput)
def code_list_entry_points(
    codebase_id: int,
    entry_type: Optional[str] = None,
    route_pattern: Optional[str] = None
) -> str:
    """List HTTP entry points (API endpoints) in a codebase."""
    result = call_mcp_tool("code/list_entry_points", {
        "codebaseId": codebase_id,
        "entryType": entry_type,
        "routePattern": route_pattern
    })
    return json.dumps(result, indent=2)


class TraceEntryPointInput(BaseModel):
    """Input for tracing entry point to persistence."""
    entry_point_id: int = Field(description="Entry point ID to trace")
    max_depth: int = Field(default=12, description="Maximum trace depth")


@tool(args_schema=TraceEntryPointInput)
def code_trace_entry_point(
    entry_point_id: int,
    max_depth: int = 12
) -> str:
    """
    Trace an entry point through the call graph to persistence layer.
    Shows the complete path from API endpoint to database operations.
    """
    result = call_mcp_tool("code/trace_entry_point", {
        "entryPointId": entry_point_id,
        "maxDepth": max_depth
    })
    return json.dumps(result, indent=2)


class TraceRouteInput(BaseModel):
    """Input for tracing a route URL."""
    route_url: str = Field(description="Route URL pattern (e.g., 'api/v1/users/{id}')")
    http_verb: str = Field(default="GET", description="HTTP verb")
    codebase_id: int = Field(description="Codebase ID")


@tool(args_schema=TraceRouteInput)
def code_trace_route_to_persistence(
    route_url: str,
    http_verb: str,
    codebase_id: int
) -> str:
    """Trace from a route URL through to database persistence."""
    result = call_mcp_tool("code/trace_persistence_for_route", {
        "routeUrl": route_url,
        "httpVerb": http_verb,
        "codebaseId": codebase_id
    })
    return json.dumps(result, indent=2)


# =============================================================================
# Search Tools
# =============================================================================

class HybridSearchInput(BaseModel):
    """Input for hybrid search."""
    query: str = Field(description="Search query")
    codebase_id: int = Field(description="Codebase ID to search")
    limit: int = Field(default=20, description="Maximum results")
    node_types: Optional[list[str]] = Field(default=None, description="Filter by node types")


@tool(args_schema=HybridSearchInput)
def search_hybrid(
    query: str,
    codebase_id: int,
    limit: int = 20,
    node_types: Optional[list[str]] = None
) -> str:
    """
    Hybrid search combining BM25 keyword matching with vector similarity.
    Uses Reciprocal Rank Fusion (RRF) to merge results.
    """
    result = call_mcp_tool("search/hybrid", {
        "query": query,
        "codebaseId": codebase_id,
        "limit": limit,
        "nodeTypes": node_types
    })
    return json.dumps(result, indent=2)


class SemanticSearchInput(BaseModel):
    """Input for semantic search."""
    query: str = Field(description="Natural language query")
    codebase_id: int = Field(description="Codebase ID")
    limit: int = Field(default=10, description="Maximum results")


@tool(args_schema=SemanticSearchInput)
def search_semantic(
    query: str,
    codebase_id: int,
    limit: int = 10
) -> str:
    """Semantic search using vector embeddings for conceptual matching."""
    result = call_mcp_tool("search/semantic", {
        "query": query,
        "codebaseId": codebase_id,
        "limit": limit
    })
    return json.dumps(result, indent=2)


# =============================================================================
# Tool Collections
# =============================================================================

# All graph analysis tools
GRAPH_TOOLS = [
    graph_shortest_path,
    graph_all_paths,
    graph_reachable,
    graph_centrality,
]

# All code analysis tools
CODE_ANALYSIS_TOOLS = [
    code_find_callers,
    code_find_implementations,
    code_impact_analysis,
    code_trace_data_flow,
    code_find_tainted_flows,
]

# All entry point tools
ENTRY_POINT_TOOLS = [
    code_list_entry_points,
    code_trace_entry_point,
    code_trace_route_to_persistence,
]

# All search tools
SEARCH_TOOLS = [
    search_hybrid,
    search_semantic,
]

# Combined tool set for code investigation workflows
CODE_INVESTIGATION_TOOLS = (
    GRAPH_TOOLS +
    CODE_ANALYSIS_TOOLS +
    ENTRY_POINT_TOOLS +
    SEARCH_TOOLS
)
