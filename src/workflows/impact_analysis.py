"""
Impact Analysis Workflow

A structured LangGraph workflow for analyzing the impact of code changes.
Unlike the investigation agent, this follows a deterministic flow:

1. Identify the change target (symbol, file, or component)
2. Find direct dependents (immediate callers/importers)
3. Trace transitive dependencies
4. Identify affected entry points
5. Assess risk and generate recommendations
"""

from typing import Annotated, Literal, TypedDict, Optional
from dataclasses import dataclass
from enum import Enum
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

from ..mcp_adapter import (
    call_mcp_tool,
    code_find_callers,
    code_impact_analysis,
    code_list_entry_points,
    graph_reachable,
)


# =============================================================================
# Types
# =============================================================================

class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class ImpactedComponent:
    """A component affected by the change."""
    node_id: int
    name: str
    node_type: str
    file_path: Optional[str]
    distance: int  # Hops from change target
    impact_type: str  # direct, transitive
    relation_type: str  # CALLS, IMPORTS, etc.


@dataclass
class AffectedEntryPoint:
    """An API endpoint affected by the change."""
    entry_point_id: int
    route: str
    http_verb: str
    controller: str
    action: str
    distance: int


# =============================================================================
# State Definition
# =============================================================================

class ImpactAnalysisState(TypedDict):
    """State for impact analysis workflow."""

    # Input
    change_target: str  # Symbol name or file path
    codebase_id: int
    codebase_name: str
    max_depth: int

    # Analysis results
    target_node: Optional[dict]
    direct_impacts: list[dict]
    transitive_impacts: list[dict]
    affected_entry_points: list[dict]

    # Risk assessment
    risk_level: str
    risk_factors: list[str]

    # Output
    summary: str
    recommendations: list[str]

    # Workflow tracking
    current_phase: str
    errors: list[str]


# =============================================================================
# Workflow Nodes
# =============================================================================

def identify_target(state: ImpactAnalysisState) -> dict:
    """
    Phase 1: Identify and resolve the change target.
    Find the target in the code graph.
    """
    target = state["change_target"]
    codebase_id = state["codebase_id"]

    # Search for the target in the graph
    result = call_mcp_tool("search/hybrid", {
        "query": target,
        "codebaseId": codebase_id,
        "limit": 5
    })

    if result.get("success") and result.get("data", {}).get("results"):
        # Take the best match
        matches = result["data"]["results"]
        best_match = matches[0]

        return {
            "target_node": best_match,
            "current_phase": "find_direct"
        }
    else:
        return {
            "target_node": None,
            "current_phase": "error",
            "errors": [f"Could not find target '{target}' in codebase"]
        }


def find_direct_impacts(state: ImpactAnalysisState) -> dict:
    """
    Phase 2: Find direct dependents.
    These are components that directly call/import the target.
    """
    target_node = state.get("target_node")
    if not target_node:
        return {"current_phase": "error", "errors": ["No target node"]}

    codebase_id = state["codebase_id"]
    target_name = target_node.get("name", state["change_target"])

    # Find direct callers
    result = call_mcp_tool("code/find_callers", {
        "symbolName": target_name,
        "codebaseId": codebase_id,
        "maxDepth": 1  # Only direct callers
    })

    direct_impacts = []
    if result.get("success"):
        callers = result.get("data", {}).get("callers", [])
        direct_impacts = [
            {
                "node_id": c.get("nodeId"),
                "name": c.get("name"),
                "node_type": c.get("type"),
                "file_path": c.get("filePath"),
                "distance": 1,
                "impact_type": "direct",
                "relation_type": "CALLS"
            }
            for c in callers
        ]

    # Also find nodes that import/depend on this
    reachable_result = call_mcp_tool("graph/reachable", {
        "nodeId": target_node.get("nodeId", 0),
        "maxHops": 1,
        "direction": "incoming",
        "relationTypes": ["IMPORTS", "DEPENDS_ON", "USES"]
    })

    if reachable_result.get("success"):
        for node in reachable_result.get("data", {}).get("nodes", []):
            # Avoid duplicates
            if not any(d["node_id"] == node.get("nodeId") for d in direct_impacts):
                direct_impacts.append({
                    "node_id": node.get("nodeId"),
                    "name": node.get("name"),
                    "node_type": node.get("type"),
                    "file_path": node.get("filePath"),
                    "distance": 1,
                    "impact_type": "direct",
                    "relation_type": node.get("relationType", "DEPENDS_ON")
                })

    return {
        "direct_impacts": direct_impacts,
        "current_phase": "find_transitive"
    }


def find_transitive_impacts(state: ImpactAnalysisState) -> dict:
    """
    Phase 3: Find transitive dependencies.
    Components affected indirectly through the dependency chain.
    """
    target_node = state.get("target_node")
    if not target_node:
        return {"current_phase": "error"}

    codebase_id = state["codebase_id"]
    max_depth = state.get("max_depth", 5)
    target_name = target_node.get("name", state["change_target"])

    # Use impact analysis tool for deep traversal
    result = call_mcp_tool("code/impact_analysis", {
        "target": target_name,
        "codebaseId": codebase_id,
        "maxDepth": max_depth
    })

    transitive_impacts = []
    if result.get("success"):
        impacts = result.get("data", {}).get("impacts", [])
        for impact in impacts:
            # Skip direct impacts (already captured)
            if impact.get("distance", 0) > 1:
                transitive_impacts.append({
                    "node_id": impact.get("nodeId"),
                    "name": impact.get("name"),
                    "node_type": impact.get("type"),
                    "file_path": impact.get("filePath"),
                    "distance": impact.get("distance"),
                    "impact_type": "transitive",
                    "relation_type": impact.get("relationType", "CALLS")
                })

    return {
        "transitive_impacts": transitive_impacts,
        "current_phase": "find_entry_points"
    }


def find_affected_entry_points(state: ImpactAnalysisState) -> dict:
    """
    Phase 4: Identify affected API entry points.
    Determine which user-facing endpoints are impacted.
    """
    codebase_id = state["codebase_id"]

    # Get all impacted nodes
    all_impacts = state.get("direct_impacts", []) + state.get("transitive_impacts", [])
    impacted_node_ids = {i["node_id"] for i in all_impacts if i.get("node_id")}

    # List all entry points
    result = call_mcp_tool("code/list_entry_points", {
        "codebaseId": codebase_id
    })

    affected_entry_points = []
    if result.get("success"):
        entry_points = result.get("data", {}).get("entryPoints", [])

        for ep in entry_points:
            # Check if this entry point's handler is in impacted nodes
            handler_node_id = ep.get("handlerNodeId")
            if handler_node_id and handler_node_id in impacted_node_ids:
                # Find the distance
                distance = next(
                    (i["distance"] for i in all_impacts if i.get("node_id") == handler_node_id),
                    0
                )
                affected_entry_points.append({
                    "entry_point_id": ep.get("id"),
                    "route": ep.get("route"),
                    "http_verb": ep.get("httpVerb"),
                    "controller": ep.get("controller"),
                    "action": ep.get("action"),
                    "distance": distance
                })

    return {
        "affected_entry_points": affected_entry_points,
        "current_phase": "assess_risk"
    }


def assess_risk(state: ImpactAnalysisState) -> dict:
    """
    Phase 5: Assess overall risk level based on impact scope.
    """
    direct_count = len(state.get("direct_impacts", []))
    transitive_count = len(state.get("transitive_impacts", []))
    entry_point_count = len(state.get("affected_entry_points", []))

    total_impacts = direct_count + transitive_count
    risk_factors = []

    # Determine risk level
    if entry_point_count > 10 or total_impacts > 50:
        risk_level = RiskLevel.CRITICAL
        risk_factors.append(f"High blast radius: {total_impacts} components, {entry_point_count} endpoints")
    elif entry_point_count > 5 or total_impacts > 20:
        risk_level = RiskLevel.HIGH
        risk_factors.append(f"Significant impact: {total_impacts} components, {entry_point_count} endpoints")
    elif entry_point_count > 0 or total_impacts > 5:
        risk_level = RiskLevel.MEDIUM
        risk_factors.append(f"Moderate impact: {total_impacts} components, {entry_point_count} endpoints")
    else:
        risk_level = RiskLevel.LOW
        risk_factors.append(f"Limited impact: {total_impacts} components")

    # Check for specific risky patterns
    all_impacts = state.get("direct_impacts", []) + state.get("transitive_impacts", [])

    # Check for service boundaries
    cross_service = [i for i in all_impacts if "Service" in i.get("name", "")]
    if cross_service:
        risk_factors.append(f"Crosses service boundaries: {len(cross_service)} services")
        if risk_level == RiskLevel.LOW:
            risk_level = RiskLevel.MEDIUM

    # Check for deep dependency chains
    max_distance = max((i.get("distance", 0) for i in all_impacts), default=0)
    if max_distance > 5:
        risk_factors.append(f"Deep dependency chain: {max_distance} levels")

    return {
        "risk_level": risk_level.value,
        "risk_factors": risk_factors,
        "current_phase": "generate_summary"
    }


def generate_summary(state: ImpactAnalysisState) -> dict:
    """
    Phase 6: Generate final summary and recommendations.
    """
    target = state["change_target"]
    direct = state.get("direct_impacts", [])
    transitive = state.get("transitive_impacts", [])
    entry_points = state.get("affected_entry_points", [])
    risk_level = state.get("risk_level", "unknown")
    risk_factors = state.get("risk_factors", [])

    # Build summary
    summary_lines = [
        f"## Impact Analysis: {target}",
        f"",
        f"### Overview",
        f"- **Risk Level**: {risk_level.upper()}",
        f"- **Direct Impacts**: {len(direct)} components",
        f"- **Transitive Impacts**: {len(transitive)} components",
        f"- **Affected Endpoints**: {len(entry_points)}",
        f"",
        f"### Risk Factors",
    ]
    for factor in risk_factors:
        summary_lines.append(f"- {factor}")

    if direct:
        summary_lines.extend([
            f"",
            f"### Direct Dependencies (will definitely break)",
        ])
        for d in direct[:10]:  # Top 10
            summary_lines.append(f"- `{d['name']}` ({d['node_type']}) - {d.get('file_path', 'unknown')}")
        if len(direct) > 10:
            summary_lines.append(f"- ... and {len(direct) - 10} more")

    if entry_points:
        summary_lines.extend([
            f"",
            f"### Affected API Endpoints",
        ])
        for ep in entry_points[:10]:
            summary_lines.append(f"- `{ep['http_verb']} {ep['route']}` ({ep['controller']}.{ep['action']})")
        if len(entry_points) > 10:
            summary_lines.append(f"- ... and {len(entry_points) - 10} more")

    summary = "\n".join(summary_lines)

    # Generate recommendations
    recommendations = []

    if risk_level == "critical":
        recommendations.append("Consider breaking this change into smaller, incremental changes")
        recommendations.append("Implement feature flag for gradual rollout")
        recommendations.append("Coordinate with dependent teams before merge")

    if entry_points:
        recommendations.append(f"Update API documentation for {len(entry_points)} affected endpoints")
        recommendations.append("Add integration tests for affected endpoints")

    if len(direct) > 5:
        recommendations.append("Review and update unit tests for all direct dependents")

    if len(transitive) > 20:
        recommendations.append("Run full regression test suite")

    recommendations.append("Verify backward compatibility where possible")

    return {
        "summary": summary,
        "recommendations": recommendations,
        "current_phase": "complete"
    }


def handle_error(state: ImpactAnalysisState) -> dict:
    """Handle errors in the workflow."""
    errors = state.get("errors", ["Unknown error"])
    return {
        "summary": f"Analysis failed: {'; '.join(errors)}",
        "recommendations": ["Fix the errors and retry"],
        "current_phase": "complete"
    }


def route_after_identify_target(state: ImpactAnalysisState) -> str:
    """
    Route after target identification.

    Possible routes:
    - find_direct_impacts: Target found, continue analysis
    - handle_error: Target not found
    """
    target_node = state.get("target_node")
    errors = state.get("errors", [])

    if errors or not target_node:
        return "handle_error"

    return "find_direct_impacts"


def route_after_find_direct(state: ImpactAnalysisState) -> str:
    """
    Route after finding direct impacts.

    Possible routes:
    - find_transitive_impacts: Direct impacts found, continue tracing
    - assess_risk: No direct impacts, skip to assessment
    - handle_error: Error during analysis
    """
    errors = state.get("errors", [])
    if errors:
        return "handle_error"

    direct_impacts = state.get("direct_impacts", [])

    # If no direct impacts, still assess risk (might be leaf node)
    if not direct_impacts:
        return "assess_risk"

    return "find_transitive_impacts"


def route_after_find_transitive(state: ImpactAnalysisState) -> str:
    """
    Route after finding transitive impacts.

    Possible routes:
    - find_affected_entry_points: Continue to entry point analysis
    - assess_risk: Skip entry points if no transitive impacts (localized change)
    """
    direct = state.get("direct_impacts", [])
    transitive = state.get("transitive_impacts", [])

    # If very localized (no transitive), might skip entry point analysis
    if not direct and not transitive:
        return "assess_risk"

    return "find_affected_entry_points"


def route_after_find_entry_points(state: ImpactAnalysisState) -> str:
    """
    Route after finding affected entry points.

    Possible routes:
    - assess_risk: Always continue to risk assessment
    """
    return "assess_risk"


def route_after_assess_risk(state: ImpactAnalysisState) -> str:
    """
    Route after risk assessment.

    Possible routes:
    - generate_summary: Always generate summary
    """
    return "generate_summary"


# Routing map for conditional edges - used by graphs.py
ROUTING_MAP = {
    "identify_target": {
        "function": route_after_identify_target,
        "edges": {
            "find_direct_impacts": "Target found, analyze direct dependents",
            "handle_error": "Target not found in codebase"
        }
    },
    "find_direct_impacts": {
        "function": route_after_find_direct,
        "edges": {
            "find_transitive_impacts": "Direct impacts found, trace deeper",
            "assess_risk": "No direct impacts, assess as isolated change",
            "handle_error": "Analysis failed"
        }
    },
    "find_transitive_impacts": {
        "function": route_after_find_transitive,
        "edges": {
            "find_affected_entry_points": "Check which APIs are affected",
            "assess_risk": "Localized change, skip API check"
        }
    },
    "find_affected_entry_points": {
        "function": route_after_find_entry_points,
        "edges": {
            "assess_risk": "Entry points identified, assess overall risk"
        }
    },
    "assess_risk": {
        "function": route_after_assess_risk,
        "edges": {
            "generate_summary": "Generate final report"
        }
    }
}


def route_phase(state: ImpactAnalysisState) -> str:
    """
    Route to next phase based on state conditions.

    This function dispatches to the appropriate routing function based
    on the current phase. Each routing function examines actual state
    values to determine the next step.
    """
    phase = state.get("current_phase", "start")

    # Map phase to routing config
    phase_to_node = {
        "start": "identify_target",
        "find_direct": "find_direct_impacts",
        "find_transitive": "find_transitive_impacts",
        "find_entry_points": "find_affected_entry_points",
        "assess_risk": "assess_risk"
    }

    # Get the node name for this phase
    node_name = phase_to_node.get(phase)
    if node_name and node_name in ROUTING_MAP:
        return ROUTING_MAP[node_name]["function"](state)

    # Handle terminal/error phases
    if phase == "error":
        return "handle_error"

    if phase == "generate_summary":
        return "generate_summary"

    if phase == "complete":
        return END

    return END


# =============================================================================
# Graph Construction
# =============================================================================

def create_impact_analysis_graph():
    """Create the impact analysis workflow graph."""

    workflow = StateGraph(ImpactAnalysisState)

    # Add all nodes
    workflow.add_node("identify_target", identify_target)
    workflow.add_node("find_direct_impacts", find_direct_impacts)
    workflow.add_node("find_transitive_impacts", find_transitive_impacts)
    workflow.add_node("find_affected_entry_points", find_affected_entry_points)
    workflow.add_node("assess_risk", assess_risk)
    workflow.add_node("generate_summary", generate_summary)
    workflow.add_node("handle_error", handle_error)

    # Linear flow with error handling
    workflow.add_edge(START, "identify_target")
    workflow.add_conditional_edges("identify_target", route_phase)
    workflow.add_conditional_edges("find_direct_impacts", route_phase)
    workflow.add_conditional_edges("find_transitive_impacts", route_phase)
    workflow.add_conditional_edges("find_affected_entry_points", route_phase)
    workflow.add_conditional_edges("assess_risk", route_phase)
    workflow.add_edge("generate_summary", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


# =============================================================================
# Convenience Functions
# =============================================================================

def analyze_impact(
    change_target: str,
    codebase_id: int,
    codebase_name: str = "unknown",
    max_depth: int = 5
) -> ImpactAnalysisState:
    """
    Analyze the impact of changing a symbol or file.

    Args:
        change_target: The symbol name or file path being changed
        codebase_id: ID of the codebase
        codebase_name: Name of the codebase
        max_depth: Maximum dependency depth to trace

    Returns:
        Final state with analysis results
    """
    graph = create_impact_analysis_graph()

    initial_state: ImpactAnalysisState = {
        "change_target": change_target,
        "codebase_id": codebase_id,
        "codebase_name": codebase_name,
        "max_depth": max_depth,
        "target_node": None,
        "direct_impacts": [],
        "transitive_impacts": [],
        "affected_entry_points": [],
        "risk_level": "",
        "risk_factors": [],
        "summary": "",
        "recommendations": [],
        "current_phase": "start",
        "errors": []
    }

    return graph.invoke(initial_state)
