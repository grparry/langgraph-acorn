"""
Entry Point Tracer Workflow

A LangGraph workflow for tracing API endpoints through to persistence.
This is critical for understanding:
- What database tables an API touches
- What services are called along the way
- The complete request path from HTTP to database

Workflow phases:
1. Resolve entry point (from route URL or ID)
2. Trace call chain to persistence
3. Identify service boundaries crossed
4. Map database operations (reads/writes)
5. Generate execution flow diagram
"""

from typing import Annotated, TypedDict, Optional, Literal
from dataclasses import dataclass
from enum import Enum
import json

from langgraph.graph import StateGraph, START, END

from ..mcp_adapter import call_mcp_tool


# =============================================================================
# Types
# =============================================================================

class OperationType(str, Enum):
    READ = "read"
    WRITE = "write"
    BOTH = "both"


@dataclass
class CallStep:
    """A step in the call chain."""
    node_id: int
    name: str
    node_type: str
    file_path: Optional[str]
    depth: int
    is_service_boundary: bool
    service_name: Optional[str]


@dataclass
class DatabaseOperation:
    """A database operation discovered in the trace."""
    entity_name: str  # DbContext entity / table
    operation_type: OperationType
    depth: int  # How deep in the call chain
    accessor_name: str  # Method that performs the operation


@dataclass
class ServiceCall:
    """A cross-service REST call."""
    source_service: str
    target_service: str
    endpoint: str
    http_verb: str
    depth: int


# =============================================================================
# State Definition
# =============================================================================

class EntryPointTracerState(TypedDict):
    """State for entry point tracer workflow."""

    # Input - one of these should be provided
    route_url: Optional[str]
    http_verb: str
    entry_point_id: Optional[int]
    codebase_id: int

    # Resolved entry point
    entry_point: Optional[dict]

    # Trace results
    call_chain: list[dict]  # Ordered steps from entry to persistence
    database_operations: list[dict]
    service_calls: list[dict]
    service_boundaries: list[str]  # Unique services crossed

    # Analysis
    total_depth: int
    reaches_persistence: bool
    read_operations: list[dict]
    write_operations: list[dict]

    # Output
    flow_diagram: str  # Mermaid diagram
    summary: str

    # Workflow tracking
    current_phase: str
    errors: list[str]


# =============================================================================
# Workflow Nodes
# =============================================================================

def resolve_entry_point(state: EntryPointTracerState) -> dict:
    """
    Phase 1: Resolve the entry point from route URL or ID.
    """
    codebase_id = state["codebase_id"]

    # If we have an entry point ID, fetch it directly
    if state.get("entry_point_id"):
        result = call_mcp_tool("code/get_entry_point", {
            "entryPointId": state["entry_point_id"]
        })
        if result.get("success"):
            return {
                "entry_point": result["data"],
                "current_phase": "trace"
            }

    # Otherwise, find by route URL
    route_url = state.get("route_url")
    http_verb = state.get("http_verb", "GET")

    if not route_url:
        return {
            "current_phase": "error",
            "errors": ["Either route_url or entry_point_id must be provided"]
        }

    result = call_mcp_tool("code/find_entry_point_for_route", {
        "routeUrl": route_url,
        "httpVerb": http_verb,
        "codebaseId": codebase_id
    })

    if result.get("success") and result.get("data"):
        return {
            "entry_point": result["data"],
            "current_phase": "trace"
        }
    else:
        return {
            "current_phase": "error",
            "errors": [f"Could not find entry point for {http_verb} {route_url}"]
        }


def trace_to_persistence(state: EntryPointTracerState) -> dict:
    """
    Phase 2: Trace the entry point through to persistence layer.
    """
    entry_point = state.get("entry_point")
    if not entry_point:
        return {"current_phase": "error", "errors": ["No entry point resolved"]}

    entry_point_id = entry_point.get("id")

    # Use the deep trace tool
    result = call_mcp_tool("code/trace_entry_point", {
        "entryPointId": entry_point_id,
        "maxDepth": 12
    })

    if not result.get("success"):
        return {
            "current_phase": "error",
            "errors": ["Failed to trace entry point"]
        }

    trace_data = result.get("data", {})

    # Extract call chain
    call_chain = []
    for step in trace_data.get("callChain", []):
        call_chain.append({
            "node_id": step.get("nodeId"),
            "name": step.get("name"),
            "node_type": step.get("type"),
            "file_path": step.get("filePath"),
            "depth": step.get("depth", 0),
            "is_service_boundary": step.get("isServiceBoundary", False),
            "service_name": step.get("serviceName")
        })

    # Extract database operations
    database_operations = []
    for op in trace_data.get("databaseOperations", []):
        database_operations.append({
            "entity_name": op.get("entityName"),
            "operation_type": op.get("operationType", "unknown"),
            "depth": op.get("depth", 0),
            "accessor_name": op.get("accessorName")
        })

    # Extract service calls
    service_calls = []
    for call in trace_data.get("serviceCalls", []):
        service_calls.append({
            "source_service": call.get("sourceService"),
            "target_service": call.get("targetService"),
            "endpoint": call.get("endpoint"),
            "http_verb": call.get("httpVerb"),
            "depth": call.get("depth", 0)
        })

    # Identify unique services crossed
    services = set()
    for step in call_chain:
        if step.get("service_name"):
            services.add(step["service_name"])
    for call in service_calls:
        services.add(call.get("source_service", ""))
        services.add(call.get("target_service", ""))
    services.discard("")

    return {
        "call_chain": call_chain,
        "database_operations": database_operations,
        "service_calls": service_calls,
        "service_boundaries": list(services),
        "total_depth": max((s.get("depth", 0) for s in call_chain), default=0),
        "reaches_persistence": len(database_operations) > 0,
        "current_phase": "analyze"
    }


def analyze_operations(state: EntryPointTracerState) -> dict:
    """
    Phase 3: Analyze and categorize the operations.
    """
    database_operations = state.get("database_operations", [])

    read_operations = [
        op for op in database_operations
        if op.get("operation_type") in ["read", "READ", "READS_FROM"]
    ]

    write_operations = [
        op for op in database_operations
        if op.get("operation_type") in ["write", "WRITE", "WRITES_TO", "both", "BOTH"]
    ]

    return {
        "read_operations": read_operations,
        "write_operations": write_operations,
        "current_phase": "diagram"
    }


def generate_flow_diagram(state: EntryPointTracerState) -> dict:
    """
    Phase 4: Generate a Mermaid flow diagram of the trace.
    """
    entry_point = state.get("entry_point", {})
    call_chain = state.get("call_chain", [])
    database_operations = state.get("database_operations", [])
    service_calls = state.get("service_calls", [])

    lines = [
        "```mermaid",
        "flowchart TD",
        f"    EP[\"🌐 {entry_point.get('httpVerb', 'GET')} {entry_point.get('route', '/unknown')}\"]"
    ]

    # Add call chain nodes
    prev_node = "EP"
    current_service = None

    for i, step in enumerate(call_chain[:15]):  # Limit to 15 steps for readability
        node_id = f"N{i}"
        name = step.get("name", "unknown")[:30]  # Truncate long names
        node_type = step.get("node_type", "")

        # Check for service boundary
        service_name = step.get("service_name")
        if service_name and service_name != current_service:
            current_service = service_name
            lines.append(f"    subgraph {service_name.replace(' ', '_')}")

        # Style based on type
        if "Controller" in name:
            lines.append(f"    {node_id}[\"📋 {name}\"]")
        elif "Service" in name:
            lines.append(f"    {node_id}[\"⚙️ {name}\"]")
        elif "Repository" in name or "Context" in name:
            lines.append(f"    {node_id}[\"💾 {name}\"]")
        else:
            lines.append(f"    {node_id}[\"{name}\"]")

        lines.append(f"    {prev_node} --> {node_id}")
        prev_node = node_id

    # Close any open subgraphs
    if current_service:
        lines.append("    end")

    # Add database operations
    if database_operations:
        lines.append("    subgraph Database")
        for i, op in enumerate(database_operations[:5]):
            db_id = f"DB{i}"
            entity = op.get("entity_name", "unknown")
            op_type = op.get("operation_type", "")
            emoji = "📖" if "read" in op_type.lower() else "✏️"
            lines.append(f"    {db_id}[(\"{emoji} {entity}\")]")
            lines.append(f"    {prev_node} --> {db_id}")
        lines.append("    end")

    lines.append("```")

    return {
        "flow_diagram": "\n".join(lines),
        "current_phase": "summarize"
    }


def generate_summary(state: EntryPointTracerState) -> dict:
    """
    Phase 5: Generate the final summary.
    """
    entry_point = state.get("entry_point", {})
    call_chain = state.get("call_chain", [])
    service_boundaries = state.get("service_boundaries", [])
    read_ops = state.get("read_operations", [])
    write_ops = state.get("write_operations", [])
    service_calls = state.get("service_calls", [])

    route = entry_point.get("route", "unknown")
    verb = entry_point.get("httpVerb", "GET")

    summary_lines = [
        f"## Entry Point Trace: {verb} {route}",
        "",
        "### Overview",
        f"- **Controller**: {entry_point.get('controller', 'unknown')}",
        f"- **Action**: {entry_point.get('action', 'unknown')}",
        f"- **Call Depth**: {state.get('total_depth', 0)} levels",
        f"- **Reaches Database**: {'✅ Yes' if state.get('reaches_persistence') else '❌ No'}",
        f"- **Services Crossed**: {len(service_boundaries)}",
        "",
    ]

    if service_boundaries:
        summary_lines.extend([
            "### Services Involved",
            *[f"- {s}" for s in service_boundaries],
            ""
        ])

    if service_calls:
        summary_lines.extend([
            "### Cross-Service Calls",
            *[f"- {c['source_service']} → {c['http_verb']} {c['target_service']}{c['endpoint']}"
              for c in service_calls[:5]],
            ""
        ])

    if read_ops:
        summary_lines.extend([
            "### Database Reads",
            *[f"- `{op['entity_name']}` via {op.get('accessor_name', 'unknown')}" for op in read_ops[:5]],
            ""
        ])

    if write_ops:
        summary_lines.extend([
            "### Database Writes",
            *[f"- `{op['entity_name']}` via {op.get('accessor_name', 'unknown')}" for op in write_ops[:5]],
            ""
        ])

    # Add the diagram
    summary_lines.extend([
        "### Execution Flow",
        state.get("flow_diagram", "No diagram generated"),
    ])

    return {
        "summary": "\n".join(summary_lines),
        "current_phase": "complete"
    }


def handle_error(state: EntryPointTracerState) -> dict:
    """Handle errors in the workflow."""
    errors = state.get("errors", ["Unknown error"])
    return {
        "summary": f"Trace failed: {'; '.join(errors)}",
        "flow_diagram": "",
        "current_phase": "complete"
    }


def route_after_resolve_entry_point(state: EntryPointTracerState) -> str:
    """
    Route after resolving entry point.

    Possible routes:
    - trace_to_persistence: Entry point found, start tracing
    - handle_error: Entry point not found
    """
    entry_point = state.get("entry_point")
    errors = state.get("errors", [])

    if errors or not entry_point:
        return "handle_error"

    return "trace_to_persistence"


def route_after_trace(state: EntryPointTracerState) -> str:
    """
    Route after tracing to persistence.

    Possible routes:
    - analyze_operations: Trace succeeded, analyze what we found
    - generate_summary: No call chain found (simple endpoint)
    - handle_error: Trace failed
    """
    errors = state.get("errors", [])
    if errors:
        return "handle_error"

    call_chain = state.get("call_chain", [])
    database_operations = state.get("database_operations", [])

    # If no call chain, generate summary directly
    if not call_chain and not database_operations:
        return "generate_summary"

    return "analyze_operations"


def route_after_analyze(state: EntryPointTracerState) -> str:
    """
    Route after analyzing operations.

    Possible routes:
    - generate_flow_diagram: Operations analyzed, create visualization
    - generate_summary: Skip diagram if very simple trace
    """
    call_chain = state.get("call_chain", [])
    database_operations = state.get("database_operations", [])

    # If very simple (< 3 steps), might skip diagram
    if len(call_chain) < 2 and not database_operations:
        return "generate_summary"

    return "generate_flow_diagram"


def route_after_diagram(state: EntryPointTracerState) -> str:
    """
    Route after generating flow diagram.

    Possible routes:
    - generate_summary: Always generate final summary
    """
    return "generate_summary"


# Routing map for conditional edges - used by graphs.py
ROUTING_MAP = {
    "resolve_entry_point": {
        "function": route_after_resolve_entry_point,
        "edges": {
            "trace_to_persistence": "Entry point found, trace call chain",
            "handle_error": "Entry point not found"
        }
    },
    "trace_to_persistence": {
        "function": route_after_trace,
        "edges": {
            "analyze_operations": "Trace complete, analyze operations",
            "generate_summary": "Simple endpoint, no call chain",
            "handle_error": "Trace failed"
        }
    },
    "analyze_operations": {
        "function": route_after_analyze,
        "edges": {
            "generate_flow_diagram": "Generate visual diagram",
            "generate_summary": "Simple trace, skip diagram"
        }
    },
    "generate_flow_diagram": {
        "function": route_after_diagram,
        "edges": {
            "generate_summary": "Generate final report"
        }
    }
}


def route_phase(state: EntryPointTracerState) -> str:
    """
    Route to next phase based on state conditions.

    This function dispatches to the appropriate routing function based
    on the current phase. Each routing function examines actual state
    values to determine the next step.
    """
    phase = state.get("current_phase", "start")

    # Map phase to routing config
    phase_to_node = {
        "start": "resolve_entry_point",
        "trace": "trace_to_persistence",
        "analyze": "analyze_operations",
        "diagram": "generate_flow_diagram"
    }

    # Get the node name for this phase
    node_name = phase_to_node.get(phase)
    if node_name and node_name in ROUTING_MAP:
        return ROUTING_MAP[node_name]["function"](state)

    # Handle terminal/error phases
    if phase == "error":
        return "handle_error"

    if phase == "summarize":
        return "generate_summary"

    if phase == "complete":
        return END

    return END


# =============================================================================
# Graph Construction
# =============================================================================

def create_entry_point_tracer_graph():
    """Create the entry point tracer workflow graph."""

    workflow = StateGraph(EntryPointTracerState)

    # Add all nodes
    workflow.add_node("resolve_entry_point", resolve_entry_point)
    workflow.add_node("trace_to_persistence", trace_to_persistence)
    workflow.add_node("analyze_operations", analyze_operations)
    workflow.add_node("generate_flow_diagram", generate_flow_diagram)
    workflow.add_node("generate_summary", generate_summary)
    workflow.add_node("handle_error", handle_error)

    # Linear flow with error handling
    workflow.add_edge(START, "resolve_entry_point")
    workflow.add_conditional_edges("resolve_entry_point", route_phase)
    workflow.add_conditional_edges("trace_to_persistence", route_phase)
    workflow.add_conditional_edges("analyze_operations", route_phase)
    workflow.add_conditional_edges("generate_flow_diagram", route_phase)
    workflow.add_edge("generate_summary", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


# =============================================================================
# Convenience Functions
# =============================================================================

def trace_route(
    route_url: str,
    codebase_id: int,
    http_verb: str = "GET"
) -> EntryPointTracerState:
    """
    Trace an API route through to persistence.

    Args:
        route_url: The route URL pattern (e.g., 'api/v1/users/{id}')
        codebase_id: ID of the codebase
        http_verb: HTTP verb (GET, POST, PUT, DELETE, etc.)

    Returns:
        Final state with trace results
    """
    graph = create_entry_point_tracer_graph()

    initial_state: EntryPointTracerState = {
        "route_url": route_url,
        "http_verb": http_verb,
        "entry_point_id": None,
        "codebase_id": codebase_id,
        "entry_point": None,
        "call_chain": [],
        "database_operations": [],
        "service_calls": [],
        "service_boundaries": [],
        "total_depth": 0,
        "reaches_persistence": False,
        "read_operations": [],
        "write_operations": [],
        "flow_diagram": "",
        "summary": "",
        "current_phase": "start",
        "errors": []
    }

    return graph.invoke(initial_state)


def trace_entry_point(
    entry_point_id: int,
    codebase_id: int
) -> EntryPointTracerState:
    """
    Trace an entry point by ID through to persistence.

    Args:
        entry_point_id: ID of the entry point
        codebase_id: ID of the codebase

    Returns:
        Final state with trace results
    """
    graph = create_entry_point_tracer_graph()

    initial_state: EntryPointTracerState = {
        "route_url": None,
        "http_verb": "GET",
        "entry_point_id": entry_point_id,
        "codebase_id": codebase_id,
        "entry_point": None,
        "call_chain": [],
        "database_operations": [],
        "service_calls": [],
        "service_boundaries": [],
        "total_depth": 0,
        "reaches_persistence": False,
        "read_operations": [],
        "write_operations": [],
        "flow_diagram": "",
        "summary": "",
        "current_phase": "start",
        "errors": []
    }

    return graph.invoke(initial_state)
