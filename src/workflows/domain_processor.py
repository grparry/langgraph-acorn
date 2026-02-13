"""
Domain Processor Subgraph

Processes all migration work within a single domain.
Uses the Send API to fan-out story execution in parallel.

A domain represents a logical grouping of related code (e.g., "authentication",
"user-management", "payment-processing"). Processing domains independently
allows for:
1. Parallel execution across domains
2. Domain-level error isolation
3. Better progress tracking
4. Manageable batch sizes

This subgraph:
1. Loads deltas for the domain (paginated)
2. Generates stories for unblocked deltas
3. Fans out to execute stories in parallel (via Send API)
4. Aggregates results
5. Updates domain-level metrics
"""

from typing import TypedDict, Optional, Annotated
from enum import Enum
from dataclasses import dataclass, field
import operator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from ..mcp_adapter import call_mcp_tool
from .story_executor import StoryExecutorState, StoryResult, StoryStatus


# =============================================================================
# Types
# =============================================================================

class DomainStatus(str, Enum):
    PENDING = "pending"
    LOADING = "loading"
    GENERATING = "generating"
    EXECUTING = "executing"
    AGGREGATING = "aggregating"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass
class DomainResult:
    """Result of processing a domain."""
    domain_id: str
    domain_name: str
    status: DomainStatus
    stories_generated: int
    stories_completed: int
    stories_failed: int
    stories_skipped: int
    progress_delta: float  # Change in loss for this domain
    blocking_issues: list[str]


# =============================================================================
# State Definition
# =============================================================================

class DomainProcessorState(TypedDict):
    """State for processing a single domain."""

    # Input - provided by parent coordinator
    domain_id: str
    domain_name: str
    legacy_codebase_id: int
    target_codebase_id: int
    batch_size: int  # Max stories to process in parallel
    max_stories_per_iteration: int

    # Delta loading (paginated)
    deltas: list[dict]
    deltas_loaded: int
    total_deltas: int
    unblocked_deltas: list[dict]

    # Story generation
    generated_stories: list[dict]

    # Parallel execution results (aggregated via operator.add)
    story_results: Annotated[list[dict], operator.add]

    # Aggregated metrics
    stories_completed: int
    stories_failed: int
    stories_skipped: int
    total_progress: float  # Sum of distance reductions

    # Domain-level metrics
    domain_loss_before: float
    domain_loss_after: float

    # Blocking analysis
    blocking_issues: list[str]

    # Status tracking
    status: str
    error_message: Optional[str]
    current_phase: str


# =============================================================================
# Node Functions
# =============================================================================

def load_domain_deltas(state: DomainProcessorState) -> dict:
    """
    Load migration deltas for this domain with pagination.
    """
    domain_id = state["domain_id"]
    legacy_id = state["legacy_codebase_id"]
    target_id = state["target_codebase_id"]
    batch_size = state.get("batch_size", 20)
    offset = state.get("deltas_loaded", 0)

    # Query deltas for this domain
    result = call_mcp_tool("graph/query_nodes", {
        "nodeType": "MIGRATION_DELTA",
        "filters": {
            "domain_id": domain_id,
            "target_codebase_id": target_id
        },
        "limit": batch_size,
        "offset": offset
    })

    if not result.get("success"):
        return {
            "status": DomainStatus.FAILED.value,
            "error_message": f"Failed to load deltas: {result.get('error')}",
            "current_phase": "failed"
        }

    data = result.get("data", {})
    deltas = data.get("nodes", [])
    total = data.get("total", len(deltas))

    # Compute domain loss before processing
    loss_before = sum(
        d.get("properties", {}).get("distance", 1.0) *
        d.get("properties", {}).get("active_lines", 1)
        for d in deltas
    )

    return {
        "deltas": deltas,
        "deltas_loaded": offset + len(deltas),
        "total_deltas": total,
        "domain_loss_before": loss_before,
        "status": DomainStatus.LOADING.value,
        "current_phase": "find_unblocked"
    }


def find_unblocked_deltas(state: DomainProcessorState) -> dict:
    """
    Filter deltas to find those ready for work.
    A delta is unblocked if all its dependencies are modernized.
    """
    deltas = state.get("deltas", [])

    # Build set of modernized node IDs
    modernized = set()
    for delta in deltas:
        props = delta.get("properties", {})
        if props.get("migration_state") in ["modernized", "verified"]:
            modernized.add(delta.get("nodeId"))

    # Find unblocked
    unblocked = []
    blocking_issues = []

    for delta in deltas:
        props = delta.get("properties", {})
        state_val = props.get("migration_state", "legacy")

        # Skip already done
        if state_val in ["modernized", "verified", "fully_superseded"]:
            continue

        # Check dependencies
        blocked_by = props.get("blocked_by", [])
        unmet_deps = [dep for dep in blocked_by if dep not in modernized]

        if not unmet_deps:
            unblocked.append(delta)
        else:
            blocking_issues.append(
                f"Delta {delta.get('nodeId')} blocked by: {', '.join(map(str, unmet_deps[:3]))}"
            )

    max_stories = state.get("max_stories_per_iteration", 10)
    unblocked = unblocked[:max_stories]

    return {
        "unblocked_deltas": unblocked,
        "blocking_issues": blocking_issues[:10],  # Limit for readability
        "current_phase": "generate_stories" if unblocked else "check_blocked"
    }


def generate_stories(state: DomainProcessorState) -> dict:
    """
    Generate migration stories for unblocked deltas.
    """
    unblocked = state.get("unblocked_deltas", [])
    target_id = state["target_codebase_id"]
    domain_name = state["domain_name"]

    stories = []
    for delta in unblocked:
        props = delta.get("properties", {})
        delta_id = delta.get("nodeId")
        distance = props.get("distance", 1.0)

        # Get target component info
        target_component_id = props.get("target_component_id")

        story = {
            "story_id": f"story-{domain_name}-{delta_id}",
            "delta_node_id": delta_id,
            "domain": domain_name,
            "title": f"Migrate {props.get('name', 'component')} in {domain_name}",
            "description": f"Migrate legacy component to target. Current distance: {distance:.2f}",
            "acceptance_criteria": [
                "All existing functionality preserved",
                "Tests pass",
                f"Migration distance reduced below {distance * 0.5:.2f}"
            ],
            "target_component_id": target_component_id,
            "legacy_codebase_id": state["legacy_codebase_id"],
            "target_codebase_id": target_id,
            "old_distance": distance,
            "priority": (1 - distance) * props.get("business_weight", 0.5)
        }
        stories.append(story)

    # Sort by priority
    stories.sort(key=lambda s: s["priority"], reverse=True)

    return {
        "generated_stories": stories,
        "status": DomainStatus.GENERATING.value,
        "current_phase": "execute_parallel"
    }


def fan_out_stories(state: DomainProcessorState) -> list[Send]:
    """
    Use Send API to fan-out story execution in parallel.

    This is the key to parallel processing - each story
    is sent to its own story_executor instance.
    """
    stories = state.get("generated_stories", [])
    batch_size = state.get("batch_size", 5)

    # Limit parallelism to batch_size
    batch = stories[:batch_size]

    # Create Send commands for each story
    sends = []
    for story in batch:
        # Each Send creates a parallel branch
        sends.append(Send(
            "execute_single_story",
            {
                # Pass story data to the executor
                "story_id": story["story_id"],
                "delta_node_id": story["delta_node_id"],
                "domain": story["domain"],
                "title": story["title"],
                "description": story["description"],
                "acceptance_criteria": story["acceptance_criteria"],
                "target_component_id": story["target_component_id"],
                "legacy_codebase_id": story["legacy_codebase_id"],
                "target_codebase_id": story["target_codebase_id"],
                "old_distance": story["old_distance"]
            }
        ))

    return sends


def execute_single_story(state: dict) -> dict:
    """
    Execute a single story using the story_executor subgraph.

    This node is invoked via Send API - each invocation runs
    in parallel and results are aggregated.
    """
    from .story_executor import story_executor, StoryExecutorState, StoryStatus

    # Build initial state for the subgraph
    initial_state: StoryExecutorState = {
        "story_id": state["story_id"],
        "delta_node_id": state["delta_node_id"],
        "domain": state["domain"],
        "title": state["title"],
        "description": state["description"],
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "target_component_id": state["target_component_id"],
        "legacy_codebase_id": state["legacy_codebase_id"],
        "target_codebase_id": state["target_codebase_id"],
        "component_analysis": None,
        "migration_plan": None,
        "generated_changes": [],
        "applied_changes": [],
        "rollback_info": [],
        "test_results": None,
        "tests_passed": 0,
        "tests_failed": 0,
        "validation_result": None,
        "old_distance": state.get("old_distance", 1.0),
        "new_distance": 1.0,
        "status": StoryStatus.PENDING.value,
        "error_message": None,
        "current_phase": "analyze"
    }

    # Execute the subgraph
    result = story_executor.invoke(initial_state)

    # Return result for aggregation
    # The Annotated[list[dict], operator.add] will collect these
    return {
        "story_results": [{
            "story_id": result["story_id"],
            "delta_node_id": result["delta_node_id"],
            "status": result["status"],
            "old_distance": result.get("old_distance", 1.0),
            "new_distance": result.get("new_distance", 1.0),
            "files_modified": [c["file_path"] for c in result.get("applied_changes", [])],
            "tests_passed": result.get("tests_passed", 0),
            "tests_failed": result.get("tests_failed", 0),
            "error_message": result.get("error_message")
        }]
    }


def aggregate_results(state: DomainProcessorState) -> dict:
    """
    Aggregate results from parallel story executions.
    """
    results = state.get("story_results", [])

    completed = 0
    failed = 0
    skipped = 0
    total_progress = 0.0

    for result in results:
        status = result.get("status", "")
        if status == StoryStatus.COMPLETED.value:
            completed += 1
            progress = result.get("old_distance", 1.0) - result.get("new_distance", 1.0)
            total_progress += max(0, progress)
        elif status == StoryStatus.FAILED.value:
            failed += 1
        elif status == StoryStatus.SKIPPED.value:
            skipped += 1

    # Compute domain loss after
    domain_loss_before = state.get("domain_loss_before", 0.0)
    domain_loss_after = domain_loss_before - total_progress

    return {
        "stories_completed": completed,
        "stories_failed": failed,
        "stories_skipped": skipped,
        "total_progress": total_progress,
        "domain_loss_after": domain_loss_after,
        "status": DomainStatus.AGGREGATING.value,
        "current_phase": "finalize"
    }


def check_blocked(state: DomainProcessorState) -> dict:
    """
    Handle case where no unblocked deltas exist.
    Analyze what's blocking progress.
    """
    blocking_issues = state.get("blocking_issues", [])
    deltas = state.get("deltas", [])

    # Check if all done
    all_done = all(
        d.get("properties", {}).get("migration_state") in ["modernized", "verified", "fully_superseded"]
        for d in deltas
    )

    if all_done:
        return {
            "status": DomainStatus.COMPLETED.value,
            "current_phase": "finalize"
        }

    return {
        "status": DomainStatus.BLOCKED.value,
        "blocking_issues": blocking_issues or ["Unknown blocking condition"],
        "current_phase": "finalize"
    }


def finalize_domain(state: DomainProcessorState) -> dict:
    """
    Finalize domain processing and prepare result for parent.
    """
    status = state.get("status", DomainStatus.COMPLETED.value)

    return {
        "status": status,
        "current_phase": "done"
    }


def handle_failure(state: DomainProcessorState) -> dict:
    """
    Handle domain processing failure.
    """
    return {
        "status": DomainStatus.FAILED.value,
        "current_phase": "done"
    }


# =============================================================================
# Routing
# =============================================================================

def route_after_load(state: DomainProcessorState) -> str:
    if state.get("current_phase") == "failed":
        return "handle_failure"
    return "find_unblocked_deltas"


def route_after_find_unblocked(state: DomainProcessorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "generate_stories":
        return "generate_stories"
    return "check_blocked"


def route_after_generate(state: DomainProcessorState) -> str:
    return "fan_out_stories"


def route_after_aggregate(state: DomainProcessorState) -> str:
    return "finalize_domain"


ROUTING_MAP = {
    "load_domain_deltas": {
        "function": route_after_load,
        "edges": {
            "find_unblocked_deltas": "Deltas loaded, find unblocked",
            "handle_failure": "Failed to load deltas"
        }
    },
    "find_unblocked_deltas": {
        "function": route_after_find_unblocked,
        "edges": {
            "generate_stories": "Unblocked deltas found",
            "check_blocked": "No unblocked deltas"
        }
    },
    "generate_stories": {
        "function": route_after_generate,
        "edges": {
            "fan_out_stories": "Stories generated, execute in parallel"
        }
    },
    "aggregate_results": {
        "function": route_after_aggregate,
        "edges": {
            "finalize_domain": "Results aggregated"
        }
    }
}


# =============================================================================
# Graph Construction
# =============================================================================

def create_domain_processor_graph():
    """
    Create the domain processor subgraph.

    Uses Send API to fan-out story execution in parallel,
    then aggregates results.
    """
    workflow = StateGraph(DomainProcessorState)

    # Add nodes
    workflow.add_node("load_domain_deltas", load_domain_deltas)
    workflow.add_node("find_unblocked_deltas", find_unblocked_deltas)
    workflow.add_node("generate_stories", generate_stories)
    workflow.add_node("execute_single_story", execute_single_story)
    workflow.add_node("aggregate_results", aggregate_results)
    workflow.add_node("check_blocked", check_blocked)
    workflow.add_node("finalize_domain", finalize_domain)
    workflow.add_node("handle_failure", handle_failure)

    # Add edges
    workflow.add_edge(START, "load_domain_deltas")
    workflow.add_conditional_edges("load_domain_deltas", route_after_load)
    workflow.add_conditional_edges("find_unblocked_deltas", route_after_find_unblocked)

    # Fan-out: generate_stories -> fan_out_stories -> execute_single_story (parallel)
    workflow.add_conditional_edges("generate_stories", fan_out_stories)

    # Fan-in: all execute_single_story results go to aggregate_results
    workflow.add_edge("execute_single_story", "aggregate_results")
    workflow.add_conditional_edges("aggregate_results", route_after_aggregate)

    workflow.add_edge("check_blocked", "finalize_domain")
    workflow.add_edge("finalize_domain", END)
    workflow.add_edge("handle_failure", END)

    return workflow.compile()


# Export the compiled subgraph
domain_processor = create_domain_processor_graph()


def process_domain(domain_input: dict) -> DomainResult:
    """
    Convenience function to process a single domain.

    Args:
        domain_input: Dict with domain configuration

    Returns:
        DomainResult with processing outcome
    """
    initial_state: DomainProcessorState = {
        "domain_id": domain_input["domain_id"],
        "domain_name": domain_input["domain_name"],
        "legacy_codebase_id": domain_input["legacy_codebase_id"],
        "target_codebase_id": domain_input["target_codebase_id"],
        "batch_size": domain_input.get("batch_size", 5),
        "max_stories_per_iteration": domain_input.get("max_stories_per_iteration", 10),
        "deltas": [],
        "deltas_loaded": 0,
        "total_deltas": 0,
        "unblocked_deltas": [],
        "generated_stories": [],
        "story_results": [],
        "stories_completed": 0,
        "stories_failed": 0,
        "stories_skipped": 0,
        "total_progress": 0.0,
        "domain_loss_before": 0.0,
        "domain_loss_after": 0.0,
        "blocking_issues": [],
        "status": DomainStatus.PENDING.value,
        "error_message": None,
        "current_phase": "load"
    }

    result = domain_processor.invoke(initial_state)

    return DomainResult(
        domain_id=result["domain_id"],
        domain_name=result["domain_name"],
        status=DomainStatus(result["status"]),
        stories_generated=len(result.get("generated_stories", [])),
        stories_completed=result.get("stories_completed", 0),
        stories_failed=result.get("stories_failed", 0),
        stories_skipped=result.get("stories_skipped", 0),
        progress_delta=result.get("total_progress", 0.0),
        blocking_issues=result.get("blocking_issues", [])
    )
