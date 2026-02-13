"""
Migration Coordinator - Top-Level Orchestrator

The outermost graph in the hierarchical migration system.
Manages the overall migration lifecycle across multiple domains.

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│                    MIGRATION COORDINATOR                         │
│  (Tracks overall progress, manages batches, handles failures)   │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│ DOMAIN BATCH  │ │ DOMAIN BATCH  │ │ DOMAIN BATCH  │
│   PROCESSOR   │ │   PROCESSOR   │ │   PROCESSOR   │  (parallel)
└───────┬───────┘ └───────┬───────┘ └───────┬───────┘
        │                 │                 │
   ┌────┴────┐       ┌────┴────┐       ┌────┴────┐
   ▼         ▼       ▼         ▼       ▼         ▼
┌─────┐   ┌─────┐ ┌─────┐   ┌─────┐ ┌─────┐   ┌─────┐
│Story│   │Story│ │Story│   │Story│ │Story│   │Story│
│Exec │   │Exec │ │Exec │   │Exec │ │Exec │   │Exec │  (parallel)
└─────┘   └─────┘ └─────┘   └─────┘ └─────┘   └─────┘

This coordinator:
1. Discovers all domains in the migration scope
2. Batches domains for parallel processing
3. Fans out to domain processors via Send API
4. Aggregates results and tracks global progress
5. Manages iterations until convergence
6. Handles cross-domain dependencies
7. Provides human checkpoints for major decisions
"""

from typing import TypedDict, Optional, Annotated
from enum import Enum
from dataclasses import dataclass, field
import operator
from datetime import datetime

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command, Send

from ..mcp_adapter import call_mcp_tool
from .domain_processor import DomainProcessorState, DomainStatus


# =============================================================================
# Types
# =============================================================================

class MigrationStatus(str, Enum):
    INITIALIZING = "initializing"
    DISCOVERING = "discovering"
    PLANNING = "planning"
    EXECUTING = "executing"
    AGGREGATING = "aggregating"
    CONVERGING = "converging"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class MigrationMetrics:
    """Global migration metrics."""
    total_domains: int
    domains_completed: int
    domains_blocked: int
    domains_failed: int
    total_stories: int
    stories_completed: int
    stories_failed: int
    global_loss: float
    loss_reduction: float
    iteration: int


# =============================================================================
# State Definition
# =============================================================================

class MigrationCoordinatorState(TypedDict):
    """State for the top-level migration coordinator."""

    # Configuration
    migration_id: str
    migration_name: str
    legacy_codebase_ids: list[int]
    target_codebase_id: int
    target_codebase_name: str

    # Batching configuration
    domain_batch_size: int  # Domains to process in parallel
    story_batch_size: int   # Stories per domain in parallel
    max_iterations: int

    # Domain discovery
    all_domains: list[dict]  # All domains in scope
    domains_by_status: dict  # {status: [domain_ids]}
    pending_domains: list[dict]  # Domains not yet processed this iteration
    current_batch: list[dict]  # Domains being processed

    # Parallel execution results (aggregated via operator.add)
    domain_results: Annotated[list[dict], operator.add]

    # Global metrics
    iteration: int
    global_loss: float
    loss_history: list[float]
    total_stories_completed: int
    total_stories_failed: int

    # Cross-domain dependency tracking
    domain_dependencies: dict  # {domain_id: [depends_on_domain_ids]}
    dependency_order: list[str]  # Topological order of domains

    # Convergence tracking
    converged: bool
    convergence_threshold: float
    consecutive_no_progress: int

    # Human review
    needs_human_review: bool
    review_reason: Optional[str]
    human_decision: Optional[str]

    # Status tracking
    status: str
    error_message: Optional[str]
    current_phase: str

    # Timing
    started_at: Optional[str]
    completed_at: Optional[str]


# =============================================================================
# Node Functions
# =============================================================================

def initialize_migration(state: MigrationCoordinatorState) -> dict:
    """
    Initialize the migration - validate inputs and set up tracking.
    """
    legacy_ids = state.get("legacy_codebase_ids", [])
    target_id = state.get("target_codebase_id")

    if not legacy_ids or not target_id:
        return {
            "status": MigrationStatus.FAILED.value,
            "error_message": "Missing legacy_codebase_ids or target_codebase_id",
            "current_phase": "failed"
        }

    # Verify codebases exist
    for codebase_id in legacy_ids + [target_id]:
        result = call_mcp_tool("codebase/get", {"codebaseId": codebase_id})
        if not result.get("success"):
            return {
                "status": MigrationStatus.FAILED.value,
                "error_message": f"Codebase {codebase_id} not found",
                "current_phase": "failed"
            }

    return {
        "status": MigrationStatus.INITIALIZING.value,
        "started_at": datetime.now().isoformat(),
        "iteration": 0,
        "loss_history": [],
        "total_stories_completed": 0,
        "total_stories_failed": 0,
        "converged": False,
        "consecutive_no_progress": 0,
        "current_phase": "discover_domains"
    }


def discover_domains(state: MigrationCoordinatorState) -> dict:
    """
    Discover all domains that need migration.
    A domain is a logical grouping of related code.
    """
    legacy_ids = state["legacy_codebase_ids"]
    target_id = state["target_codebase_id"]

    # Query for all unique domains in the migration deltas
    result = call_mcp_tool("graph/query_domains", {
        "legacyCodebaseIds": legacy_ids,
        "targetCodebaseId": target_id
    })

    if not result.get("success"):
        return {
            "status": MigrationStatus.FAILED.value,
            "error_message": f"Failed to discover domains: {result.get('error')}",
            "current_phase": "failed"
        }

    domains = result.get("data", {}).get("domains", [])

    if not domains:
        return {
            "status": MigrationStatus.COMPLETED.value,
            "converged": True,
            "current_phase": "finalize"
        }

    # Compute initial global loss
    total_loss = sum(d.get("total_loss", 0) for d in domains)

    # Analyze cross-domain dependencies
    dep_result = call_mcp_tool("graph/domain_dependencies", {
        "domains": [d["domain_id"] for d in domains],
        "targetCodebaseId": target_id
    })

    domain_deps = {}
    dep_order = []
    if dep_result.get("success"):
        domain_deps = dep_result.get("data", {}).get("dependencies", {})
        dep_order = dep_result.get("data", {}).get("topological_order", [])

    return {
        "all_domains": domains,
        "pending_domains": domains.copy(),
        "domains_by_status": {"pending": [d["domain_id"] for d in domains]},
        "domain_dependencies": domain_deps,
        "dependency_order": dep_order,
        "global_loss": total_loss,
        "loss_history": [total_loss],
        "status": MigrationStatus.DISCOVERING.value,
        "current_phase": "plan_batch"
    }


def plan_domain_batch(state: MigrationCoordinatorState) -> dict:
    """
    Plan the next batch of domains to process.
    Respects cross-domain dependencies and batch size limits.
    """
    pending = state.get("pending_domains", [])
    batch_size = state.get("domain_batch_size", 3)
    domain_deps = state.get("domain_dependencies", {})
    domains_by_status = state.get("domains_by_status", {})

    if not pending:
        # No more pending domains this iteration
        return {
            "current_batch": [],
            "current_phase": "check_iteration_complete"
        }

    # Find domains whose dependencies are satisfied
    completed = set(domains_by_status.get("completed", []))
    ready = []

    for domain in pending:
        domain_id = domain["domain_id"]
        deps = domain_deps.get(domain_id, [])

        # Check if all dependencies are completed
        if all(dep in completed for dep in deps):
            ready.append(domain)

        if len(ready) >= batch_size:
            break

    if not ready:
        # All remaining domains are blocked by dependencies
        return {
            "current_batch": [],
            "needs_human_review": True,
            "review_reason": f"All {len(pending)} remaining domains are blocked by dependencies",
            "current_phase": "human_checkpoint"
        }

    # Remove selected domains from pending
    ready_ids = {d["domain_id"] for d in ready}
    remaining = [d for d in pending if d["domain_id"] not in ready_ids]

    return {
        "current_batch": ready,
        "pending_domains": remaining,
        "status": MigrationStatus.PLANNING.value,
        "current_phase": "execute_batch"
    }


def fan_out_domains(state: MigrationCoordinatorState) -> list[Send]:
    """
    Use Send API to fan-out domain processing in parallel.
    """
    batch = state.get("current_batch", [])

    sends = []
    for domain in batch:
        sends.append(Send(
            "process_single_domain",
            {
                "domain_id": domain["domain_id"],
                "domain_name": domain["domain_name"],
                "legacy_codebase_id": state["legacy_codebase_ids"][0],  # Primary legacy
                "target_codebase_id": state["target_codebase_id"],
                "batch_size": state.get("story_batch_size", 5),
                "max_stories_per_iteration": 10
            }
        ))

    return sends


def process_single_domain(state: dict) -> dict:
    """
    Process a single domain using the domain_processor subgraph.
    Invoked via Send API for parallel execution.
    """
    from .domain_processor import domain_processor, DomainProcessorState, DomainStatus

    initial_state: DomainProcessorState = {
        "domain_id": state["domain_id"],
        "domain_name": state["domain_name"],
        "legacy_codebase_id": state["legacy_codebase_id"],
        "target_codebase_id": state["target_codebase_id"],
        "batch_size": state.get("batch_size", 5),
        "max_stories_per_iteration": state.get("max_stories_per_iteration", 10),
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

    return {
        "domain_results": [{
            "domain_id": result["domain_id"],
            "domain_name": result["domain_name"],
            "status": result["status"],
            "stories_completed": result.get("stories_completed", 0),
            "stories_failed": result.get("stories_failed", 0),
            "stories_skipped": result.get("stories_skipped", 0),
            "progress_delta": result.get("total_progress", 0.0),
            "domain_loss_before": result.get("domain_loss_before", 0.0),
            "domain_loss_after": result.get("domain_loss_after", 0.0),
            "blocking_issues": result.get("blocking_issues", [])
        }]
    }


def aggregate_batch_results(state: MigrationCoordinatorState) -> dict:
    """
    Aggregate results from parallel domain processing.
    """
    results = state.get("domain_results", [])
    domains_by_status = state.get("domains_by_status", {}).copy()

    total_completed = state.get("total_stories_completed", 0)
    total_failed = state.get("total_stories_failed", 0)
    total_progress = 0.0

    for result in results:
        domain_id = result["domain_id"]
        status = result.get("status", "")

        # Update domain status tracking
        for status_key in list(domains_by_status.keys()):
            if domain_id in domains_by_status.get(status_key, []):
                domains_by_status[status_key].remove(domain_id)

        if status == DomainStatus.COMPLETED.value:
            domains_by_status.setdefault("completed", []).append(domain_id)
        elif status == DomainStatus.BLOCKED.value:
            domains_by_status.setdefault("blocked", []).append(domain_id)
        elif status == DomainStatus.FAILED.value:
            domains_by_status.setdefault("failed", []).append(domain_id)
        else:
            domains_by_status.setdefault("in_progress", []).append(domain_id)

        total_completed += result.get("stories_completed", 0)
        total_failed += result.get("stories_failed", 0)
        total_progress += result.get("progress_delta", 0.0)

    # Update global loss
    old_loss = state.get("global_loss", 0.0)
    new_loss = old_loss - total_progress

    return {
        "domains_by_status": domains_by_status,
        "domain_results": [],  # Clear for next batch
        "total_stories_completed": total_completed,
        "total_stories_failed": total_failed,
        "global_loss": new_loss,
        "status": MigrationStatus.AGGREGATING.value,
        "current_phase": "plan_batch"  # Plan next batch
    }


def check_iteration_complete(state: MigrationCoordinatorState) -> dict:
    """
    Check if the current iteration is complete and decide next steps.
    """
    iteration = state.get("iteration", 0)
    global_loss = state.get("global_loss", 0.0)
    loss_history = state.get("loss_history", [])
    domains_by_status = state.get("domains_by_status", {})
    max_iterations = state.get("max_iterations", 100)

    # Update loss history
    loss_history = loss_history + [global_loss]

    # Count domain statuses
    completed_domains = len(domains_by_status.get("completed", []))
    blocked_domains = len(domains_by_status.get("blocked", []))
    failed_domains = len(domains_by_status.get("failed", []))
    total_domains = len(state.get("all_domains", []))

    # Check convergence conditions
    convergence_threshold = state.get("convergence_threshold", 0.01)

    # 1. Loss below threshold
    if global_loss < convergence_threshold:
        return {
            "iteration": iteration + 1,
            "loss_history": loss_history,
            "converged": True,
            "current_phase": "finalize"
        }

    # 2. All domains completed
    if completed_domains >= total_domains:
        return {
            "iteration": iteration + 1,
            "loss_history": loss_history,
            "converged": True,
            "current_phase": "finalize"
        }

    # 3. Check for progress stall
    consecutive_no_progress = state.get("consecutive_no_progress", 0)
    if len(loss_history) >= 2:
        progress = loss_history[-2] - loss_history[-1]
        if progress < convergence_threshold:
            consecutive_no_progress += 1
        else:
            consecutive_no_progress = 0

    # 4. Stalled for too long
    if consecutive_no_progress >= 3:
        return {
            "iteration": iteration + 1,
            "loss_history": loss_history,
            "consecutive_no_progress": consecutive_no_progress,
            "needs_human_review": True,
            "review_reason": f"Migration stalled for {consecutive_no_progress} iterations. "
                           f"Remaining loss: {global_loss:.4f}",
            "current_phase": "human_checkpoint"
        }

    # 5. Max iterations reached
    if iteration >= max_iterations:
        return {
            "iteration": iteration + 1,
            "loss_history": loss_history,
            "needs_human_review": True,
            "review_reason": f"Max iterations ({max_iterations}) reached",
            "current_phase": "human_checkpoint"
        }

    # Continue to next iteration
    # Reset pending domains for domains that aren't completed
    all_domains = state.get("all_domains", [])
    completed_ids = set(domains_by_status.get("completed", []))
    pending = [d for d in all_domains if d["domain_id"] not in completed_ids]

    return {
        "iteration": iteration + 1,
        "loss_history": loss_history,
        "consecutive_no_progress": consecutive_no_progress,
        "pending_domains": pending,
        "current_phase": "plan_batch"
    }


def human_checkpoint(state: MigrationCoordinatorState) -> dict:
    """
    Pause for human review and decision.
    """
    review_reason = state.get("review_reason", "Review required")
    iteration = state.get("iteration", 0)
    global_loss = state.get("global_loss", 0.0)
    domains_by_status = state.get("domains_by_status", {})

    summary = f"""
## Migration Checkpoint - Iteration {iteration}

### Reason for Review
{review_reason}

### Current State
- **Global Loss**: {global_loss:.4f}
- **Domains Completed**: {len(domains_by_status.get('completed', []))}
- **Domains Blocked**: {len(domains_by_status.get('blocked', []))}
- **Domains Failed**: {len(domains_by_status.get('failed', []))}
- **Stories Completed**: {state.get('total_stories_completed', 0)}
- **Stories Failed**: {state.get('total_stories_failed', 0)}

### Options
1. **continue** - Resume migration with current state
2. **replan** - Re-analyze domains and dependencies
3. **skip_blocked** - Mark blocked domains as skipped and continue
4. **abort** - Stop migration
"""

    decision = interrupt(summary)

    if decision == "continue":
        # Reset pending domains and continue
        all_domains = state.get("all_domains", [])
        completed_ids = set(domains_by_status.get("completed", []))
        pending = [d for d in all_domains if d["domain_id"] not in completed_ids]

        return {
            "needs_human_review": False,
            "human_decision": "continue",
            "pending_domains": pending,
            "consecutive_no_progress": 0,
            "current_phase": "plan_batch"
        }

    elif decision == "replan":
        return {
            "needs_human_review": False,
            "human_decision": "replan",
            "current_phase": "discover_domains"
        }

    elif decision == "skip_blocked":
        # Mark blocked as completed (skipped)
        blocked = domains_by_status.get("blocked", [])
        completed = domains_by_status.get("completed", []) + blocked
        new_status = {**domains_by_status, "completed": completed, "blocked": []}

        all_domains = state.get("all_domains", [])
        completed_ids = set(completed)
        pending = [d for d in all_domains if d["domain_id"] not in completed_ids]

        return {
            "needs_human_review": False,
            "human_decision": "skip_blocked",
            "domains_by_status": new_status,
            "pending_domains": pending,
            "current_phase": "plan_batch"
        }

    else:  # abort
        return {
            "needs_human_review": False,
            "human_decision": "abort",
            "current_phase": "finalize"
        }


def finalize_migration(state: MigrationCoordinatorState) -> dict:
    """
    Finalize the migration and generate summary report.
    """
    converged = state.get("converged", False)
    iteration = state.get("iteration", 0)
    global_loss = state.get("global_loss", 0.0)
    loss_history = state.get("loss_history", [])
    domains_by_status = state.get("domains_by_status", {})

    initial_loss = loss_history[0] if loss_history else 0.0
    total_reduction = initial_loss - global_loss
    percent_reduction = (total_reduction / initial_loss * 100) if initial_loss > 0 else 0

    report = f"""
# Migration Complete

## Summary
- **Status**: {"Converged ✅" if converged else "Stopped ⚠️"}
- **Iterations**: {iteration}
- **Initial Loss**: {initial_loss:.4f}
- **Final Loss**: {global_loss:.4f}
- **Reduction**: {total_reduction:.4f} ({percent_reduction:.1f}%)

## Domain Results
- **Completed**: {len(domains_by_status.get('completed', []))}
- **Blocked**: {len(domains_by_status.get('blocked', []))}
- **Failed**: {len(domains_by_status.get('failed', []))}

## Story Execution
- **Completed**: {state.get('total_stories_completed', 0)}
- **Failed**: {state.get('total_stories_failed', 0)}

## Loss Progression
{' → '.join(f'{l:.3f}' for l in loss_history[-10:])}
"""

    return {
        "status": MigrationStatus.COMPLETED.value,
        "completed_at": datetime.now().isoformat(),
        "current_phase": "done"
    }


def handle_failure(state: MigrationCoordinatorState) -> dict:
    """
    Handle migration failure.
    """
    return {
        "status": MigrationStatus.FAILED.value,
        "completed_at": datetime.now().isoformat(),
        "current_phase": "done"
    }


# =============================================================================
# Routing
# =============================================================================

def route_after_initialize(state: MigrationCoordinatorState) -> str:
    if state.get("current_phase") == "failed":
        return "handle_failure"
    return "discover_domains"


def route_after_discover(state: MigrationCoordinatorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "failed":
        return "handle_failure"
    if phase == "finalize":
        return "finalize_migration"
    return "plan_domain_batch"


def route_after_plan(state: MigrationCoordinatorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "human_checkpoint":
        return "human_checkpoint"
    if phase == "check_iteration_complete":
        return "check_iteration_complete"
    return "fan_out_domains"


def route_after_aggregate(state: MigrationCoordinatorState) -> str:
    return "plan_domain_batch"


def route_after_check_iteration(state: MigrationCoordinatorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "finalize":
        return "finalize_migration"
    if phase == "human_checkpoint":
        return "human_checkpoint"
    return "plan_domain_batch"


def route_after_human(state: MigrationCoordinatorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "finalize":
        return "finalize_migration"
    if phase == "discover_domains":
        return "discover_domains"
    return "plan_domain_batch"


ROUTING_MAP = {
    "initialize_migration": {
        "function": route_after_initialize,
        "edges": {
            "discover_domains": "Initialization complete",
            "handle_failure": "Invalid configuration"
        }
    },
    "discover_domains": {
        "function": route_after_discover,
        "edges": {
            "plan_domain_batch": "Domains discovered, start planning",
            "finalize_migration": "No domains to migrate",
            "handle_failure": "Discovery failed"
        }
    },
    "plan_domain_batch": {
        "function": route_after_plan,
        "edges": {
            "fan_out_domains": "Batch planned, execute in parallel",
            "check_iteration_complete": "No more domains in batch",
            "human_checkpoint": "All domains blocked"
        }
    },
    "aggregate_batch_results": {
        "function": route_after_aggregate,
        "edges": {
            "plan_domain_batch": "Results aggregated, plan next batch"
        }
    },
    "check_iteration_complete": {
        "function": route_after_check_iteration,
        "edges": {
            "finalize_migration": "Migration converged",
            "human_checkpoint": "Progress stalled or max iterations",
            "plan_domain_batch": "Continue to next iteration"
        }
    },
    "human_checkpoint": {
        "function": route_after_human,
        "edges": {
            "plan_domain_batch": "Human approved continuation",
            "discover_domains": "Human requested replan",
            "finalize_migration": "Human aborted"
        }
    }
}


# =============================================================================
# Graph Construction
# =============================================================================

def create_migration_coordinator_graph(checkpointer=None):
    """
    Create the top-level migration coordinator graph.

    Uses Send API for parallel domain processing,
    with human checkpoints for major decisions.
    """
    workflow = StateGraph(MigrationCoordinatorState)

    # Add nodes
    workflow.add_node("initialize_migration", initialize_migration)
    workflow.add_node("discover_domains", discover_domains)
    workflow.add_node("plan_domain_batch", plan_domain_batch)
    workflow.add_node("process_single_domain", process_single_domain)
    workflow.add_node("aggregate_batch_results", aggregate_batch_results)
    workflow.add_node("check_iteration_complete", check_iteration_complete)
    workflow.add_node("human_checkpoint", human_checkpoint)
    workflow.add_node("finalize_migration", finalize_migration)
    workflow.add_node("handle_failure", handle_failure)

    # Add edges
    workflow.add_edge(START, "initialize_migration")
    workflow.add_conditional_edges("initialize_migration", route_after_initialize)
    workflow.add_conditional_edges("discover_domains", route_after_discover)

    # Fan-out: plan_batch -> fan_out_domains -> process_single_domain (parallel)
    workflow.add_conditional_edges("plan_domain_batch", fan_out_domains)

    # Fan-in: all domain results go to aggregate
    workflow.add_edge("process_single_domain", "aggregate_batch_results")
    workflow.add_conditional_edges("aggregate_batch_results", route_after_aggregate)

    workflow.add_conditional_edges("check_iteration_complete", route_after_check_iteration)
    workflow.add_conditional_edges("human_checkpoint", route_after_human)

    workflow.add_edge("finalize_migration", END)
    workflow.add_edge("handle_failure", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# Export the compiled graph
migration_coordinator = create_migration_coordinator_graph()


# =============================================================================
# Convenience Functions
# =============================================================================

def start_migration(
    migration_name: str,
    legacy_codebase_ids: list[int],
    target_codebase_id: int,
    target_codebase_name: str,
    domain_batch_size: int = 3,
    story_batch_size: int = 5,
    max_iterations: int = 100,
    thread_id: str = None
) -> MigrationCoordinatorState:
    """
    Start a new migration.

    Args:
        migration_name: Human-readable name for the migration
        legacy_codebase_ids: List of legacy codebase IDs to migrate
        target_codebase_id: Target codebase ID
        target_codebase_name: Target codebase name
        domain_batch_size: Number of domains to process in parallel
        story_batch_size: Number of stories per domain in parallel
        max_iterations: Maximum number of iterations
        thread_id: Optional thread ID for checkpointing

    Returns:
        Final state after first iteration
    """
    import uuid

    if thread_id is None:
        thread_id = f"migration-{uuid.uuid4().hex[:8]}"

    initial_state: MigrationCoordinatorState = {
        "migration_id": thread_id,
        "migration_name": migration_name,
        "legacy_codebase_ids": legacy_codebase_ids,
        "target_codebase_id": target_codebase_id,
        "target_codebase_name": target_codebase_name,
        "domain_batch_size": domain_batch_size,
        "story_batch_size": story_batch_size,
        "max_iterations": max_iterations,
        "all_domains": [],
        "domains_by_status": {},
        "pending_domains": [],
        "current_batch": [],
        "domain_results": [],
        "iteration": 0,
        "global_loss": 0.0,
        "loss_history": [],
        "total_stories_completed": 0,
        "total_stories_failed": 0,
        "domain_dependencies": {},
        "dependency_order": [],
        "converged": False,
        "convergence_threshold": 0.01,
        "consecutive_no_progress": 0,
        "needs_human_review": False,
        "review_reason": None,
        "human_decision": None,
        "status": MigrationStatus.INITIALIZING.value,
        "error_message": None,
        "current_phase": "initialize",
        "started_at": None,
        "completed_at": None
    }

    config = {"configurable": {"thread_id": thread_id}}
    graph = create_migration_coordinator_graph()

    return graph.invoke(initial_state, config)


def resume_migration(
    thread_id: str,
    decision: str = "continue"
) -> MigrationCoordinatorState:
    """
    Resume a paused migration.

    Args:
        thread_id: Thread ID of the paused migration
        decision: Human decision (continue, replan, skip_blocked, abort)

    Returns:
        Updated state after resumption
    """
    graph = create_migration_coordinator_graph()
    config = {"configurable": {"thread_id": thread_id}}

    return graph.invoke(Command(resume=decision), config)
