"""
Migration Orchestrator: Graph Backpropagation Workflow

Implements the migration framework from GRAPH_BACKPROPAGATION_MIGRATION.md where:
- The TARGET graph acts as a fixed attractor
- Migration work propagates backward through reverse topological order
- Loss function tracks convergence to target state
- Constraint propagation unblocks dependent work as nodes complete

This is the "outer loop" orchestrator that:
1. Computes deltas between legacy and target graphs
2. Traverses target graph in reverse topological order
3. Manages migration state transitions
4. Generates stories from highest-gradient unblocked deltas
5. Tracks loss function convergence

LangGraph is ideal here because:
- State machines map directly to migration states
- Checkpointing enables pause/resume of long migrations
- Conditional edges handle constraint-based routing
- Interrupts support human review at critical transitions
"""

from typing import Annotated, TypedDict, Optional, Literal
from dataclasses import dataclass, field
from enum import Enum
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from ..mcp_adapter import call_mcp_tool


# =============================================================================
# Types from the Migration Framework
# =============================================================================

class MigrationState(str, Enum):
    """Migration state machine states."""
    LEGACY = "legacy"
    ANALYZED = "analyzed"
    PARTIALLY_SUPERSEDED = "partially_superseded"
    FULLY_SUPERSEDED = "fully_superseded"
    ADAPTERED = "adaptered"
    IN_FLIGHT = "in_flight"
    MODERNIZED = "modernized"
    VERIFIED = "verified"


class MatchQuality(str, Enum):
    """Quality of legacy-to-target mapping."""
    SOLID = "solid"
    PARTIAL = "partial"
    UNMATCHED = "unmatched"


@dataclass
class MigrationDelta:
    """Delta between a legacy node and its target."""
    node_id: int
    domain: str
    source_codebase_id: int
    target_codebase_id: int
    distance: float  # 0.0 (migrated) to 1.0 (unmatched)
    business_weight: float
    legacy_lines: int
    active_lines: int  # Lines that need work (may differ if superseded)
    match_quality: MatchQuality
    migration_state: MigrationState
    language_delta: str
    gradient_magnitude: float  # 1.0 - distance
    dependencies_met: bool  # All downstream deps modernized?
    blocked_by: list[str]  # Names of blocking dependencies


@dataclass
class MigrationLoss:
    """Aggregate loss metrics."""
    line_weighted_loss: float
    business_weighted_loss: float
    total_lines: int
    mapped_lines: int
    unmatched_lines: int
    domain_count: int
    nodes_by_state: dict[str, int]


@dataclass
class GeneratedStory:
    """A story generated from a migration delta."""
    delta_node_id: int
    domain: str
    title: str
    description: str
    acceptance_criteria: list[str]
    priority: float  # gradient × business_weight
    estimated_complexity: str
    target_state: MigrationState


# =============================================================================
# Orchestrator State
# =============================================================================

class MigrationOrchestratorState(TypedDict):
    """State for the migration orchestrator workflow."""

    # Configuration
    legacy_codebase_ids: list[int]
    target_codebase_id: int
    target_codebase_name: str
    batch_size: int  # Stories to generate per iteration

    # Graph state
    migration_deltas: list[dict]  # All MIGRATION_DELTA nodes
    target_components: list[dict]  # All target COMPONENT nodes
    topological_order: list[int]  # Target nodes in reverse topo order
    current_loss: dict  # Latest MIGRATION_LOSS

    # Work tracking
    unblocked_deltas: list[dict]  # Deltas ready for work
    in_flight_stories: list[dict]  # Currently executing stories
    completed_stories: list[dict]  # Finished stories
    generated_stories: list[dict]  # Newly generated stories

    # Convergence tracking
    loss_history: list[float]  # Loss over time
    iteration: int
    converged: bool

    # Incremental ingestion tracking
    changed_files: list[dict]  # Files changed by story execution
    ingestion_result: Optional[dict]  # Last ingestion batch result
    graph_resolution_needed: bool  # Whether graph needs re-resolution

    # Phase tracking
    current_phase: str
    needs_human_review: bool
    review_context: Optional[str]

    # Errors
    errors: list[str]


# =============================================================================
# MCP Tool Wrappers for Migration Graph
# =============================================================================

def load_migration_deltas(legacy_ids: list[int], target_id: int) -> list[dict]:
    """Load all MIGRATION_DELTA nodes for the given codebases."""
    result = call_mcp_tool("graph/query_nodes", {
        "nodeType": "MIGRATION_DELTA",
        "filters": {
            "target_codebase_id": target_id
        }
    })
    if result.get("success"):
        return result.get("data", {}).get("nodes", [])
    return []


def load_target_components(target_id: int) -> list[dict]:
    """Load all COMPONENT nodes in the target codebase."""
    result = call_mcp_tool("graph/query_nodes", {
        "nodeType": "COMPONENT",
        "filters": {
            "codebase_id": target_id
        }
    })
    if result.get("success"):
        return result.get("data", {}).get("nodes", [])
    return []


def get_reverse_topological_order(target_id: int) -> list[int]:
    """
    Get target components in reverse topological order.
    Start from leaves (no dependents), work up to roots.
    """
    result = call_mcp_tool("graph/topological_sort", {
        "codebaseId": target_id,
        "reverse": True
    })
    if result.get("success"):
        return result.get("data", {}).get("order", [])
    return []


def compute_loss(deltas: list[dict]) -> dict:
    """Compute aggregate loss from current delta states."""
    total_lines = 0
    mapped_lines = 0
    line_weighted_loss = 0.0
    business_weighted_loss = 0.0
    nodes_by_state = {}

    for delta in deltas:
        props = delta.get("properties", {})
        legacy_lines = props.get("legacy_lines", 0)
        active_lines = props.get("active_lines", legacy_lines)
        distance = props.get("distance", 1.0)
        weight = props.get("business_weight", 0.5)
        state = props.get("migration_state", "legacy")

        total_lines += legacy_lines
        if distance < 1.0:
            mapped_lines += legacy_lines

        # Loss only for non-terminal states
        if state not in ["modernized", "verified", "fully_superseded"]:
            line_weighted_loss += distance * active_lines
            business_weighted_loss += distance * weight * active_lines

        # Track state distribution
        nodes_by_state[state] = nodes_by_state.get(state, 0) + 1

    return {
        "line_weighted_loss": line_weighted_loss / max(total_lines, 1),
        "business_weighted_loss": business_weighted_loss / max(total_lines, 1),
        "total_lines": total_lines,
        "mapped_lines": mapped_lines,
        "unmatched_lines": total_lines - mapped_lines,
        "domain_count": len(deltas),
        "nodes_by_state": nodes_by_state
    }


def find_unblocked_deltas(deltas: list[dict], topo_order: list[int]) -> list[dict]:
    """
    Find deltas that are ready for work.
    A delta is unblocked if all its target dependencies are modernized.
    """
    # Build a set of modernized node IDs
    modernized = set()
    for delta in deltas:
        props = delta.get("properties", {})
        if props.get("migration_state") in ["modernized", "verified"]:
            modernized.add(delta.get("nodeId"))

    # Find unblocked deltas (dependencies met, not yet modernized)
    unblocked = []
    for delta in deltas:
        props = delta.get("properties", {})
        state = props.get("migration_state", "legacy")

        # Skip already done
        if state in ["modernized", "verified", "fully_superseded"]:
            continue

        # Check dependencies (from DEPENDS_ON edges in target graph)
        blocked_by = props.get("blocked_by", [])
        if not blocked_by or all(dep in modernized for dep in blocked_by):
            delta["unblocked"] = True
            unblocked.append(delta)

    return unblocked


def update_delta_state(node_id: int, new_state: MigrationState) -> dict:
    """Update a MIGRATION_DELTA node's state."""
    result = call_mcp_tool("graph/update_node", {
        "nodeId": node_id,
        "properties": {
            "migration_state": new_state.value
        }
    })
    return result


def propagate_constraints(completed_node_id: int) -> list[dict]:
    """
    When a node completes, propagate enablement to dependents.
    Returns list of newly unblocked nodes.
    """
    result = call_mcp_tool("graph/propagate_constraints", {
        "completedNodeId": completed_node_id
    })
    if result.get("success"):
        return result.get("data", {}).get("unblocked", [])
    return []


# =============================================================================
# MCP Tool Wrappers for Incremental Ingestion
# =============================================================================

def detect_code_changes(codebase_id: int) -> dict:
    """
    Detect file changes using SHA-256 hash comparison.
    Returns added, modified, deleted files.
    """
    result = call_mcp_tool("incremental/detect_changes", {
        "codebaseId": codebase_id
    })
    if result.get("success"):
        return result.get("data", {})
    return {"added": [], "modified": [], "deleted": [], "unchanged": []}


def analyze_change_impact(codebase_id: int, changes: dict) -> dict:
    """
    Analyze impact of changes on symbols, imports, and graph nodes.
    Returns impact score and whether full resolution is needed.
    """
    result = call_mcp_tool("incremental/analyze_impact", {
        "codebaseId": codebase_id,
        "changes": changes
    })
    if result.get("success"):
        return result.get("data", {})
    return {
        "impactScore": 0,
        "symbolsToRemove": 0,
        "importsToRecheck": 0,
        "graphNodesToUpdate": 0,
        "requiresFullResolution": False
    }


def apply_incremental_update(codebase_id: int, resolve_graph: bool = True) -> dict:
    """
    Apply incremental update: detect changes, remove deleted, update modified, add new.
    Optionally triggers graph resolution.
    """
    result = call_mcp_tool("incremental/apply_update", {
        "codebaseId": codebase_id,
        "resolveGraph": resolve_graph
    })
    if result.get("success"):
        return result.get("data", {})
    return {
        "success": False,
        "filesAdded": 0,
        "filesUpdated": 0,
        "filesDeleted": 0,
        "graphResolutionTriggered": False
    }


def get_resolution_queue(codebase_id: int) -> list[dict]:
    """
    Get files that need reference resolution, ordered by impact priority.
    """
    result = call_mcp_tool("incremental/resolution_queue", {
        "codebaseId": codebase_id
    })
    if result.get("success"):
        return result.get("data", {}).get("queue", [])
    return []


def recompute_migration_delta(delta_node_id: int, legacy_id: int, target_id: int) -> dict:
    """
    Recompute a single MIGRATION_DELTA node's distance based on current code state.
    Compares legacy symbols/patterns against target implementation.
    """
    result = call_mcp_tool("graph/recompute_delta", {
        "deltaNodeId": delta_node_id,
        "legacyCodebaseId": legacy_id,
        "targetCodebaseId": target_id
    })
    if result.get("success"):
        return result.get("data", {})
    return {"distance": 1.0, "recomputed": False}


# =============================================================================
# Workflow Nodes
# =============================================================================

def initialize_migration(state: MigrationOrchestratorState) -> dict:
    """
    Phase: INITIALIZE
    Load the dual-graph model and compute initial state.
    """
    legacy_ids = state["legacy_codebase_ids"]
    target_id = state["target_codebase_id"]

    # Load migration deltas
    deltas = load_migration_deltas(legacy_ids, target_id)
    if not deltas:
        return {
            "current_phase": "error",
            "errors": ["No MIGRATION_DELTA nodes found. Run delta computation first."]
        }

    # Load target components
    components = load_target_components(target_id)

    # Get reverse topological order
    topo_order = get_reverse_topological_order(target_id)

    # Compute initial loss
    loss = compute_loss(deltas)

    # Find initially unblocked deltas
    unblocked = find_unblocked_deltas(deltas, topo_order)

    return {
        "migration_deltas": deltas,
        "target_components": components,
        "topological_order": topo_order,
        "current_loss": loss,
        "unblocked_deltas": unblocked,
        "loss_history": [loss["line_weighted_loss"]],
        "iteration": 0,
        "current_phase": "generate_stories"
    }


def generate_stories_from_gradients(state: MigrationOrchestratorState) -> dict:
    """
    Phase: GENERATE_STORIES
    Generate stories from highest-gradient unblocked deltas.

    Gradient = (1 - distance) × business_weight
    Higher gradient = more impact per unit work
    """
    unblocked = state.get("unblocked_deltas", [])
    batch_size = state.get("batch_size", 5)

    if not unblocked:
        # No work available - either done or blocked
        loss = state.get("current_loss", {})
        nodes_by_state = loss.get("nodes_by_state", {})

        modernized = nodes_by_state.get("modernized", 0) + nodes_by_state.get("verified", 0)
        total = sum(nodes_by_state.values())

        if modernized >= total * 0.95:  # 95% done
            return {
                "current_phase": "complete",
                "converged": True
            }
        else:
            # Blocked - need human intervention
            return {
                "current_phase": "blocked",
                "needs_human_review": True,
                "review_context": "No unblocked deltas but migration incomplete. Review dependencies."
            }

    # Sort by gradient magnitude × business weight (descending)
    def priority(delta):
        props = delta.get("properties", {})
        gradient = props.get("gradient_magnitude", 0)
        weight = props.get("business_weight", 0.5)
        return gradient * weight

    sorted_deltas = sorted(unblocked, key=priority, reverse=True)
    top_deltas = sorted_deltas[:batch_size]

    # Generate stories
    stories = []
    for delta in top_deltas:
        props = delta.get("properties", {})
        domain = props.get("domain", "Unknown")
        distance = props.get("distance", 1.0)
        language_delta = props.get("language_delta", "")
        target_area = props.get("target_area", "")

        story = {
            "delta_node_id": delta.get("nodeId"),
            "domain": domain,
            "title": f"Migrate {domain} to {target_area}",
            "description": f"Migrate legacy {domain} domain. Language change: {language_delta}. Current distance: {distance:.2f}",
            "acceptance_criteria": [
                f"Target component {target_area} handles all {domain} functionality",
                "All existing tests pass",
                "No regression in dependent services",
                f"Migration distance reduced to < {distance * 0.5:.2f}"
            ],
            "priority": priority(delta),
            "estimated_complexity": "high" if distance > 0.7 else "medium" if distance > 0.3 else "low",
            "target_state": MigrationState.MODERNIZED.value
        }
        stories.append(story)

    return {
        "generated_stories": stories,
        "current_phase": "human_review"
    }


def human_review_checkpoint(state: MigrationOrchestratorState) -> dict:
    """
    Phase: HUMAN_REVIEW
    Pause for human review of generated stories.
    Uses LangGraph interrupt for human-in-the-loop.
    """
    stories = state.get("generated_stories", [])
    iteration = state.get("iteration", 0)
    loss = state.get("current_loss", {})

    review_summary = f"""
## Migration Iteration {iteration + 1}

### Current Loss
- Line-weighted: {loss.get('line_weighted_loss', 0):.4f}
- Business-weighted: {loss.get('business_weighted_loss', 0):.4f}
- Nodes by state: {json.dumps(loss.get('nodes_by_state', {}), indent=2)}

### Generated Stories ({len(stories)})
"""
    for i, story in enumerate(stories, 1):
        review_summary += f"""
{i}. **{story['title']}** (priority: {story['priority']:.2f})
   - Domain: {story['domain']}
   - Complexity: {story['estimated_complexity']}
"""

    review_summary += "\nApprove these stories to continue migration?"

    # This will pause execution and wait for human input
    approval = interrupt(review_summary)

    if approval == "approved" or approval is True:
        return {
            "in_flight_stories": stories,
            "generated_stories": [],
            "current_phase": "execute_stories",
            "needs_human_review": False
        }
    elif approval == "skip":
        return {
            "current_phase": "recompute",
            "needs_human_review": False
        }
    else:
        return {
            "current_phase": "blocked",
            "needs_human_review": True,
            "review_context": f"Human rejected stories: {approval}"
        }


def execute_stories(state: MigrationOrchestratorState) -> dict:
    """
    Phase: EXECUTE_STORIES
    Execute approved stories via CodeOrch.

    In reality, this would:
    1. Create stories in CodeOrch
    2. Execute via ProfileBasedStoryExecutor
    3. Wait for completion
    4. Collect results

    For the workflow, we simulate completion and update states.
    """
    in_flight = state.get("in_flight_stories", [])
    completed = state.get("completed_stories", [])
    deltas = state.get("migration_deltas", [])

    # Execute each story (in production, this would be async)
    for story in in_flight:
        node_id = story.get("delta_node_id")

        # Call CodeOrch to execute
        result = call_mcp_tool("execution/create_story", {
            "title": story["title"],
            "description": story["description"],
            "acceptanceCriteria": story["acceptance_criteria"]
        })

        if result.get("success"):
            story_id = result.get("data", {}).get("id")

            # Execute the story
            exec_result = call_mcp_tool("execution/execute_story", {
                "storyId": story_id
            })

            # Update delta state based on result
            if exec_result.get("success"):
                update_delta_state(node_id, MigrationState.MODERNIZED)

                # Propagate constraints to unblock dependents
                propagate_constraints(node_id)

                story["status"] = "completed"
                story["story_id"] = story_id
            else:
                story["status"] = "failed"
                story["error"] = exec_result.get("error", "Unknown error")

        completed.append(story)

    return {
        "completed_stories": completed,
        "in_flight_stories": [],
        "current_phase": "reingest_code"  # NEW: reingest before recompute
    }


def reingest_code(state: MigrationOrchestratorState) -> dict:
    """
    Phase: REINGEST_CODE
    Incrementally re-ingest changed code and update the graph.

    This is the critical "forward pass" after story execution:
    1. Detect what files changed (via git diff or hash comparison)
    2. Analyze impact on symbols, imports, graph nodes
    3. Apply incremental update (delete stale, re-parse modified, add new)
    4. Trigger targeted graph resolution
    5. Recompute affected MIGRATION_DELTA distances

    Without this step, the loss function would never see actual progress.
    """
    target_id = state["target_codebase_id"]
    legacy_ids = state["legacy_codebase_ids"]
    completed = state.get("completed_stories", [])

    # Track all changes across affected codebases
    all_changes = {
        "added": [],
        "modified": [],
        "deleted": []
    }
    ingestion_results = []

    # 1. Detect and apply changes to TARGET codebase (where new code lives)
    target_changes = detect_code_changes(target_id)

    total_changed = (
        len(target_changes.get("added", [])) +
        len(target_changes.get("modified", [])) +
        len(target_changes.get("deleted", []))
    )

    if total_changed > 0:
        # Analyze impact before applying
        impact = analyze_change_impact(target_id, target_changes)

        # Apply incremental update with graph resolution
        result = apply_incremental_update(
            target_id,
            resolve_graph=True  # Always resolve after migration work
        )
        ingestion_results.append({
            "codebase_id": target_id,
            "codebase_type": "target",
            "changes": target_changes,
            "impact": impact,
            "result": result
        })

        # Accumulate changes
        all_changes["added"].extend(target_changes.get("added", []))
        all_changes["modified"].extend(target_changes.get("modified", []))
        all_changes["deleted"].extend(target_changes.get("deleted", []))

    # 2. Check legacy codebases for any changes (shouldn't change much, but track)
    for legacy_id in legacy_ids:
        legacy_changes = detect_code_changes(legacy_id)
        legacy_total = (
            len(legacy_changes.get("added", [])) +
            len(legacy_changes.get("modified", [])) +
            len(legacy_changes.get("deleted", []))
        )

        if legacy_total > 0:
            # Legacy changes are unexpected during migration - log but proceed
            result = apply_incremental_update(legacy_id, resolve_graph=True)
            ingestion_results.append({
                "codebase_id": legacy_id,
                "codebase_type": "legacy",
                "changes": legacy_changes,
                "result": result,
                "warning": "Unexpected changes in legacy codebase during migration"
            })

    # 3. Recompute MIGRATION_DELTA distances for affected domains
    recomputed_deltas = []
    for story in completed:
        if story.get("status") == "completed":
            delta_node_id = story.get("delta_node_id")
            if delta_node_id:
                # Recompute this delta's distance based on new code state
                for legacy_id in legacy_ids:
                    delta_result = recompute_migration_delta(
                        delta_node_id,
                        legacy_id,
                        target_id
                    )
                    if delta_result.get("recomputed"):
                        recomputed_deltas.append({
                            "delta_node_id": delta_node_id,
                            "old_distance": story.get("old_distance"),
                            "new_distance": delta_result.get("distance"),
                            "domain": story.get("domain")
                        })

    # Build summary
    ingestion_summary = {
        "target_files_changed": total_changed,
        "files_added": len(all_changes["added"]),
        "files_modified": len(all_changes["modified"]),
        "files_deleted": len(all_changes["deleted"]),
        "graph_resolution_triggered": any(
            r.get("result", {}).get("graphResolutionTriggered")
            for r in ingestion_results
        ),
        "deltas_recomputed": len(recomputed_deltas),
        "batches": ingestion_results
    }

    # Determine if we need human review for unexpected situations
    needs_review = False
    review_context = None

    if any(r.get("warning") for r in ingestion_results):
        needs_review = True
        review_context = "Unexpected changes detected in legacy codebase during migration."

    if total_changed == 0 and len(completed) > 0:
        # Stories completed but no file changes - suspicious
        needs_review = True
        review_context = "Stories marked complete but no code changes detected. Verify story execution."

    return {
        "changed_files": all_changes["added"] + all_changes["modified"],
        "ingestion_result": ingestion_summary,
        "graph_resolution_needed": False,  # Already resolved
        "current_phase": "recompute" if not needs_review else "human_review",
        "needs_human_review": needs_review,
        "review_context": review_context
    }


def recompute_state(state: MigrationOrchestratorState) -> dict:
    """
    Phase: RECOMPUTE
    Recompute deltas, loss, and unblocked work after story execution.
    This is the "forward pass" after the "backprop" of completing work.
    """
    legacy_ids = state["legacy_codebase_ids"]
    target_id = state["target_codebase_id"]
    topo_order = state.get("topological_order", [])

    # Reload deltas (states may have changed)
    deltas = load_migration_deltas(legacy_ids, target_id)

    # Recompute loss
    loss = compute_loss(deltas)

    # Find newly unblocked deltas
    unblocked = find_unblocked_deltas(deltas, topo_order)

    # Track loss history
    loss_history = state.get("loss_history", [])
    loss_history.append(loss["line_weighted_loss"])

    # Check for convergence (loss stopped decreasing)
    converged = False
    if len(loss_history) >= 3:
        recent = loss_history[-3:]
        if all(abs(recent[i] - recent[i+1]) < 0.001 for i in range(len(recent)-1)):
            converged = True

    iteration = state.get("iteration", 0) + 1

    return {
        "migration_deltas": deltas,
        "current_loss": loss,
        "unblocked_deltas": unblocked,
        "loss_history": loss_history,
        "iteration": iteration,
        "converged": converged,
        "current_phase": "check_convergence"
    }


def check_convergence(state: MigrationOrchestratorState) -> dict:
    """
    Phase: CHECK_CONVERGENCE
    Determine if migration is complete or should continue.
    """
    loss = state.get("current_loss", {})
    converged = state.get("converged", False)
    iteration = state.get("iteration", 0)
    max_iterations = 100  # Safety limit

    line_loss = loss.get("line_weighted_loss", 1.0)
    nodes_by_state = loss.get("nodes_by_state", {})

    modernized = nodes_by_state.get("modernized", 0) + nodes_by_state.get("verified", 0)
    total = sum(nodes_by_state.values())

    # Check completion conditions
    if line_loss < 0.01:  # Loss effectively zero
        return {"current_phase": "complete", "converged": True}

    if modernized >= total and total > 0:  # All nodes done
        return {"current_phase": "complete", "converged": True}

    if converged:  # Loss plateaued
        return {
            "current_phase": "blocked",
            "needs_human_review": True,
            "review_context": f"Loss plateaued at {line_loss:.4f}. Review remaining deltas."
        }

    if iteration >= max_iterations:
        return {
            "current_phase": "blocked",
            "needs_human_review": True,
            "review_context": f"Max iterations ({max_iterations}) reached."
        }

    # Continue iteration
    return {"current_phase": "generate_stories"}


def handle_blocked(state: MigrationOrchestratorState) -> dict:
    """
    Phase: BLOCKED
    Handle blocked state - wait for human intervention.
    """
    context = state.get("review_context", "Unknown blocking condition")

    resolution = interrupt(f"""
## Migration Blocked

{context}

### Current State
- Iteration: {state.get('iteration', 0)}
- Loss: {state.get('current_loss', {}).get('line_weighted_loss', 'N/A')}
- Unblocked deltas: {len(state.get('unblocked_deltas', []))}

### Options
1. "continue" - Retry with current state
2. "recompute" - Force recomputation
3. "abort" - Stop migration
4. Other - Custom instruction
""")

    if resolution == "continue":
        return {"current_phase": "generate_stories", "needs_human_review": False}
    elif resolution == "recompute":
        return {"current_phase": "recompute", "needs_human_review": False}
    elif resolution == "abort":
        return {"current_phase": "complete", "converged": False}
    else:
        # Custom handling
        return {"current_phase": "generate_stories", "needs_human_review": False}


def finalize_migration(state: MigrationOrchestratorState) -> dict:
    """
    Phase: COMPLETE
    Generate final migration report.
    """
    loss = state.get("current_loss", {})
    loss_history = state.get("loss_history", [])
    completed = state.get("completed_stories", [])
    iterations = state.get("iteration", 0)
    converged = state.get("converged", False)

    report = f"""
# Migration Complete

## Summary
- **Status**: {"Converged ✅" if converged else "Stopped (not converged) ⚠️"}
- **Iterations**: {iterations}
- **Stories Executed**: {len(completed)}

## Final Loss
- Line-weighted: {loss.get('line_weighted_loss', 'N/A'):.4f}
- Business-weighted: {loss.get('business_weighted_loss', 'N/A'):.4f}

## Loss Progression
{' → '.join(f'{l:.3f}' for l in loss_history[-10:])}

## Nodes by State
{json.dumps(loss.get('nodes_by_state', {}), indent=2)}

## Completed Stories
"""
    for story in completed[-10:]:
        report += f"- {story.get('title', 'Unknown')} ({story.get('status', 'unknown')})\n"

    return {"summary_report": report}


def route_after_initialize(state: MigrationOrchestratorState) -> str:
    """
    Route after initialization based on actual state conditions.

    Possible routes:
    - generate_stories: Normal path when deltas are found
    - handle_blocked: No unblocked deltas available
    - finalize: Error during initialization
    """
    errors = state.get("errors", [])
    if errors:
        return "finalize"

    unblocked = state.get("unblocked_deltas", [])
    if not unblocked:
        return "handle_blocked"

    return "generate_stories"


def route_after_generate_stories(state: MigrationOrchestratorState) -> str:
    """
    Route after story generation.

    Possible routes:
    - human_review: Stories generated, need approval
    - handle_blocked: No unblocked deltas, migration stuck
    - finalize: Migration complete (95%+ done)
    """
    phase = state.get("current_phase", "")

    if phase == "complete":
        return "finalize"

    if phase == "blocked":
        return "handle_blocked"

    stories = state.get("generated_stories", [])
    if stories:
        return "human_review"

    # Check if we're actually done
    loss = state.get("current_loss", {})
    nodes_by_state = loss.get("nodes_by_state", {})
    modernized = nodes_by_state.get("modernized", 0) + nodes_by_state.get("verified", 0)
    total = sum(nodes_by_state.values())

    if total > 0 and modernized >= total * 0.95:
        return "finalize"

    return "handle_blocked"


def route_after_human_review(state: MigrationOrchestratorState) -> str:
    """
    Route after human review.

    Possible routes:
    - execute_stories: Stories approved
    - recompute: Stories skipped, recompute state
    - handle_blocked: Stories rejected
    """
    phase = state.get("current_phase", "")

    if phase == "execute_stories":
        return "execute_stories"

    if phase == "recompute":
        return "recompute"

    if phase == "blocked":
        return "handle_blocked"

    # Default: if stories were approved, execute them
    in_flight = state.get("in_flight_stories", [])
    if in_flight:
        return "execute_stories"

    return "handle_blocked"


def route_after_execute_stories(state: MigrationOrchestratorState) -> str:
    """
    Route after story execution.

    Possible routes:
    - reingest_code: Normal path, update code graph
    - handle_blocked: All stories failed
    """
    completed = state.get("completed_stories", [])

    # Check if any stories succeeded
    succeeded = [s for s in completed if s.get("status") == "completed"]
    failed = [s for s in completed if s.get("status") == "failed"]

    if not succeeded and failed:
        # All stories failed, need human intervention
        return "handle_blocked"

    return "reingest_code"


def route_after_reingest(state: MigrationOrchestratorState) -> str:
    """
    Route after code reingestion.

    Possible routes:
    - recompute: Normal path, update loss
    - human_review: Unexpected changes detected
    """
    needs_review = state.get("needs_human_review", False)

    if needs_review:
        return "human_review"

    return "recompute"


def route_after_recompute(state: MigrationOrchestratorState) -> str:
    """
    Route after recomputing state.

    Possible routes:
    - check_convergence: Always (check if done)
    """
    return "check_convergence"


def route_after_check_convergence(state: MigrationOrchestratorState) -> str:
    """
    Route based on convergence check.

    Possible routes:
    - finalize: Loss is effectively zero or all nodes done
    - generate_stories: Continue iteration
    - handle_blocked: Loss plateaued or max iterations reached
    """
    loss = state.get("current_loss", {})
    converged = state.get("converged", False)
    iteration = state.get("iteration", 0)
    max_iterations = 100

    line_loss = loss.get("line_weighted_loss", 1.0)
    nodes_by_state = loss.get("nodes_by_state", {})
    modernized = nodes_by_state.get("modernized", 0) + nodes_by_state.get("verified", 0)
    total = sum(nodes_by_state.values())

    # Check completion conditions
    if line_loss < 0.01:
        return "finalize"

    if total > 0 and modernized >= total:
        return "finalize"

    # Check blocked conditions
    if converged:  # Loss plateaued
        return "handle_blocked"

    if iteration >= max_iterations:
        return "handle_blocked"

    # Continue iteration
    return "generate_stories"


def route_after_blocked(state: MigrationOrchestratorState) -> str:
    """
    Route after handling blocked state.

    Possible routes:
    - generate_stories: User chose to continue
    - recompute: User requested recomputation
    - finalize: User aborted
    """
    phase = state.get("current_phase", "")

    if phase == "generate_stories":
        return "generate_stories"

    if phase == "recompute":
        return "recompute"

    if phase == "complete":
        return "finalize"

    # Default to generating more stories
    return "generate_stories"


# Routing map for conditional edges - used by graphs.py
ROUTING_MAP = {
    "initialize": {
        "function": route_after_initialize,
        "edges": {
            "generate_stories": "Normal: deltas found, start generating stories",
            "handle_blocked": "Blocked: no unblocked deltas available",
            "finalize": "Error: initialization failed"
        }
    },
    "generate_stories": {
        "function": route_after_generate_stories,
        "edges": {
            "human_review": "Stories ready for review",
            "handle_blocked": "No stories could be generated",
            "finalize": "Complete: 95%+ nodes modernized"
        }
    },
    "human_review": {
        "function": route_after_human_review,
        "edges": {
            "execute_stories": "Approved: execute the stories",
            "recompute": "Skipped: recompute state",
            "handle_blocked": "Rejected: need intervention"
        }
    },
    "execute_stories": {
        "function": route_after_execute_stories,
        "edges": {
            "reingest_code": "Success: update code graph",
            "handle_blocked": "All stories failed"
        }
    },
    "reingest_code": {
        "function": route_after_reingest,
        "edges": {
            "recompute": "Normal: update loss metrics",
            "human_review": "Unexpected changes detected"
        }
    },
    "recompute": {
        "function": route_after_recompute,
        "edges": {
            "check_convergence": "Check if migration complete"
        }
    },
    "check_convergence": {
        "function": route_after_check_convergence,
        "edges": {
            "finalize": "Complete: loss < 0.01 or all done",
            "generate_stories": "Continue: more work needed",
            "handle_blocked": "Stuck: loss plateaued or max iterations"
        }
    },
    "handle_blocked": {
        "function": route_after_blocked,
        "edges": {
            "generate_stories": "Continue: user chose to proceed",
            "recompute": "Recompute: user requested",
            "finalize": "Abort: user terminated"
        }
    }
}


def route_phase(state: MigrationOrchestratorState) -> str:
    """
    Route to the appropriate phase handler based on state conditions.

    This function dispatches to the appropriate routing function based
    on the current phase. Each routing function examines actual state
    values to determine the next step, rather than just looking at a
    phase string.
    """
    phase = state.get("current_phase", "initialize")

    # Get the routing function for this phase
    routing_config = ROUTING_MAP.get(phase)
    if routing_config:
        return routing_config["function"](state)

    # Fallback for terminal phases
    if phase in ["complete", "error"]:
        return "finalize"

    return "finalize"


# =============================================================================
# Graph Construction
# =============================================================================

def create_migration_orchestrator_graph(checkpointer=None):
    """
    Create the migration orchestrator workflow.

    This implements the backpropagation loop:
    1. Initialize dual-graph state
    2. Generate stories from highest-gradient unblocked deltas
    3. Human review checkpoint
    4. Execute stories via CodeOrch
    5. **Reingest changed code and update graph** (NEW)
    6. Recompute loss and propagate constraints
    7. Check convergence
    8. Repeat until converged or blocked
    """
    workflow = StateGraph(MigrationOrchestratorState)

    # Add nodes
    workflow.add_node("initialize", initialize_migration)
    workflow.add_node("generate_stories", generate_stories_from_gradients)
    workflow.add_node("human_review", human_review_checkpoint)
    workflow.add_node("execute_stories", execute_stories)
    workflow.add_node("reingest_code", reingest_code)  # NEW: critical forward pass
    workflow.add_node("recompute", recompute_state)
    workflow.add_node("check_convergence", check_convergence)
    workflow.add_node("handle_blocked", handle_blocked)
    workflow.add_node("finalize", finalize_migration)

    # Entry point
    workflow.add_edge(START, "initialize")

    # Routing from each node
    workflow.add_conditional_edges("initialize", route_phase)
    workflow.add_conditional_edges("generate_stories", route_phase)
    workflow.add_conditional_edges("human_review", route_phase)
    workflow.add_conditional_edges("execute_stories", route_phase)
    workflow.add_conditional_edges("reingest_code", route_phase)  # NEW
    workflow.add_conditional_edges("recompute", route_phase)
    workflow.add_conditional_edges("check_convergence", route_phase)
    workflow.add_conditional_edges("handle_blocked", route_phase)
    workflow.add_edge("finalize", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# =============================================================================
# Convenience Functions
# =============================================================================

def start_migration(
    legacy_codebase_ids: list[int],
    target_codebase_id: int,
    target_codebase_name: str,
    thread_id: str = "migration-1",
    batch_size: int = 5
) -> MigrationOrchestratorState:
    """
    Start a new migration orchestration.

    Args:
        legacy_codebase_ids: IDs of legacy codebases to migrate
        target_codebase_id: ID of the target codebase
        target_codebase_name: Name of the target codebase
        thread_id: Thread ID for checkpointing
        batch_size: Number of stories to generate per iteration

    Returns:
        Initial state (use resume_migration to continue)
    """
    graph = create_migration_orchestrator_graph()

    initial_state: MigrationOrchestratorState = {
        "legacy_codebase_ids": legacy_codebase_ids,
        "target_codebase_id": target_codebase_id,
        "target_codebase_name": target_codebase_name,
        "batch_size": batch_size,
        "migration_deltas": [],
        "target_components": [],
        "topological_order": [],
        "current_loss": {},
        "unblocked_deltas": [],
        "in_flight_stories": [],
        "completed_stories": [],
        "generated_stories": [],
        "loss_history": [],
        "iteration": 0,
        "converged": False,
        # Incremental ingestion tracking
        "changed_files": [],
        "ingestion_result": None,
        "graph_resolution_needed": False,
        # Phase tracking
        "current_phase": "initialize",
        "needs_human_review": False,
        "review_context": None,
        "errors": []
    }

    config = {"configurable": {"thread_id": thread_id}}

    return graph.invoke(initial_state, config)


def resume_migration(
    thread_id: str,
    approval: str = "approved"
) -> MigrationOrchestratorState:
    """
    Resume a paused migration (after human review).

    Args:
        thread_id: Thread ID of the paused migration
        approval: Human response ("approved", "skip", "abort", etc.)

    Returns:
        Updated state after resumption
    """
    graph = create_migration_orchestrator_graph()
    config = {"configurable": {"thread_id": thread_id}}

    # Resume with the approval value
    return graph.invoke(Command(resume=approval), config)
