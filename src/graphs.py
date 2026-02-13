"""
Graph exports for LangGraph Studio.

LangGraph Studio expects graphs to be exported as module-level variables.
The studio provides its own persistence, so we don't pass checkpointers here.

This module exports both:
1. Original flat workflows (migration_orchestrator, impact_analysis, entry_point_tracer)
2. New hierarchical workflows (migration_coordinator, domain_processor, story_executor)

The hierarchical workflows use:
- Subgraphs for modular composition
- Send API for parallel execution
- Proper batching for large-scale migrations
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from langgraph.graph import StateGraph, START, END

# =============================================================================
# Original Flat Workflows (kept for backwards compatibility)
# =============================================================================

from src.workflows.migration_orchestrator import (
    MigrationOrchestratorState,
    initialize_migration,
    generate_stories_from_gradients,
    human_review_checkpoint,
    execute_stories,
    reingest_code,
    recompute_state,
    check_convergence,
    handle_blocked,
    finalize_migration,
    route_phase,
)

from src.workflows.impact_analysis import (
    ImpactAnalysisState,
    identify_target,
    find_direct_impacts,
    find_transitive_impacts,
    find_affected_entry_points,
    assess_risk,
    generate_summary as impact_generate_summary,
    handle_error as impact_handle_error,
    route_phase as impact_route_phase,
)

from src.workflows.entry_point_tracer import (
    EntryPointTracerState,
    resolve_entry_point,
    trace_to_persistence,
    analyze_operations,
    generate_flow_diagram,
    generate_summary as tracer_generate_summary,
    handle_error as tracer_handle_error,
    route_phase as tracer_route_phase,
)

# =============================================================================
# New Hierarchical Workflows
# =============================================================================

from src.workflows.story_executor import (
    StoryExecutorState,
    story_executor,
    create_story_executor_graph,
)

from src.workflows.domain_processor import (
    DomainProcessorState,
    domain_processor,
    create_domain_processor_graph,
)

from src.workflows.migration_coordinator import (
    MigrationCoordinatorState,
    migration_coordinator,
    create_migration_coordinator_graph,
)


# =============================================================================
# Build Functions for Original Flat Workflows
# =============================================================================

def build_migration_orchestrator():
    """Build migration orchestrator graph without checkpointer."""
    workflow = StateGraph(MigrationOrchestratorState)

    workflow.add_node("initialize", initialize_migration)
    workflow.add_node("generate_stories", generate_stories_from_gradients)
    workflow.add_node("human_review", human_review_checkpoint)
    workflow.add_node("execute_stories", execute_stories)
    workflow.add_node("reingest_code", reingest_code)
    workflow.add_node("recompute", recompute_state)
    workflow.add_node("check_convergence", check_convergence)
    workflow.add_node("handle_blocked", handle_blocked)
    workflow.add_node("finalize", finalize_migration)

    workflow.add_edge(START, "initialize")
    workflow.add_conditional_edges("initialize", route_phase)
    workflow.add_conditional_edges("generate_stories", route_phase)
    workflow.add_conditional_edges("human_review", route_phase)
    workflow.add_conditional_edges("execute_stories", route_phase)
    workflow.add_conditional_edges("reingest_code", route_phase)
    workflow.add_conditional_edges("recompute", route_phase)
    workflow.add_conditional_edges("check_convergence", route_phase)
    workflow.add_conditional_edges("handle_blocked", route_phase)
    workflow.add_edge("finalize", END)

    # Compile WITHOUT checkpointer - studio provides its own
    return workflow.compile()


def build_impact_analysis():
    """Build impact analysis graph without checkpointer."""
    workflow = StateGraph(ImpactAnalysisState)

    workflow.add_node("identify_target", identify_target)
    workflow.add_node("find_direct_impacts", find_direct_impacts)
    workflow.add_node("find_transitive_impacts", find_transitive_impacts)
    workflow.add_node("find_affected_entry_points", find_affected_entry_points)
    workflow.add_node("assess_risk", assess_risk)
    workflow.add_node("generate_summary", impact_generate_summary)
    workflow.add_node("handle_error", impact_handle_error)

    workflow.add_edge(START, "identify_target")
    workflow.add_conditional_edges("identify_target", impact_route_phase)
    workflow.add_conditional_edges("find_direct_impacts", impact_route_phase)
    workflow.add_conditional_edges("find_transitive_impacts", impact_route_phase)
    workflow.add_conditional_edges("find_affected_entry_points", impact_route_phase)
    workflow.add_conditional_edges("assess_risk", impact_route_phase)
    workflow.add_edge("generate_summary", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


def build_entry_point_tracer():
    """Build entry point tracer graph without checkpointer."""
    workflow = StateGraph(EntryPointTracerState)

    workflow.add_node("resolve_entry_point", resolve_entry_point)
    workflow.add_node("trace_to_persistence", trace_to_persistence)
    workflow.add_node("analyze_operations", analyze_operations)
    workflow.add_node("generate_flow_diagram", generate_flow_diagram)
    workflow.add_node("generate_summary", tracer_generate_summary)
    workflow.add_node("handle_error", tracer_handle_error)

    workflow.add_edge(START, "resolve_entry_point")
    workflow.add_conditional_edges("resolve_entry_point", tracer_route_phase)
    workflow.add_conditional_edges("trace_to_persistence", tracer_route_phase)
    workflow.add_conditional_edges("analyze_operations", tracer_route_phase)
    workflow.add_conditional_edges("generate_flow_diagram", tracer_route_phase)
    workflow.add_edge("generate_summary", END)
    workflow.add_edge("handle_error", END)

    return workflow.compile()


# =============================================================================
# Export compiled graphs for LangGraph Studio
# =============================================================================

# Original flat workflows (kept for backwards compatibility)
migration_orchestrator_flat = build_migration_orchestrator()
impact_analysis = build_impact_analysis()
entry_point_tracer = build_entry_point_tracer()

# New hierarchical workflows with subgraphs and Send API
# These are pre-compiled in their respective modules
# story_executor - already exported from story_executor.py
# domain_processor - already exported from domain_processor.py
# migration_coordinator - already exported from migration_coordinator.py

# Also export the original name for backwards compatibility
migration_orchestrator = migration_orchestrator_flat
