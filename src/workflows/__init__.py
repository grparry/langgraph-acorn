"""
LangGraph Workflows for Code Graph Analysis

Four main workflows:
1. Code Investigation Agent - ReAct agent for exploring code
2. Impact Analysis - Structured change impact analysis
3. Entry Point Tracer - API endpoint to database tracing
4. Migration Orchestrator - Graph backpropagation for codebase migration
"""

from .code_investigation import (
    CodeInvestigationState,
    create_code_investigation_graph,
    investigate_code,
)

from .impact_analysis import (
    ImpactAnalysisState,
    RiskLevel,
    create_impact_analysis_graph,
    analyze_impact,
)

from .entry_point_tracer import (
    EntryPointTracerState,
    create_entry_point_tracer_graph,
    trace_route,
    trace_entry_point,
)

from .migration_orchestrator import (
    MigrationOrchestratorState,
    MigrationState,
    MigrationDelta,
    MigrationLoss,
    create_migration_orchestrator_graph,
    start_migration,
    resume_migration,
)

__all__ = [
    # Code Investigation
    "CodeInvestigationState",
    "create_code_investigation_graph",
    "investigate_code",
    # Impact Analysis
    "ImpactAnalysisState",
    "RiskLevel",
    "create_impact_analysis_graph",
    "analyze_impact",
    # Entry Point Tracer
    "EntryPointTracerState",
    "create_entry_point_tracer_graph",
    "trace_route",
    "trace_entry_point",
    # Migration Orchestrator
    "MigrationOrchestratorState",
    "MigrationState",
    "MigrationDelta",
    "MigrationLoss",
    "create_migration_orchestrator_graph",
    "start_migration",
    "resume_migration",
]
