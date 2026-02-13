"""
Local LangGraph Studio UI - A comprehensive web interface for visualizing and running workflows.

Features:
- Real-time streaming execution with node-by-node progress
- Thread management (list, resume, delete)
- Resizable/collapsible panels
- Dark/light theme toggle
- Zoom/pan graph controls
- Input presets/templates
- Syntax highlighted JSON output
- Keyboard shortcuts
- Export results
- Human-in-the-loop approve/reject
"""

import asyncio
import json
import httpx
from pathlib import Path
from typing import Optional
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

app = FastAPI(title="LangGraph Studio UI")

LANGGRAPH_API = "http://localhost:8800"

# Graph definitions for visualization
GRAPHS = {
    "migration_orchestrator": {
        "name": "Migration Orchestrator",
        "description": "Graph backpropagation migration workflow with incremental code re-ingestion",
        "nodes": [
            {"id": "initialize", "label": "Initialize Migration", "description": "Load migration deltas and compute initial state from code graph",
             "function": "initialize_migration()", "module": "workflows/migration_orchestrator.py:45",
             "details": "Calls MCP tools to load the code graph and compute shortest paths from legacy nodes to the target. Establishes the initial 'delta' distances that will be reduced through iterative migration.",
             "tools": ["get_node", "find_paths", "compute_distances"],
             "outputs": ["migration_state", "initial_deltas", "frontier_nodes"]},
            {"id": "generate_stories", "label": "Generate Stories", "description": "Create migration stories for the current frontier nodes",
             "function": "generate_stories_from_gradients()", "module": "workflows/migration_orchestrator.py:120",
             "details": "Uses LLM to analyze frontier nodes and generate migration stories - concrete code changes needed to move each node closer to the target specification.",
             "tools": ["get_node_content", "analyze_dependencies", "generate_migration_plan"],
             "outputs": ["migration_stories", "estimated_effort", "risk_assessment"]},
            {"id": "human_review", "label": "Human Review", "description": "Present stories for human approval before execution", "interrupt": True,
             "function": "human_review_checkpoint()", "module": "workflows/migration_orchestrator.py:200",
             "details": "Pauses workflow execution and presents generated migration stories to a human reviewer. The reviewer can approve, reject, or modify the proposed changes.",
             "tools": [],
             "outputs": ["approval_decision", "human_feedback", "modified_stories"]},
            {"id": "execute_stories", "label": "Execute Stories", "description": "Execute approved migration stories",
             "function": "execute_stories()", "module": "workflows/migration_orchestrator.py:250",
             "details": "Applies the approved code changes by calling MCP tools to modify files, update imports, refactor code, and run any necessary transformations.",
             "tools": ["apply_code_change", "update_imports", "run_refactoring"],
             "outputs": ["modified_files", "execution_log", "change_summary"]},
            {"id": "reingest_code", "label": "Reingest Code", "description": "Re-ingest modified code files into the graph",
             "function": "reingest_code()", "module": "workflows/migration_orchestrator.py:320",
             "details": "Triggers re-analysis of modified files to update the code graph with new relationships, dependencies, and semantic information.",
             "tools": ["ingest_files", "update_graph", "recompute_embeddings"],
             "outputs": ["updated_nodes", "new_edges", "ingestion_stats"]},
            {"id": "recompute", "label": "Recompute State", "description": "Recompute migration delta distances after graph update",
             "function": "recompute_state()", "module": "workflows/migration_orchestrator.py:380",
             "details": "Recalculates distances from all nodes to the target after the graph has been updated. This determines if progress was made and identifies the new frontier.",
             "tools": ["compute_distances", "find_frontier"],
             "outputs": ["new_deltas", "progress_metrics", "new_frontier"]},
            {"id": "check_convergence", "label": "Check Convergence", "description": "Check if all deltas have converged to target",
             "function": "check_convergence()", "module": "workflows/migration_orchestrator.py:440",
             "details": "Evaluates whether the migration is complete (all deltas at zero), should continue (progress being made), or is blocked (no progress possible).",
             "tools": [],
             "outputs": ["convergence_status", "remaining_work", "blocking_issues"]},
            {"id": "handle_blocked", "label": "Handle Blocked", "description": "Handle blocked migrations requiring manual intervention",
             "function": "handle_blocked()", "module": "workflows/migration_orchestrator.py:480",
             "details": "Analyzes why migration is blocked and generates recommendations for manual intervention. May identify circular dependencies or incompatible patterns.",
             "tools": ["analyze_blockers", "suggest_resolutions"],
             "outputs": ["blocker_analysis", "manual_steps", "workarounds"]},
            {"id": "finalize", "label": "Finalize", "description": "Complete migration and generate summary report",
             "function": "finalize_migration()", "module": "workflows/migration_orchestrator.py:540",
             "details": "Generates a comprehensive migration report including all changes made, metrics, and any remaining items. Marks the migration as complete.",
             "tools": ["generate_report", "archive_migration"],
             "outputs": ["final_report", "migration_metrics", "completion_status"]},
        ],
        "edges": [
            {"from": "__start__", "to": "initialize", "type": "default"},
            {"from": "initialize", "to": "generate_stories", "label": "deltas found", "type": "success",
             "condition": "Unblocked migration deltas exist in the graph"},
            {"from": "initialize", "to": "handle_blocked", "label": "no deltas", "type": "warning",
             "condition": "No unblocked deltas available to process"},
            {"from": "initialize", "to": "finalize", "label": "error", "type": "error",
             "condition": "Initialization failed with errors"},
            {"from": "generate_stories", "to": "human_review", "label": "stories ready", "type": "success",
             "condition": "Migration stories successfully generated for review"},
            {"from": "generate_stories", "to": "handle_blocked", "label": "no stories", "type": "warning",
             "condition": "Could not generate any stories from current state"},
            {"from": "generate_stories", "to": "finalize", "label": "95% done", "type": "success",
             "condition": "95%+ of nodes are modernized - migration complete"},
            {"from": "human_review", "to": "execute_stories", "label": "approved", "type": "success",
             "condition": "Human reviewer approved the generated stories"},
            {"from": "human_review", "to": "recompute", "label": "skipped", "type": "warning",
             "condition": "Human reviewer chose to skip these stories"},
            {"from": "human_review", "to": "handle_blocked", "label": "rejected", "type": "error",
             "condition": "Human reviewer rejected the stories"},
            {"from": "execute_stories", "to": "reingest_code", "label": "success", "type": "success",
             "condition": "At least one story executed successfully"},
            {"from": "execute_stories", "to": "handle_blocked", "label": "all failed", "type": "error",
             "condition": "All stories failed during execution"},
            {"from": "reingest_code", "to": "recompute", "label": "normal", "type": "success",
             "condition": "Code changes ingested normally"},
            {"from": "reingest_code", "to": "human_review", "label": "unexpected", "type": "warning",
             "condition": "Unexpected changes detected - needs human review"},
            {"from": "recompute", "to": "check_convergence", "type": "default",
             "condition": "Always proceed to convergence check after recompute"},
            {"from": "check_convergence", "to": "finalize", "label": "converged", "type": "success",
             "condition": "Loss < 0.01 or all nodes modernized"},
            {"from": "check_convergence", "to": "generate_stories", "label": "continue", "type": "default",
             "condition": "More work needed - continue iteration"},
            {"from": "check_convergence", "to": "handle_blocked", "label": "stuck", "type": "error",
             "condition": "Loss plateaued or max iterations (100) reached"},
            {"from": "handle_blocked", "to": "generate_stories", "label": "continue", "type": "success",
             "condition": "Human chose to continue with current state"},
            {"from": "handle_blocked", "to": "recompute", "label": "recompute", "type": "default",
             "condition": "Human requested state recomputation"},
            {"from": "handle_blocked", "to": "finalize", "label": "abort", "type": "error",
             "condition": "Human terminated the migration"},
            {"from": "finalize", "to": "__end__", "type": "default"},
        ],
        "input_schema": {
            "migration_name": {"type": "string", "description": "A friendly name to identify this migration", "required": True, "placeholder": "e.g., Modernize user authentication"},
            "source_code": {"type": "search", "description": "Search for the legacy code you want to migrate", "required": True, "placeholder": "Type to search functions, classes, or files...", "search_type": "code"},
            "target_pattern": {"type": "select", "description": "What pattern should it migrate to?", "required": True, "options": [
                {"value": "modern_async", "label": "Modern async/await pattern"},
                {"value": "repository_pattern", "label": "Repository pattern"},
                {"value": "clean_architecture", "label": "Clean architecture"},
                {"value": "event_driven", "label": "Event-driven design"},
                {"value": "custom", "label": "Custom (describe below)"}
            ]},
            "additional_context": {"type": "textarea", "description": "Any additional context or requirements?", "required": False, "placeholder": "e.g., Must maintain backward compatibility with v2 API"},
        },
        "presets": [
            {"name": "Modernize Auth Service", "values": {"migration_name": "Modernize authentication", "source_code": "AuthService", "target_pattern": "modern_async", "additional_context": "Keep existing session tokens working"}},
            {"name": "Extract User Repository", "values": {"migration_name": "User data layer extraction", "source_code": "UserController", "target_pattern": "repository_pattern", "additional_context": ""}},
        ]
    },
    "impact_analysis": {
        "name": "Impact Analysis",
        "description": "Analyze the impact of code changes across the codebase",
        "nodes": [
            {"id": "identify_target", "label": "Identify Target", "description": "Resolve the target identifier to a node in the code graph",
             "function": "identify_target()", "module": "workflows/impact_analysis.py:101",
             "details": "Searches the code graph to find the node matching the provided identifier (function name, class name, or file path). Uses fuzzy matching and semantic search if exact match not found.",
             "tools": ["search_nodes", "resolve_identifier", "get_node"],
             "outputs": ["target_node", "confidence_score", "alternative_matches"]},
            {"id": "find_direct_impacts", "label": "Find Direct Impacts", "description": "Find all nodes directly connected to the target",
             "function": "find_direct_impacts()", "module": "workflows/impact_analysis.py:133",
             "details": "Queries the graph for all nodes that have a direct edge to/from the target node. Includes callers, callees, type dependencies, and import relationships.",
             "tools": ["get_neighbors", "get_incoming_edges", "get_outgoing_edges"],
             "outputs": ["direct_callers", "direct_callees", "type_dependencies", "impact_count"]},
            {"id": "find_transitive_impacts", "label": "Find Transitive Impacts", "description": "Traverse the graph to find all transitively affected nodes",
             "function": "find_transitive_impacts()", "module": "workflows/impact_analysis.py:180",
             "details": "Performs breadth-first traversal from the target to find all nodes within N hops. Tracks the path through which each node is affected for traceability.",
             "tools": ["traverse_graph", "compute_reachability"],
             "outputs": ["affected_nodes", "impact_paths", "depth_distribution"]},
            {"id": "find_affected_entry_points", "label": "Find Entry Points", "description": "Identify API endpoints and entry points that could be affected",
             "function": "find_affected_entry_points()", "module": "workflows/impact_analysis.py:230",
             "details": "Filters the affected nodes to identify externally-visible entry points like API routes, CLI commands, event handlers, and public interfaces.",
             "tools": ["filter_entry_points", "get_api_routes"],
             "outputs": ["affected_apis", "affected_events", "public_interfaces"]},
            {"id": "assess_risk", "label": "Assess Risk", "description": "Calculate risk scores based on impact scope and node criticality",
             "function": "assess_risk()", "module": "workflows/impact_analysis.py:280",
             "details": "Computes a risk score based on: number of affected nodes, criticality of affected entry points, test coverage, and historical change frequency.",
             "tools": ["compute_risk_score", "get_test_coverage", "get_change_history"],
             "outputs": ["risk_score", "risk_factors", "recommendations"]},
            {"id": "generate_summary", "label": "Generate Summary", "description": "Generate a human-readable impact summary report",
             "function": "generate_summary()", "module": "workflows/impact_analysis.py:340",
             "details": "Uses LLM to synthesize all collected data into a clear, actionable impact report with visualizations and prioritized recommendations.",
             "tools": ["generate_report"],
             "outputs": ["impact_report", "visualization_data", "action_items"]},
            {"id": "handle_error", "label": "Handle Error", "description": "Handle errors during analysis",
             "function": "handle_error()", "module": "workflows/impact_analysis.py:400",
             "details": "Captures and logs any errors that occur during analysis. Attempts to provide partial results if possible, along with error context.",
             "tools": [],
             "outputs": ["error_message", "partial_results", "recovery_suggestions"]},
        ],
        "edges": [
            {"from": "__start__", "to": "identify_target", "type": "default"},
            {"from": "identify_target", "to": "find_direct_impacts", "label": "found", "type": "success",
             "condition": "Target symbol/file resolved in code graph"},
            {"from": "identify_target", "to": "handle_error", "label": "not found", "type": "error",
             "condition": "Target could not be found in codebase"},
            {"from": "find_direct_impacts", "to": "find_transitive_impacts", "label": "impacts found", "type": "success",
             "condition": "Direct dependencies found, continue tracing"},
            {"from": "find_direct_impacts", "to": "assess_risk", "label": "isolated", "type": "warning",
             "condition": "No direct impacts - leaf node or isolated code"},
            {"from": "find_direct_impacts", "to": "handle_error", "label": "failed", "type": "error",
             "condition": "Error during impact analysis"},
            {"from": "find_transitive_impacts", "to": "find_affected_entry_points", "label": "continue", "type": "success",
             "condition": "Check which API endpoints are affected"},
            {"from": "find_transitive_impacts", "to": "assess_risk", "label": "localized", "type": "warning",
             "condition": "Very localized change - skip API check"},
            {"from": "find_affected_entry_points", "to": "assess_risk", "type": "default",
             "condition": "Entry points identified, assess overall risk"},
            {"from": "assess_risk", "to": "generate_summary", "type": "default",
             "condition": "Generate final impact report"},
            {"from": "generate_summary", "to": "__end__", "type": "default"},
            {"from": "handle_error", "to": "__end__", "type": "error"},
        ],
        "input_schema": {
            "target_code": {"type": "search", "description": "What code are you planning to change?", "required": True, "placeholder": "Search for a function, class, or file...", "search_type": "code"},
            "change_type": {"type": "select", "description": "What kind of change?", "required": True, "options": [
                {"value": "modify_behavior", "label": "Modify behavior/logic"},
                {"value": "change_signature", "label": "Change function signature"},
                {"value": "refactor", "label": "Refactor/restructure"},
                {"value": "delete", "label": "Delete/remove"},
                {"value": "other", "label": "Other"}
            ]},
            "change_description": {"type": "textarea", "description": "Describe the change you're planning", "required": True, "placeholder": "e.g., Adding input validation to reject emails without @ symbol"},
            "depth": {"type": "select", "description": "How deep should the analysis go?", "required": False, "options": [
                {"value": "1", "label": "Direct dependencies only (fast)"},
                {"value": "3", "label": "Up to 3 levels (recommended)"},
                {"value": "5", "label": "Deep analysis (slower)"}
            ]},
        },
        "presets": [
            {"name": "Add validation to user creation", "values": {"target_code": "UserService.createUser", "change_type": "modify_behavior", "change_description": "Adding email format validation before saving to database", "depth": "3"}},
            {"name": "Change database timeout", "values": {"target_code": "DatabasePool", "change_type": "modify_behavior", "change_description": "Increasing connection timeout from 30s to 60s", "depth": "3"}},
        ]
    },
    "entry_point_tracer": {
        "name": "Entry Point Tracer",
        "description": "Trace API routes to database operations",
        "nodes": [
            {"id": "resolve_entry_point", "label": "Resolve Entry Point", "description": "Resolve the API route to its handler function",
             "function": "resolve_entry_point()", "module": "workflows/entry_point_tracer.py:85",
             "details": "Parses the API route pattern and searches the code graph for matching route handlers. Supports Express, FastAPI, Spring, and other common frameworks.",
             "tools": ["parse_route", "find_route_handler", "get_framework_info"],
             "outputs": ["handler_function", "route_metadata", "middleware_chain"]},
            {"id": "trace_to_persistence", "label": "Trace to Persistence", "description": "Follow the call graph to find all database operations",
             "function": "trace_to_persistence()", "module": "workflows/entry_point_tracer.py:140",
             "details": "Performs forward traversal from the handler, following function calls until reaching database/storage operations. Tracks the full call chain for each path.",
             "tools": ["trace_calls", "identify_db_operations", "get_call_chain"],
             "outputs": ["db_operations", "call_paths", "data_flow"]},
            {"id": "analyze_operations", "label": "Analyze Operations", "description": "Analyze the types of database operations (read/write/delete)",
             "function": "analyze_operations()", "module": "workflows/entry_point_tracer.py:200",
             "details": "Classifies each database operation by type (SELECT/INSERT/UPDATE/DELETE), affected tables, and whether it's in a transaction. Identifies potential issues like N+1 queries.",
             "tools": ["classify_operations", "analyze_queries", "detect_patterns"],
             "outputs": ["operation_types", "affected_tables", "performance_issues", "transaction_boundaries"]},
            {"id": "generate_flow_diagram", "label": "Generate Flow Diagram", "description": "Generate a visual flow diagram of the trace",
             "function": "generate_flow_diagram()", "module": "workflows/entry_point_tracer.py:260",
             "details": "Creates a Mermaid diagram showing the flow from API entry point through services to database operations, with annotations for operation types.",
             "tools": ["generate_mermaid", "create_sequence_diagram"],
             "outputs": ["flow_diagram", "sequence_diagram", "data_flow_diagram"]},
            {"id": "generate_summary", "label": "Generate Summary", "description": "Create a summary of the trace results",
             "function": "generate_summary()", "module": "workflows/entry_point_tracer.py:320",
             "details": "Produces a comprehensive trace report including the call hierarchy, all database operations, performance considerations, and security notes.",
             "tools": ["generate_report"],
             "outputs": ["trace_report", "operation_summary", "recommendations"]},
            {"id": "handle_error", "label": "Handle Error", "description": "Handle errors during tracing",
             "function": "handle_error()", "module": "workflows/entry_point_tracer.py:380",
             "details": "Handles cases where the route cannot be found, the trace is incomplete, or analysis fails. Provides diagnostic information.",
             "tools": [],
             "outputs": ["error_details", "partial_trace", "troubleshooting_tips"]},
        ],
        "edges": [
            {"from": "__start__", "to": "resolve_entry_point", "type": "default"},
            {"from": "resolve_entry_point", "to": "trace_to_persistence", "label": "found", "type": "success",
             "condition": "Entry point resolved from route or ID"},
            {"from": "resolve_entry_point", "to": "handle_error", "label": "not found", "type": "error",
             "condition": "Could not find entry point for given route"},
            {"from": "trace_to_persistence", "to": "analyze_operations", "label": "trace complete", "type": "success",
             "condition": "Call chain traced, analyze database operations"},
            {"from": "trace_to_persistence", "to": "generate_summary", "label": "simple endpoint", "type": "warning",
             "condition": "No call chain found - simple/direct endpoint"},
            {"from": "trace_to_persistence", "to": "handle_error", "label": "trace failed", "type": "error",
             "condition": "Failed to trace entry point"},
            {"from": "analyze_operations", "to": "generate_flow_diagram", "label": "complex", "type": "success",
             "condition": "Generate visual diagram for complex trace"},
            {"from": "analyze_operations", "to": "generate_summary", "label": "simple", "type": "warning",
             "condition": "Simple trace (< 2 steps), skip diagram"},
            {"from": "generate_flow_diagram", "to": "generate_summary", "type": "default",
             "condition": "Generate final trace report"},
            {"from": "generate_summary", "to": "__end__", "type": "default"},
            {"from": "handle_error", "to": "__end__", "type": "error"},
        ],
        "input_schema": {
            "api_route": {"type": "search", "description": "Which API endpoint do you want to trace?", "required": True, "placeholder": "Search for an API route or controller...", "search_type": "api"},
            "trace_depth": {"type": "select", "description": "How detailed should the trace be?", "required": False, "options": [
                {"value": "shallow", "label": "Just database calls (fast)"},
                {"value": "standard", "label": "Full call chain (recommended)"},
                {"value": "detailed", "label": "Include all internal calls (verbose)"}
            ]},
            "include_diagram": {"type": "checkbox", "description": "Generate visual flow diagram?", "required": False, "default": True},
        },
        "presets": [
            {"name": "Trace user creation", "values": {"api_route": "POST /api/users", "trace_depth": "standard", "include_diagram": True}},
            {"name": "Trace order lookup", "values": {"api_route": "GET /api/orders/:id", "trace_depth": "standard", "include_diagram": True}},
        ]
    },

    # =========================================================================
    # HIERARCHICAL MIGRATION WORKFLOWS (with subgraphs and Send API)
    # =========================================================================

    "migration_coordinator": {
        "name": "Migration Coordinator",
        "description": "Top-level orchestrator for large-scale migrations with parallel domain processing",
        "is_hierarchical": True,
        "subgraphs": ["domain_processor", "story_executor"],
        "nodes": [
            {"id": "initialize_migration", "label": "Initialize", "description": "Validate configuration and set up tracking",
             "function": "initialize_migration()", "module": "workflows/migration_coordinator.py:180",
             "details": "Validates codebase IDs, initializes metrics tracking, and prepares for domain discovery.",
             "tools": ["codebase/get"],
             "outputs": ["migration_id", "started_at"]},
            {"id": "discover_domains", "label": "Discover Domains", "description": "Find all domains that need migration",
             "function": "discover_domains()", "module": "workflows/migration_coordinator.py:210",
             "details": "Queries the graph for unique domains, computes initial loss, and analyzes cross-domain dependencies.",
             "tools": ["graph/query_domains", "graph/domain_dependencies"],
             "outputs": ["all_domains", "domain_dependencies", "global_loss"]},
            {"id": "plan_domain_batch", "label": "Plan Batch", "description": "Select next batch of domains respecting dependencies",
             "function": "plan_domain_batch()", "module": "workflows/migration_coordinator.py:260",
             "details": "Selects domains whose dependencies are satisfied, up to batch_size limit.",
             "tools": [],
             "outputs": ["current_batch", "pending_domains"]},
            {"id": "process_single_domain", "label": "Process Domain", "description": "Execute domain processor subgraph (parallel via Send)",
             "function": "process_single_domain()", "module": "workflows/migration_coordinator.py:330",
             "details": "Invokes domain_processor subgraph for a single domain. Multiple instances run in parallel via Send API.",
             "tools": [],
             "outputs": ["domain_results"],
             "is_parallel": True,
             "invokes_subgraph": "domain_processor"},
            {"id": "aggregate_batch_results", "label": "Aggregate Results", "description": "Collect and aggregate parallel domain results",
             "function": "aggregate_batch_results()", "module": "workflows/migration_coordinator.py:380",
             "details": "Aggregates results from all parallel domain executions, updates global metrics.",
             "tools": [],
             "outputs": ["domains_by_status", "global_loss", "total_stories_completed"]},
            {"id": "check_iteration_complete", "label": "Check Iteration", "description": "Determine if iteration is complete and check convergence",
             "function": "check_iteration_complete()", "module": "workflows/migration_coordinator.py:420",
             "details": "Checks convergence conditions: loss threshold, all domains done, progress stall, max iterations.",
             "tools": [],
             "outputs": ["converged", "iteration", "loss_history"]},
            {"id": "human_checkpoint", "label": "Human Checkpoint", "description": "Pause for human review of migration progress", "interrupt": True,
             "function": "human_checkpoint()", "module": "workflows/migration_coordinator.py:480",
             "details": "Presents migration summary and offers options: continue, replan, skip_blocked, or abort.",
             "tools": [],
             "outputs": ["human_decision"]},
            {"id": "finalize_migration", "label": "Finalize", "description": "Generate final migration report",
             "function": "finalize_migration()", "module": "workflows/migration_coordinator.py:550",
             "details": "Generates comprehensive summary with metrics, domain results, and loss progression.",
             "tools": [],
             "outputs": ["completed_at", "final_report"]},
            {"id": "handle_failure", "label": "Handle Failure", "description": "Handle migration failure",
             "function": "handle_failure()", "module": "workflows/migration_coordinator.py:600",
             "details": "Records failure state and completion time.",
             "tools": [],
             "outputs": ["error_message"]},
        ],
        "edges": [
            {"from": "__start__", "to": "initialize_migration", "type": "default"},
            {"from": "initialize_migration", "to": "discover_domains", "label": "valid", "type": "success",
             "condition": "Configuration validated successfully"},
            {"from": "initialize_migration", "to": "handle_failure", "label": "invalid", "type": "error",
             "condition": "Missing or invalid codebase IDs"},
            {"from": "discover_domains", "to": "plan_domain_batch", "label": "domains found", "type": "success",
             "condition": "Domains discovered, start batch planning"},
            {"from": "discover_domains", "to": "finalize_migration", "label": "none", "type": "warning",
             "condition": "No domains to migrate"},
            {"from": "discover_domains", "to": "handle_failure", "label": "failed", "type": "error",
             "condition": "Domain discovery failed"},
            {"from": "plan_domain_batch", "to": "process_single_domain", "label": "batch ready", "type": "success",
             "condition": "Domains selected, fan-out to parallel processing (Send API)"},
            {"from": "plan_domain_batch", "to": "check_iteration_complete", "label": "batch empty", "type": "default",
             "condition": "No more domains to process this iteration"},
            {"from": "plan_domain_batch", "to": "human_checkpoint", "label": "all blocked", "type": "warning",
             "condition": "All remaining domains blocked by dependencies"},
            {"from": "process_single_domain", "to": "aggregate_batch_results", "type": "default",
             "condition": "Fan-in: aggregate all parallel results"},
            {"from": "aggregate_batch_results", "to": "plan_domain_batch", "type": "default",
             "condition": "Results aggregated, plan next batch"},
            {"from": "check_iteration_complete", "to": "finalize_migration", "label": "converged", "type": "success",
             "condition": "Loss < threshold or all domains complete"},
            {"from": "check_iteration_complete", "to": "plan_domain_batch", "label": "continue", "type": "default",
             "condition": "More work needed, continue to next iteration"},
            {"from": "check_iteration_complete", "to": "human_checkpoint", "label": "stalled", "type": "warning",
             "condition": "Progress stalled or max iterations reached"},
            {"from": "human_checkpoint", "to": "plan_domain_batch", "label": "continue", "type": "success",
             "condition": "Human approved continuation"},
            {"from": "human_checkpoint", "to": "discover_domains", "label": "replan", "type": "default",
             "condition": "Human requested replanning"},
            {"from": "human_checkpoint", "to": "finalize_migration", "label": "abort", "type": "error",
             "condition": "Human aborted migration"},
            {"from": "finalize_migration", "to": "__end__", "type": "default"},
            {"from": "handle_failure", "to": "__end__", "type": "error"},
        ],
        "input_schema": {
            "migration_name": {"type": "string", "description": "A friendly name for this migration", "required": True, "placeholder": "e.g., Legacy Auth to OAuth2"},
            "legacy_codebases": {"type": "search", "description": "Search for legacy codebases to migrate", "required": True, "placeholder": "Search codebases...", "search_type": "codebase"},
            "target_codebase": {"type": "search", "description": "Search for the target codebase", "required": True, "placeholder": "Search target...", "search_type": "codebase"},
            "domain_batch_size": {"type": "select", "description": "How many domains to process in parallel?", "required": False, "options": [
                {"value": "1", "label": "1 (Sequential)"},
                {"value": "3", "label": "3 (Recommended)"},
                {"value": "5", "label": "5 (Aggressive)"},
                {"value": "10", "label": "10 (Maximum parallelism)"}
            ]},
            "story_batch_size": {"type": "select", "description": "How many stories per domain in parallel?", "required": False, "options": [
                {"value": "1", "label": "1 (Sequential)"},
                {"value": "5", "label": "5 (Recommended)"},
                {"value": "10", "label": "10 (Aggressive)"}
            ]},
        },
        "presets": [
            {"name": "Small migration (sequential)", "values": {"migration_name": "Small migration", "domain_batch_size": "1", "story_batch_size": "1"}},
            {"name": "Standard migration", "values": {"migration_name": "Standard migration", "domain_batch_size": "3", "story_batch_size": "5"}},
            {"name": "Large migration (parallel)", "values": {"migration_name": "Large migration", "domain_batch_size": "5", "story_batch_size": "10"}},
        ]
    },

    "domain_processor": {
        "name": "Domain Processor",
        "description": "Processes a single domain with parallel story execution (subgraph)",
        "is_subgraph": True,
        "parent_graph": "migration_coordinator",
        "nodes": [
            {"id": "load_domain_deltas", "label": "Load Deltas", "description": "Load migration deltas for this domain (paginated)",
             "function": "load_domain_deltas()", "module": "workflows/domain_processor.py:120",
             "details": "Queries MIGRATION_DELTA nodes for this domain with pagination support.",
             "tools": ["graph/query_nodes"],
             "outputs": ["deltas", "total_deltas", "domain_loss_before"]},
            {"id": "find_unblocked_deltas", "label": "Find Unblocked", "description": "Filter deltas to find those ready for work",
             "function": "find_unblocked_deltas()", "module": "workflows/domain_processor.py:160",
             "details": "Identifies deltas whose dependencies are satisfied.",
             "tools": [],
             "outputs": ["unblocked_deltas", "blocking_issues"]},
            {"id": "generate_stories", "label": "Generate Stories", "description": "Create migration stories for unblocked deltas",
             "function": "generate_stories()", "module": "workflows/domain_processor.py:200",
             "details": "Generates stories with titles, descriptions, and acceptance criteria.",
             "tools": [],
             "outputs": ["generated_stories"]},
            {"id": "execute_single_story", "label": "Execute Story", "description": "Execute story via story_executor subgraph (parallel via Send)",
             "function": "execute_single_story()", "module": "workflows/domain_processor.py:260",
             "details": "Invokes story_executor subgraph. Multiple instances run in parallel via Send API.",
             "tools": [],
             "outputs": ["story_results"],
             "is_parallel": True,
             "invokes_subgraph": "story_executor"},
            {"id": "aggregate_results", "label": "Aggregate Results", "description": "Collect results from parallel story executions",
             "function": "aggregate_results()", "module": "workflows/domain_processor.py:320",
             "details": "Aggregates completion counts and computes total progress.",
             "tools": [],
             "outputs": ["stories_completed", "stories_failed", "total_progress"]},
            {"id": "check_blocked", "label": "Check Blocked", "description": "Analyze why no unblocked deltas exist",
             "function": "check_blocked()", "module": "workflows/domain_processor.py:360",
             "details": "Determines if domain is complete or blocked.",
             "tools": [],
             "outputs": ["blocking_issues"]},
            {"id": "finalize_domain", "label": "Finalize", "description": "Prepare domain result for parent",
             "function": "finalize_domain()", "module": "workflows/domain_processor.py:390",
             "details": "Sets final status for aggregation by coordinator.",
             "tools": [],
             "outputs": ["status"]},
            {"id": "handle_failure", "label": "Handle Failure", "description": "Handle domain processing failure",
             "function": "handle_failure()", "module": "workflows/domain_processor.py:400",
             "details": "Records failure state.",
             "tools": [],
             "outputs": ["error_message"]},
        ],
        "edges": [
            {"from": "__start__", "to": "load_domain_deltas", "type": "default"},
            {"from": "load_domain_deltas", "to": "find_unblocked_deltas", "label": "loaded", "type": "success",
             "condition": "Deltas loaded successfully"},
            {"from": "load_domain_deltas", "to": "handle_failure", "label": "failed", "type": "error",
             "condition": "Failed to load deltas"},
            {"from": "find_unblocked_deltas", "to": "generate_stories", "label": "found", "type": "success",
             "condition": "Unblocked deltas available"},
            {"from": "find_unblocked_deltas", "to": "check_blocked", "label": "none", "type": "warning",
             "condition": "No unblocked deltas"},
            {"from": "generate_stories", "to": "execute_single_story", "type": "success",
             "condition": "Fan-out: execute stories in parallel (Send API)"},
            {"from": "execute_single_story", "to": "aggregate_results", "type": "default",
             "condition": "Fan-in: collect all story results"},
            {"from": "aggregate_results", "to": "finalize_domain", "type": "default",
             "condition": "Results aggregated"},
            {"from": "check_blocked", "to": "finalize_domain", "type": "default",
             "condition": "Blocking analysis complete"},
            {"from": "finalize_domain", "to": "__end__", "type": "default"},
            {"from": "handle_failure", "to": "__end__", "type": "error"},
        ],
        "input_schema": {}
    },

    "story_executor": {
        "name": "Story Executor",
        "description": "Executes a single migration story with rollback support (innermost subgraph)",
        "is_subgraph": True,
        "parent_graph": "domain_processor",
        "nodes": [
            {"id": "analyze_component", "label": "Analyze Component", "description": "Analyze target component for migration",
             "function": "analyze_component()", "module": "workflows/story_executor.py:100",
             "details": "Gets component details and analyzes migration requirements.",
             "tools": ["graph/get_node", "analysis/migration_requirements"],
             "outputs": ["component_analysis"]},
            {"id": "generate_migration_code", "label": "Generate Code", "description": "Generate code changes for migration",
             "function": "generate_migration_code()", "module": "workflows/story_executor.py:140",
             "details": "Uses LLM to generate migration plan and code changes.",
             "tools": ["codegen/migration"],
             "outputs": ["migration_plan", "generated_changes"]},
            {"id": "apply_changes", "label": "Apply Changes", "description": "Apply generated code changes with rollback tracking",
             "function": "apply_changes()", "module": "workflows/story_executor.py:180",
             "details": "Applies changes to files, tracking original content for rollback.",
             "tools": ["file/read", "file/write", "file/delete"],
             "outputs": ["applied_changes", "rollback_info"]},
            {"id": "run_tests", "label": "Run Tests", "description": "Run tests to validate changes",
             "function": "run_tests()", "module": "workflows/story_executor.py:240",
             "details": "Runs affected tests. Critical failures trigger rollback.",
             "tools": ["test/run_affected"],
             "outputs": ["test_results", "tests_passed", "tests_failed"]},
            {"id": "validate_migration", "label": "Validate", "description": "Recompute distance to validate migration progress",
             "function": "validate_migration()", "module": "workflows/story_executor.py:290",
             "details": "Recomputes delta distance to measure actual progress.",
             "tools": ["graph/recompute_delta"],
             "outputs": ["new_distance", "validation_result"]},
            {"id": "handle_failure", "label": "Handle Failure", "description": "Handle failure with rollback",
             "function": "handle_failure()", "module": "workflows/story_executor.py:330",
             "details": "Rolls back applied changes and records error.",
             "tools": ["file/write"],
             "outputs": ["error_message"]},
            {"id": "finalize_story", "label": "Finalize", "description": "Prepare story result for parent",
             "function": "finalize_story()", "module": "workflows/story_executor.py:350",
             "details": "Sets final status for aggregation.",
             "tools": [],
             "outputs": ["status"]},
        ],
        "edges": [
            {"from": "__start__", "to": "analyze_component", "type": "default"},
            {"from": "analyze_component", "to": "generate_migration_code", "label": "analyzed", "type": "success",
             "condition": "Component analysis complete"},
            {"from": "analyze_component", "to": "handle_failure", "label": "failed", "type": "error",
             "condition": "Analysis failed"},
            {"from": "generate_migration_code", "to": "apply_changes", "label": "generated", "type": "success",
             "condition": "Code changes generated"},
            {"from": "generate_migration_code", "to": "finalize_story", "label": "no changes", "type": "warning",
             "condition": "No changes needed (already migrated)"},
            {"from": "generate_migration_code", "to": "handle_failure", "label": "failed", "type": "error",
             "condition": "Code generation failed"},
            {"from": "apply_changes", "to": "run_tests", "label": "applied", "type": "success",
             "condition": "Changes applied successfully"},
            {"from": "apply_changes", "to": "handle_failure", "label": "failed", "type": "error",
             "condition": "Failed to apply (rolled back)"},
            {"from": "run_tests", "to": "validate_migration", "label": "passed", "type": "success",
             "condition": "Tests passed or no critical failures"},
            {"from": "run_tests", "to": "handle_failure", "label": "critical fail", "type": "error",
             "condition": "Critical test failures (rolled back)"},
            {"from": "validate_migration", "to": "finalize_story", "type": "default",
             "condition": "Validation complete"},
            {"from": "handle_failure", "to": "__end__", "type": "error"},
            {"from": "finalize_story", "to": "__end__", "type": "default"},
        ],
        "input_schema": {}
    }
}

# In-memory storage
run_history = []
threads_cache = {}
saved_presets = {}  # User-saved presets


class RunInput(BaseModel):
    graph_id: str
    input_data: dict


class HumanInput(BaseModel):
    action: str
    feedback: Optional[str] = None


class PresetInput(BaseModel):
    graph_id: str
    name: str
    values: dict


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main UI."""
    return get_embedded_html()


@app.get("/api/graphs")
async def list_graphs():
    """List available graphs."""
    return GRAPHS


@app.get("/api/graphs/{graph_id}")
async def get_graph(graph_id: str):
    """Get a specific graph."""
    if graph_id not in GRAPHS:
        raise HTTPException(status_code=404, detail=f"Graph {graph_id} not found")
    return GRAPHS[graph_id]


@app.get("/api/history")
async def get_history():
    """Get run history."""
    return run_history[-100:]


@app.delete("/api/history")
async def clear_history():
    """Clear run history."""
    run_history.clear()
    return {"status": "cleared"}


@app.get("/api/threads")
async def list_threads():
    """List all threads from LangGraph API."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{LANGGRAPH_API}/threads")
            if response.status_code == 200:
                return response.json()
            return []
    except Exception as e:
        return []


@app.post("/api/threads")
async def create_thread():
    """Create a new thread."""
    async with httpx.AsyncClient() as client:
        response = await client.post(f"{LANGGRAPH_API}/threads", json={})
        data = response.json()
        threads_cache[data["thread_id"]] = data
        return data


@app.get("/api/threads/{thread_id}")
async def get_thread(thread_id: str):
    """Get thread details."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{LANGGRAPH_API}/threads/{thread_id}")
        return response.json()


@app.delete("/api/threads/{thread_id}")
async def delete_thread(thread_id: str):
    """Delete a thread."""
    async with httpx.AsyncClient() as client:
        response = await client.delete(f"{LANGGRAPH_API}/threads/{thread_id}")
        if thread_id in threads_cache:
            del threads_cache[thread_id]
        return {"status": "deleted", "thread_id": thread_id}


@app.get("/api/threads/{thread_id}/state")
async def get_thread_state(thread_id: str):
    """Get thread state."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{LANGGRAPH_API}/threads/{thread_id}/state")
        return response.json()


@app.get("/api/threads/{thread_id}/history")
async def get_thread_history(thread_id: str):
    """Get thread checkpoint history."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{LANGGRAPH_API}/threads/{thread_id}/history")
        return response.json()


@app.post("/api/runs")
async def create_run(run_input: RunInput):
    """Create and execute a run."""
    async with httpx.AsyncClient(timeout=120.0) as client:
        thread_response = await client.post(f"{LANGGRAPH_API}/threads", json={})
        thread = thread_response.json()
        thread_id = thread["thread_id"]

        run_response = await client.post(
            f"{LANGGRAPH_API}/threads/{thread_id}/runs",
            json={
                "assistant_id": run_input.graph_id,
                "input": run_input.input_data,
                "stream_mode": ["values", "updates"],
            }
        )
        run = run_response.json()

        history_entry = {
            "thread_id": thread_id,
            "run_id": run["run_id"],
            "graph_id": run_input.graph_id,
            "graph_name": GRAPHS.get(run_input.graph_id, {}).get("name", run_input.graph_id),
            "input": run_input.input_data,
            "status": run.get("status", "pending"),
            "created_at": datetime.now().isoformat(),
        }
        run_history.append(history_entry)

        return {
            "thread_id": thread_id,
            "run_id": run["run_id"],
            "status": run.get("status", "pending")
        }


@app.get("/api/threads/{thread_id}/runs/{run_id}")
async def get_run_status(thread_id: str, run_id: str):
    """Get run status."""
    async with httpx.AsyncClient() as client:
        response = await client.get(f"{LANGGRAPH_API}/threads/{thread_id}/runs/{run_id}")
        data = response.json()

        for entry in run_history:
            if entry.get("run_id") == run_id:
                entry["status"] = data.get("status", entry["status"])
                break

        return data


@app.post("/api/threads/{thread_id}/runs/{run_id}/resume")
async def resume_run(thread_id: str, run_id: str, human_input: HumanInput):
    """Resume an interrupted run."""
    async with httpx.AsyncClient(timeout=120.0) as client:
        state_response = await client.get(f"{LANGGRAPH_API}/threads/{thread_id}/state")
        state = state_response.json()

        update_data = {
            "values": {
                "human_decision": human_input.action,
                "human_feedback": human_input.feedback,
            }
        }

        await client.post(f"{LANGGRAPH_API}/threads/{thread_id}/state", json=update_data)

        resume_response = await client.post(
            f"{LANGGRAPH_API}/threads/{thread_id}/runs",
            json={
                "assistant_id": state.get("assistant_id", "migration_orchestrator"),
                "input": None,
            }
        )

        return resume_response.json()


@app.get("/api/threads/{thread_id}/runs/{run_id}/stream")
async def stream_run(thread_id: str, run_id: str):
    """Stream run updates via SSE."""
    async def generate():
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                async with client.stream(
                    "GET",
                    f"{LANGGRAPH_API}/threads/{thread_id}/runs/{run_id}/stream"
                ) as response:
                    async for chunk in response.aiter_text():
                        yield chunk
            except httpx.ReadTimeout:
                yield 'data: {"event": "timeout"}\n\n'
            except Exception as e:
                yield f'data: {{"event": "error", "error": "{str(e)}"}}\n\n'

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/presets/{graph_id}")
async def get_presets(graph_id: str):
    """Get presets for a graph."""
    builtin = GRAPHS.get(graph_id, {}).get("presets", [])
    user_presets = saved_presets.get(graph_id, [])
    return {"builtin": builtin, "user": user_presets}


@app.post("/api/presets")
async def save_preset(preset: PresetInput):
    """Save a user preset."""
    if preset.graph_id not in saved_presets:
        saved_presets[preset.graph_id] = []
    saved_presets[preset.graph_id].append({"name": preset.name, "values": preset.values})
    return {"status": "saved"}


@app.delete("/api/presets/{graph_id}/{preset_name}")
async def delete_preset(graph_id: str, preset_name: str):
    """Delete a user preset."""
    if graph_id in saved_presets:
        saved_presets[graph_id] = [p for p in saved_presets[graph_id] if p["name"] != preset_name]
    return {"status": "deleted"}


@app.get("/api/health")
async def health():
    """Check health."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{LANGGRAPH_API}/ok")
            return {"status": "healthy", "langgraph_api": response.json()}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}


def get_embedded_html():
    """Return the full HTML UI."""
    return '''<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LangGraph Studio</title>
    <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/panzoom@9.4.3/dist/panzoom.min.js"></script>
    <style>
        /* Theme Variables */
        :root {
            --bg-primary: #0f0f17;
            --bg-secondary: #1a1a2e;
            --bg-tertiary: #16213e;
            --bg-card: #0f3460;
            --bg-hover: #1a3a5c;
            --accent: #e94560;
            --accent-hover: #ff6b6b;
            --accent-secondary: #4361ee;
            --text-primary: #f0f0f0;
            --text-secondary: #a0a0a0;
            --text-muted: #6b7280;
            --border: #2a2a4a;
            --success: #10b981;
            --warning: #f59e0b;
            --error: #ef4444;
            --info: #3b82f6;
            --code-bg: #0d1117;
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        }

        [data-theme="light"] {
            --bg-primary: #f8fafc;
            --bg-secondary: #ffffff;
            --bg-tertiary: #f1f5f9;
            --bg-card: #e2e8f0;
            --bg-hover: #cbd5e1;
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --text-muted: #94a3b8;
            --border: #e2e8f0;
            --code-bg: #f1f5f9;
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }

        * { margin: 0; padding: 0; box-sizing: border-box; }

        html {
            height: 100%;
            width: 100%;
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            height: 100%;
            width: 100%;
            overflow: hidden;
        }

        /* Header */
        .header {
            background: var(--bg-secondary);
            padding: 0.6rem 1rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            gap: 1rem;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            z-index: 1000;
            height: 48px;
        }

        .logo {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-weight: 600;
            font-size: 1rem;
        }

        .logo-icon {
            width: 24px;
            height: 24px;
            background: linear-gradient(135deg, var(--accent), var(--accent-secondary));
            border-radius: 6px;
        }

        .header-actions {
            margin-left: auto;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .status-pill {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.7rem;
            background: var(--bg-tertiary);
            border-radius: 20px;
            font-size: 0.75rem;
        }

        .status-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--success);
        }

        .status-dot.error { background: var(--error); }

        .icon-btn {
            width: 32px;
            height: 32px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: var(--bg-tertiary);
            border: none;
            border-radius: 6px;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.15s;
        }

        .icon-btn:hover {
            background: var(--bg-hover);
            color: var(--text-primary);
        }

        .icon-btn.active {
            background: var(--accent);
            color: white;
        }

        /* Layout */
        .app-container {
            display: flex;
            position: absolute;
            top: 48px;
            left: 0;
            right: 0;
            bottom: 0;
        }

        /* Panels */
        .panel {
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            transition: width 0.2s;
        }

        .panel.collapsed {
            width: 40px !important;
        }

        .panel.collapsed .panel-content {
            display: none;
        }

        .panel-header {
            padding: 0.75rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            gap: 0.5rem;
            min-height: 44px;
        }

        .panel-title {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-secondary);
            flex: 1;
        }

        .panel.collapsed .panel-title {
            display: none;
        }

        .panel-content {
            flex: 1;
            overflow-y: auto;
            padding: 0.75rem;
        }

        .collapse-btn {
            width: 24px;
            height: 24px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: none;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            border-radius: 4px;
        }

        .collapse-btn:hover {
            background: var(--bg-hover);
            color: var(--text-primary);
        }

        /* Sidebar */
        .sidebar {
            width: 240px;
            min-width: 40px;
        }

        .workflow-list {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .workflow-item {
            padding: 0.6rem 0.75rem;
            background: var(--bg-tertiary);
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.15s;
            border: 1px solid transparent;
        }

        .workflow-item:hover {
            background: var(--bg-hover);
        }

        .workflow-item.selected {
            border-color: var(--accent);
            background: var(--bg-card);
        }

        .workflow-item h3 {
            font-size: 0.8rem;
            font-weight: 500;
            margin-bottom: 0.15rem;
        }

        .workflow-item p {
            font-size: 0.65rem;
            color: var(--text-muted);
            line-height: 1.3;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        .workflow-item-header {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            flex-wrap: wrap;
        }

        .workflow-badge {
            font-size: 0.55rem;
            padding: 0.15rem 0.35rem;
            border-radius: 3px;
            font-weight: 500;
        }

        .workflow-badge.hierarchical {
            background: #dbeafe;
            color: #1d4ed8;
            border: 1px solid #3b82f6;
        }

        .workflow-badge.subgraph {
            background: #f3e8ff;
            color: #7c3aed;
            border: 1px solid #a855f7;
        }

        .workflow-parent {
            display: block;
            font-size: 0.6rem;
            color: var(--text-muted);
            margin-top: 0.2rem;
        }

        /* Thread List */
        .section-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.5rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
        }

        .section-title {
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
        }

        .thread-list {
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
            margin-top: 1rem;
        }

        .thread-item {
            padding: 0.5rem 0.6rem;
            background: var(--bg-tertiary);
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.7rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .thread-item:hover {
            background: var(--bg-hover);
        }

        .thread-item .status-badge {
            padding: 0.1rem 0.3rem;
            border-radius: 3px;
            font-size: 0.55rem;
            font-weight: 600;
            text-transform: uppercase;
        }

        .status-badge.success { background: var(--success); color: #000; }
        .status-badge.error { background: var(--error); color: #fff; }
        .status-badge.running { background: var(--accent); color: #fff; }
        .status-badge.pending { background: var(--warning); color: #000; }
        .status-badge.interrupted { background: var(--info); color: #fff; }

        /* Main Content */
        .main-content {
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            background: var(--bg-primary);
        }

        /* Graph Container */
        .graph-container {
            flex: 1;
            min-height: 0;
            position: relative;
            overflow: hidden;
            background: var(--bg-primary);
        }

        .graph-toolbar {
            position: absolute;
            top: 0.75rem;
            left: 0.75rem;
            right: 0.75rem;
            display: flex;
            gap: 0.3rem;
            z-index: 10;
        }

        .drawer-toggle {
            display: none;
            width: 32px;
            height: 32px;
            align-items: center;
            justify-content: center;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 6px;
            color: var(--text-secondary);
            cursor: pointer;
            margin-left: auto;
        }

        .drawer-toggle:hover {
            background: var(--bg-hover);
            color: var(--text-primary);
        }

        @media (max-width: 1024px) {
            .drawer-toggle-right { display: flex; }
        }

        .graph-zoom-controls {
            position: absolute;
            bottom: 0.75rem;
            right: 0.75rem;
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
            z-index: 10;
        }

        .zoom-btn {
            width: 32px;
            height: 32px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 6px;
            color: var(--text-secondary);
            cursor: pointer;
            font-size: 1rem;
        }

        .zoom-btn:hover {
            background: var(--bg-hover);
            color: var(--text-primary);
        }

        .graph-wrapper {
            width: 100%;
            height: 100%;
            position: relative;
            overflow: hidden;
        }

        .mermaid {
            width: 100%;
            height: 100%;
            transform-origin: 0 0;
        }

        .mermaid svg {
            width: 100% !important;
            height: 100% !important;
            max-width: none !important;
            max-height: none !important;
        }

        /* Node States */
        .node-active rect, .node-active polygon, .node-active circle {
            stroke: var(--accent) !important;
            stroke-width: 3px !important;
            filter: drop-shadow(0 0 10px var(--accent));
            animation: pulse-node 1.5s infinite;
        }

        .node-completed rect, .node-completed polygon {
            stroke: var(--success) !important;
            stroke-width: 2px !important;
        }

        .node-error rect, .node-error polygon {
            stroke: var(--error) !important;
            stroke-width: 2px !important;
        }

        @keyframes pulse-node {
            0%, 100% { filter: drop-shadow(0 0 5px var(--accent)); }
            50% { filter: drop-shadow(0 0 15px var(--accent)); }
        }

        /* Execution Progress */
        .progress-bar {
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--bg-tertiary);
        }

        .progress-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--accent), var(--accent-secondary));
            transition: width 0.3s;
        }

        /* Right Panel */
        .right-panel {
            width: 360px;
            min-width: 40px;
            border-left: 1px solid var(--border);
            border-right: none;
        }

        /* Tabs */
        .tabs {
            display: flex;
            border-bottom: 1px solid var(--border);
            padding: 0 0.75rem;
        }

        .tab {
            padding: 0.6rem 0.9rem;
            background: none;
            border: none;
            color: var(--text-muted);
            font-size: 0.75rem;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            transition: all 0.15s;
        }

        .tab:hover {
            color: var(--text-primary);
        }

        .tab.active {
            color: var(--accent);
            border-bottom-color: var(--accent);
        }

        .tab-content {
            display: none;
            padding: 0.75rem;
            overflow-y: auto;
            flex: 1;
        }

        .tab-content.active {
            display: block;
        }

        /* Form */
        .form-group {
            margin-bottom: 0.75rem;
        }

        .form-label {
            display: flex;
            align-items: center;
            gap: 0.25rem;
            font-size: 0.75rem;
            margin-bottom: 0.3rem;
            color: var(--text-secondary);
        }

        .form-label .required {
            color: var(--error);
        }

        .form-input {
            width: 100%;
            padding: 0.5rem 0.7rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-primary);
            font-size: 0.8rem;
        }

        .form-input:focus {
            outline: none;
            border-color: var(--accent);
        }

        .form-input.error {
            border-color: var(--error);
        }

        .form-hint {
            font-size: 0.65rem;
            color: var(--text-muted);
            margin-top: 0.2rem;
        }

        .form-error {
            font-size: 0.65rem;
            color: var(--error);
            margin-top: 0.2rem;
        }

        /* Select dropdown */
        .form-select {
            width: 100%;
            padding: 0.5rem 0.7rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-primary);
            font-size: 0.8rem;
            cursor: pointer;
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='%236b7280' viewBox='0 0 16 16'%3E%3Cpath d='M8 11L3 6h10l-5 5z'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 0.7rem center;
            padding-right: 2rem;
        }

        .form-select:focus {
            outline: none;
            border-color: var(--accent);
        }

        /* Textarea */
        .form-textarea {
            width: 100%;
            padding: 0.5rem 0.7rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-primary);
            font-size: 0.8rem;
            font-family: inherit;
            resize: vertical;
            min-height: 60px;
        }

        .form-textarea:focus {
            outline: none;
            border-color: var(--accent);
        }

        /* Checkbox */
        .checkbox-wrapper {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            cursor: pointer;
            font-size: 0.8rem;
        }

        .checkbox-wrapper input[type="checkbox"] {
            width: 16px;
            height: 16px;
            accent-color: var(--accent);
            cursor: pointer;
        }

        .checkbox-label {
            color: var(--text-primary);
        }

        /* Search input with autocomplete */
        .search-input-wrapper {
            position: relative;
        }

        .search-input {
            padding-left: 2rem;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14' fill='%236b7280' viewBox='0 0 24 24'%3E%3Cpath d='M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z' stroke='%236b7280' stroke-width='2' fill='none'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: 0.7rem center;
        }

        .search-results {
            position: absolute;
            top: 100%;
            left: 0;
            right: 0;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 4px;
            margin-top: 0.25rem;
            z-index: 100;
            max-height: 250px;
            overflow-y: auto;
            display: none;
            box-shadow: var(--shadow);
        }

        .search-results.open {
            display: block;
        }

        .search-result-item {
            display: flex;
            align-items: flex-start;
            gap: 0.5rem;
            padding: 0.6rem 0.7rem;
            cursor: pointer;
            border-bottom: 1px solid var(--border);
        }

        .search-result-item:last-child {
            border-bottom: none;
        }

        .search-result-item:hover {
            background: var(--bg-hover);
        }

        .search-result-icon {
            width: 20px;
            height: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: var(--bg-tertiary);
            border-radius: 3px;
            font-size: 0.75rem;
            color: var(--accent);
            flex-shrink: 0;
        }

        .search-result-content {
            flex: 1;
            min-width: 0;
        }

        .search-result-label {
            font-size: 0.8rem;
            color: var(--text-primary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .search-result-label strong {
            color: var(--accent);
        }

        .search-result-meta {
            font-size: 0.65rem;
            color: var(--text-muted);
            margin-top: 0.15rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .search-loading, .search-empty, .search-error {
            padding: 0.75rem;
            text-align: center;
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .search-error {
            color: var(--error);
        }

        /* Presets */
        .presets-dropdown {
            position: relative;
        }

        .presets-btn {
            width: 100%;
            padding: 0.5rem;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-secondary);
            font-size: 0.75rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .presets-menu {
            position: absolute;
            top: 100%;
            left: 0;
            right: 0;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 4px;
            margin-top: 0.25rem;
            z-index: 100;
            max-height: 200px;
            overflow-y: auto;
            display: none;
            box-shadow: var(--shadow);
        }

        .presets-menu.open {
            display: block;
        }

        .preset-item {
            padding: 0.5rem 0.7rem;
            cursor: pointer;
            font-size: 0.75rem;
            border-bottom: 1px solid var(--border);
        }

        .preset-item:last-child {
            border-bottom: none;
        }

        .preset-item:hover {
            background: var(--bg-hover);
        }

        /* Buttons */
        .btn {
            padding: 0.5rem 1rem;
            background: var(--accent);
            color: white;
            border: none;
            border-radius: 4px;
            font-size: 0.8rem;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.15s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.4rem;
        }

        .btn:hover {
            background: var(--accent-hover);
        }

        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        .btn-full { width: 100%; }
        .btn-sm { padding: 0.35rem 0.7rem; font-size: 0.7rem; }
        .btn-secondary { background: var(--bg-tertiary); color: var(--text-primary); }
        .btn-secondary:hover { background: var(--bg-hover); }
        .btn-success { background: var(--success); }
        .btn-danger { background: var(--error); }
        .btn-outline {
            background: transparent;
            border: 1px solid var(--border);
            color: var(--text-primary);
        }

        .btn-group {
            display: flex;
            gap: 0.4rem;
        }

        .btn-group .btn { flex: 1; }

        /* Output */
        .output-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.5rem;
        }

        .output-actions {
            display: flex;
            gap: 0.3rem;
        }

        .output-box {
            background: var(--code-bg);
            border-radius: 6px;
            padding: 0.75rem;
            font-family: 'SF Mono', 'Fira Code', monospace;
            font-size: 0.7rem;
            line-height: 1.5;
            overflow-x: auto;
            max-height: 300px;
            overflow-y: auto;
        }

        /* JSON Syntax Highlighting */
        .json-key { color: #79c0ff; }
        .json-string { color: #a5d6ff; }
        .json-number { color: #79c0ff; }
        .json-boolean { color: #ff7b72; }
        .json-null { color: #ff7b72; }
        .json-bracket { color: #8b949e; }

        /* Status Card */
        .status-card {
            background: var(--bg-tertiary);
            border-radius: 6px;
            padding: 0.75rem;
            margin-bottom: 0.75rem;
            border-left: 3px solid var(--border);
        }

        .status-card.running { border-left-color: var(--accent); }
        .status-card.success { border-left-color: var(--success); }
        .status-card.error { border-left-color: var(--error); }
        .status-card.interrupted { border-left-color: var(--info); }

        .status-card-header {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.4rem;
        }

        .status-card-title {
            font-size: 0.8rem;
            font-weight: 500;
        }

        .status-card-meta {
            font-size: 0.65rem;
            color: var(--text-muted);
        }

        /* Spinner */
        .spinner {
            width: 14px;
            height: 14px;
            border: 2px solid var(--border);
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* Human Review */
        .human-review {
            background: var(--bg-tertiary);
            border: 1px solid var(--info);
            border-radius: 6px;
            padding: 0.75rem;
            margin-bottom: 0.75rem;
        }

        .human-review-header {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            color: var(--info);
            font-size: 0.8rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
        }

        .human-review textarea {
            width: 100%;
            min-height: 60px;
            padding: 0.5rem;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            border-radius: 4px;
            color: var(--text-primary);
            font-size: 0.75rem;
            resize: vertical;
            margin-bottom: 0.5rem;
        }

        /* Execution Log */
        .log-entry {
            padding: 0.3rem 0;
            border-bottom: 1px solid var(--border);
            font-size: 0.7rem;
        }

        .log-entry:last-child { border-bottom: none; }

        .log-time {
            color: var(--text-muted);
            font-size: 0.6rem;
            margin-right: 0.5rem;
        }

        .log-node {
            color: var(--accent);
            font-weight: 500;
        }

        /* Node Details */
        .node-details {
            background: var(--bg-tertiary);
            border-radius: 6px;
            padding: 0.75rem;
            margin-top: 0.75rem;
            border: 1px solid var(--border);
        }

        .node-details-header {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.5rem;
        }

        .node-details-header .icon-btn {
            margin-left: auto;
        }

        .node-details-title {
            font-size: 0.85rem;
            font-weight: 600;
        }

        .node-function {
            background: var(--code-bg);
            border-radius: 4px;
            padding: 0.4rem 0.6rem;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .function-name {
            font-family: 'SF Mono', 'Fira Code', monospace;
            font-size: 0.75rem;
            color: var(--accent);
            font-weight: 500;
        }

        .function-module {
            font-size: 0.65rem;
            color: var(--text-muted);
            font-family: 'SF Mono', 'Fira Code', monospace;
        }

        .node-details-description {
            font-size: 0.75rem;
            color: var(--text-primary);
            line-height: 1.5;
            margin-bottom: 0.5rem;
        }

        .node-details-full {
            font-size: 0.7rem;
            color: var(--text-secondary);
            line-height: 1.6;
            margin-bottom: 0.75rem;
            padding: 0.5rem;
            background: var(--bg-primary);
            border-radius: 4px;
        }

        .node-section {
            margin-top: 0.75rem;
            padding-top: 0.5rem;
            border-top: 1px solid var(--border);
        }

        .node-section-title {
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.4rem;
        }

        .node-tools, .node-outputs {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
        }

        .tool-tag {
            padding: 0.2rem 0.5rem;
            background: var(--accent-secondary);
            color: white;
            border-radius: 3px;
            font-size: 0.65rem;
            font-family: 'SF Mono', monospace;
        }

        .output-tag {
            padding: 0.2rem 0.5rem;
            background: var(--bg-card);
            color: var(--text-primary);
            border-radius: 3px;
            font-size: 0.65rem;
            font-family: 'SF Mono', monospace;
            border: 1px solid var(--border);
        }

        .node-interrupt-badge {
            margin-top: 0.5rem;
            padding: 0.4rem 0.6rem;
            background: var(--info);
            color: white;
            border-radius: 4px;
            font-size: 0.7rem;
            display: inline-block;
        }

        .node-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }

        .parallel-badge {
            padding: 0.3rem 0.5rem;
            background: #dbeafe;
            color: #1d4ed8;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 500;
            border: 1px solid #3b82f6;
        }

        .subgraph-badge {
            padding: 0.3rem 0.5rem;
            background: #f3e8ff;
            color: #7c3aed;
            border-radius: 4px;
            font-size: 0.7rem;
            font-weight: 500;
            border: 1px solid #a855f7;
            transition: all 0.15s;
        }

        .subgraph-badge:hover {
            background: #e9d5ff;
            border-color: #9333ea;
        }

        .node-execution-output {
            background: var(--code-bg);
            border-radius: 4px;
            padding: 0.5rem;
            font-family: 'SF Mono', monospace;
            font-size: 0.65rem;
            max-height: 150px;
            overflow-y: auto;
            white-space: pre-wrap;
        }

        /* Routing Legend */
        .routing-legend {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-top: 0.5rem;
        }

        .legend-title {
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.5rem;
        }

        .legend-hint {
            font-weight: 400;
            color: var(--text-secondary);
            font-size: 0.65rem;
        }

        .legend-items {
            display: flex;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.7rem;
            color: var(--text-secondary);
        }

        .legend-node {
            width: 20px;
            height: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 4px;
            font-size: 0.65rem;
            font-weight: 600;
        }

        .legend-node.interrupt {
            background: #fef3c7;
            border: 1px solid #f59e0b;
            color: #d97706;
        }

        .legend-node.error {
            background: #fee2e2;
            border: 1px solid #ef4444;
            color: #dc2626;
        }

        .legend-node.parallel {
            background: #dbeafe;
            border: 1px solid #3b82f6;
            color: #1d4ed8;
        }

        .legend-node.subgraph {
            background: #f3e8ff;
            border: 1px solid #a855f7;
            color: #7c3aed;
        }

        /* Edge label styling in the graph */
        .edgeLabel {
            cursor: pointer !important;
        }

        .edgeLabel:hover {
            filter: brightness(1.1);
        }

        /* Empty State */
        .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 2rem;
            text-align: center;
            color: var(--text-muted);
        }

        .empty-state-icon {
            width: 48px;
            height: 48px;
            margin-bottom: 0.75rem;
            opacity: 0.4;
        }

        .empty-state p {
            font-size: 0.8rem;
        }

        /* Keyboard Shortcut Hints */
        .kbd {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 20px;
            height: 20px;
            padding: 0 0.3rem;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 3px;
            font-size: 0.65rem;
            font-family: inherit;
        }

        /* Modal */
        .modal-overlay {
            position: fixed;
            inset: 0;
            background: rgba(0, 0, 0, 0.6);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 2000;
        }

        .modal-overlay.open {
            display: flex;
        }

        .modal {
            background: var(--bg-secondary);
            border-radius: 8px;
            width: 90%;
            max-width: 500px;
            max-height: 80vh;
            overflow: hidden;
            box-shadow: var(--shadow);
        }

        .modal-header {
            padding: 1rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .modal-title {
            font-size: 1rem;
            font-weight: 600;
        }

        .modal-body {
            padding: 1rem;
            overflow-y: auto;
        }

        .modal-footer {
            padding: 1rem;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: flex-end;
            gap: 0.5rem;
        }

        /* Shortcuts List */
        .shortcuts-list {
            display: grid;
            grid-template-columns: auto 1fr;
            gap: 0.5rem 1rem;
            font-size: 0.8rem;
        }

        .shortcuts-list .kbd {
            justify-self: start;
        }

        /* Resizer */
        .resizer {
            width: 4px;
            background: transparent;
            cursor: col-resize;
            transition: background 0.15s;
        }

        .resizer:hover {
            background: var(--accent);
        }

        /* Responsive */
        @media (max-width: 1200px) {
            .sidebar { width: 200px; }
            .right-panel { width: 300px; }
        }

        @media (max-width: 1024px) {
            .right-panel {
                position: fixed;
                top: 48px;
                bottom: 0;
                right: 0;
                width: 360px;
                z-index: 100;
                transform: translateX(100%);
                transition: transform 0.25s ease;
                box-shadow: -4px 0 20px rgba(0,0,0,0.3);
            }
            .right-panel.open { transform: translateX(0); }
            #rightResizer { display: none; }
        }

        @media (max-width: 768px) {
            .sidebar {
                position: fixed;
                top: 48px;
                bottom: 0;
                left: 0;
                z-index: 100;
                transform: translateX(-100%);
                transition: transform 0.25s ease;
                box-shadow: 4px 0 20px rgba(0,0,0,0.3);
            }
            .sidebar.open { transform: translateX(0); }
            #leftResizer { display: none; }
        }
    </style>
</head>
<body>
    <header class="header">
        <div class="logo">
            <div class="logo-icon"></div>
            <span>LangGraph Studio</span>
        </div>
        <div class="header-actions">
            <div class="status-pill">
                <span class="status-dot" id="statusDot"></span>
                <span id="statusText">Connecting...</span>
            </div>
            <button class="icon-btn" onclick="toggleTheme()" title="Toggle theme (T)">
                <svg id="themeIcon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <circle cx="12" cy="12" r="5"/>
                    <path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>
                </svg>
            </button>
            <button class="icon-btn" onclick="showShortcuts()" title="Keyboard shortcuts (?)">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <rect x="2" y="6" width="20" height="12" rx="2"/>
                    <path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M8 14h8"/>
                </svg>
            </button>
        </div>
    </header>

    <div class="app-container">
        <!-- Left Sidebar -->
        <aside class="panel sidebar" id="sidebar">
            <div class="panel-header">
                <span class="panel-title">Workflows</span>
                <button class="collapse-btn" onclick="togglePanel('sidebar')">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M15 18l-6-6 6-6"/>
                    </svg>
                </button>
            </div>
            <div class="panel-content">
                <div class="workflow-list" id="workflowList"></div>

                <div class="thread-list" id="threadSection">
                    <div class="section-header">
                        <span class="section-title">Recent Runs</span>
                        <button class="btn btn-sm btn-outline" onclick="clearHistory()">Clear</button>
                    </div>
                    <div id="historyList"></div>
                </div>
            </div>
        </aside>

        <div class="resizer" id="leftResizer"></div>

        <!-- Main Content -->
        <main class="main-content">
            <div class="graph-container" id="graphContainer">
                <div class="graph-toolbar">
                    <span class="status-badge" id="graphStatus" style="display: none;"></span>
                    <button class="drawer-toggle drawer-toggle-right" onclick="togglePanel('rightPanel')" title="Toggle config panel">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M15 3h6v18h-6M9 3H3v18h6"/></svg>
                    </button>
                </div>
                <div class="graph-zoom-controls">
                    <button class="zoom-btn" onclick="zoomIn()" title="Zoom in (+)">+</button>
                    <button class="zoom-btn" onclick="zoomOut()" title="Zoom out (-)">−</button>
                    <button class="zoom-btn" onclick="resetZoom()" title="Reset zoom (0)">⊙</button>
                </div>
                <div class="graph-wrapper" id="graphWrapper">
                    <div class="empty-state" id="graphEmpty">
                        <svg class="empty-state-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                            <path d="M4 5a1 1 0 011-1h14a1 1 0 011 1v2a1 1 0 01-1 1H5a1 1 0 01-1-1V5zM4 13a1 1 0 011-1h6a1 1 0 011 1v6a1 1 0 01-1 1H5a1 1 0 01-1-1v-6zM16 13a1 1 0 011-1h2a1 1 0 011 1v6a1 1 0 01-1 1h-2a1 1 0 01-1-1v-6z"/>
                        </svg>
                        <p>Select a workflow to view its graph</p>
                    </div>
                    <div class="mermaid" id="mermaidDiagram" style="display: none;"></div>
                </div>
                <div class="routing-legend" id="routingLegend" style="display: none;">
                    <div class="legend-title">Routing Legend <span class="legend-hint">(click nodes/edges for details)</span></div>
                    <div class="legend-items">
                        <div class="legend-item">
                            <svg width="40" height="12"><line x1="0" y1="6" x2="40" y2="6" stroke="#22c55e" stroke-width="2"/></svg>
                            <span>Success path</span>
                        </div>
                        <div class="legend-item">
                            <svg width="40" height="12"><line x1="0" y1="6" x2="40" y2="6" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,2"/></svg>
                            <span>Alternate/Warning</span>
                        </div>
                        <div class="legend-item">
                            <svg width="40" height="12"><line x1="0" y1="6" x2="40" y2="6" stroke="#ef4444" stroke-width="2" stroke-dasharray="2,2"/></svg>
                            <span>Error path</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-node interrupt">⏸</div>
                            <span>Human Review</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-node error">!</div>
                            <span>Error Handler</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-node parallel">⚡</div>
                            <span>Parallel (Send API)</span>
                        </div>
                        <div class="legend-item">
                            <div class="legend-node subgraph">📦</div>
                            <span>Invokes Subgraph</span>
                        </div>
                    </div>
                </div>
                <div class="progress-bar" id="progressBar" style="display: none;">
                    <div class="progress-bar-fill" id="progressFill"></div>
                </div>
            </div>
        </main>

        <div class="resizer" id="rightResizer"></div>

        <!-- Right Panel -->
        <aside class="panel right-panel" id="rightPanel">
            <div class="panel-header">
                <span class="panel-title">Configuration</span>
                <button class="collapse-btn" onclick="togglePanel('rightPanel')">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M9 18l6-6-6-6"/>
                    </svg>
                </button>
            </div>
            <div class="tabs">
                <button class="tab active" data-tab="input" onclick="switchTab('input')">Input</button>
                <button class="tab" data-tab="output" onclick="switchTab('output')">Output</button>
                <button class="tab" data-tab="logs" onclick="switchTab('logs')">Logs</button>
            </div>
            <div class="panel-content">
                <!-- Input Tab -->
                <div class="tab-content active" id="inputTab">
                    <div id="inputForm">
                        <div class="empty-state">
                            <p>Select a workflow</p>
                        </div>
                    </div>
                </div>

                <!-- Output Tab -->
                <div class="tab-content" id="outputTab">
                    <div class="status-card" id="statusCard" style="display: none;">
                        <div class="status-card-header">
                            <div class="spinner" id="statusSpinner" style="display: none;"></div>
                            <span class="status-card-title" id="statusTitle">Ready</span>
                        </div>
                        <div class="status-card-meta" id="statusMeta"></div>
                    </div>

                    <div class="human-review" id="humanReview" style="display: none;">
                        <div class="human-review-header">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M16 21v-2a4 4 0 00-4-4H5a4 4 0 00-4 4v2"/>
                                <circle cx="8.5" cy="7" r="4"/>
                                <line x1="20" y1="8" x2="20" y2="14"/>
                                <line x1="23" y1="11" x2="17" y2="11"/>
                            </svg>
                            Human Review Required
                        </div>
                        <p style="font-size: 0.75rem; color: var(--text-secondary); margin-bottom: 0.5rem;">Review the output and approve or reject to continue.</p>
                        <textarea id="humanFeedback" placeholder="Optional feedback..."></textarea>
                        <div class="btn-group">
                            <button class="btn btn-success btn-sm" onclick="submitHumanInput('approve')">Approve</button>
                            <button class="btn btn-danger btn-sm" onclick="submitHumanInput('reject')">Reject</button>
                        </div>
                    </div>

                    <div class="output-header">
                        <span class="section-title">Result</span>
                        <div class="output-actions">
                            <button class="btn btn-sm btn-outline" onclick="copyOutput()" title="Copy (C)">Copy</button>
                            <button class="btn btn-sm btn-outline" onclick="exportOutput()" title="Export (E)">Export</button>
                        </div>
                    </div>
                    <div class="output-box" id="outputBox"></div>
                </div>

                <!-- Logs Tab -->
                <div class="tab-content" id="logsTab">
                    <div class="output-box" id="logsBox"></div>
                </div>
            </div>
        </aside>
    </div>

    <!-- Shortcuts Modal -->
    <div class="modal-overlay" id="shortcutsModal">
        <div class="modal">
            <div class="modal-header">
                <span class="modal-title">Keyboard Shortcuts</span>
                <button class="icon-btn" onclick="closeShortcuts()">×</button>
            </div>
            <div class="modal-body">
                <div class="shortcuts-list">
                    <span class="kbd">R</span><span>Run workflow</span>
                    <span class="kbd">1-3</span><span>Select workflow</span>
                    <span class="kbd">T</span><span>Toggle theme</span>
                    <span class="kbd">+/-</span><span>Zoom in/out</span>
                    <span class="kbd">0</span><span>Reset zoom</span>
                    <span class="kbd">C</span><span>Copy output</span>
                    <span class="kbd">E</span><span>Export output</span>
                    <span class="kbd">[/]</span><span>Toggle panels</span>
                    <span class="kbd">?</span><span>Show shortcuts</span>
                    <span class="kbd">Esc</span><span>Close modal</span>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Initialize Mermaid
        mermaid.initialize({
            startOnLoad: false,
            theme: 'dark',
            themeVariables: {
                primaryColor: '#0f3460',
                primaryTextColor: '#f0f0f0',
                primaryBorderColor: '#2a2a4a',
                lineColor: '#6b7280',
                secondaryColor: '#1a1a2e',
                tertiaryColor: '#0f0f17',
                background: '#0f0f17',
                mainBkg: '#0f3460',
                nodeBorder: '#2a2a4a'
            },
            flowchart: { useMaxWidth: false, htmlLabels: true, curve: 'basis' }
        });

        // State
        let graphs = {};
        let selectedGraph = null;
        let currentRun = null;
        let runHistory = [];
        let executionLogs = [];
        let currentState = null;
        let panzoomInstance = null;
        let completedNodes = new Set();
        let searchDebounceTimer = null;

        // Utility: Convert snake_case to Title Case
        function formatLabel(key) {
            return key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
        }

        // Search input handler with debounce
        async function handleSearchInput(input) {
            const query = input.value.trim();
            const resultsDiv = document.getElementById(input.id + '_results');
            const searchType = input.dataset.searchType || 'code';

            if (query.length < 2) {
                resultsDiv.innerHTML = '';
                resultsDiv.classList.remove('open');
                return;
            }

            // Debounce
            clearTimeout(searchDebounceTimer);
            searchDebounceTimer = setTimeout(async () => {
                resultsDiv.innerHTML = '<div class="search-loading">Searching...</div>';
                resultsDiv.classList.add('open');

                try {
                    // In a real implementation, this would call the MCP search API
                    // For now, show mock results based on query
                    const mockResults = getMockSearchResults(query, searchType);

                    if (mockResults.length === 0) {
                        resultsDiv.innerHTML = '<div class="search-empty">No results found</div>';
                    } else {
                        resultsDiv.innerHTML = mockResults.map(r => `
                            <div class="search-result-item" onclick="selectSearchResult('${input.id}', '${r.value}', '${r.label}')">
                                <div class="search-result-icon">${r.icon}</div>
                                <div class="search-result-content">
                                    <div class="search-result-label">${highlightMatch(r.label, query)}</div>
                                    <div class="search-result-meta">${r.meta}</div>
                                </div>
                            </div>
                        `).join('');
                    }
                } catch (e) {
                    resultsDiv.innerHTML = '<div class="search-error">Search failed</div>';
                }
            }, 300);
        }

        function getMockSearchResults(query, searchType) {
            // Mock data - in production, this would call the actual search API
            const codeItems = [
                {value: 'UserService.createUser', label: 'UserService.createUser', icon: 'ƒ', meta: 'src/services/user.ts • Function'},
                {value: 'UserService.updateUser', label: 'UserService.updateUser', icon: 'ƒ', meta: 'src/services/user.ts • Function'},
                {value: 'AuthService.login', label: 'AuthService.login', icon: 'ƒ', meta: 'src/services/auth.ts • Function'},
                {value: 'AuthService.validateToken', label: 'AuthService.validateToken', icon: 'ƒ', meta: 'src/services/auth.ts • Function'},
                {value: 'DatabasePool', label: 'DatabasePool', icon: '◇', meta: 'src/db/pool.ts • Class'},
                {value: 'UserController', label: 'UserController', icon: '◇', meta: 'src/controllers/user.ts • Class'},
                {value: 'OrderRepository', label: 'OrderRepository', icon: '◇', meta: 'src/repositories/order.ts • Class'},
            ];

            const apiItems = [
                {value: 'POST /api/users', label: 'POST /api/users', icon: '→', meta: 'UserController.create • Creates a new user'},
                {value: 'GET /api/users/:id', label: 'GET /api/users/:id', icon: '→', meta: 'UserController.getById • Get user by ID'},
                {value: 'PUT /api/users/:id', label: 'PUT /api/users/:id', icon: '→', meta: 'UserController.update • Update user'},
                {value: 'DELETE /api/users/:id', label: 'DELETE /api/users/:id', icon: '→', meta: 'UserController.delete • Delete user'},
                {value: 'POST /api/auth/login', label: 'POST /api/auth/login', icon: '→', meta: 'AuthController.login • User login'},
                {value: 'GET /api/orders', label: 'GET /api/orders', icon: '→', meta: 'OrderController.list • List orders'},
                {value: 'GET /api/orders/:id', label: 'GET /api/orders/:id', icon: '→', meta: 'OrderController.getById • Get order details'},
            ];

            const items = searchType === 'api' ? apiItems : codeItems;
            const q = query.toLowerCase();
            return items.filter(item =>
                item.label.toLowerCase().includes(q) ||
                item.meta.toLowerCase().includes(q)
            ).slice(0, 5);
        }

        function highlightMatch(text, query) {
            const regex = new RegExp(`(${query})`, 'gi');
            return text.replace(regex, '<strong>$1</strong>');
        }

        function selectSearchResult(inputId, value, label) {
            const input = document.getElementById(inputId);
            input.value = value;
            const resultsDiv = document.getElementById(inputId + '_results');
            resultsDiv.classList.remove('open');
            resultsDiv.innerHTML = '';
        }

        // Close search results when clicking outside
        document.addEventListener('click', (e) => {
            if (!e.target.closest('.search-input-wrapper')) {
                document.querySelectorAll('.search-results').forEach(el => {
                    el.classList.remove('open');
                });
            }
        });

        // Theme
        function toggleTheme() {
            const html = document.documentElement;
            const current = html.getAttribute('data-theme');
            const next = current === 'dark' ? 'light' : 'dark';
            html.setAttribute('data-theme', next);
            localStorage.setItem('theme', next);
            updateMermaidTheme(next);
        }

        function updateMermaidTheme(theme) {
            mermaid.initialize({
                startOnLoad: false,
                theme: theme === 'dark' ? 'dark' : 'default',
                themeVariables: theme === 'dark' ? {
                    primaryColor: '#0f3460',
                    primaryTextColor: '#f0f0f0',
                    primaryBorderColor: '#2a2a4a',
                    lineColor: '#6b7280',
                    background: '#0f0f17',
                } : {
                    primaryColor: '#e2e8f0',
                    primaryTextColor: '#1e293b',
                    primaryBorderColor: '#cbd5e1',
                    lineColor: '#64748b',
                    background: '#f8fafc',
                },
                flowchart: { useMaxWidth: false, htmlLabels: true, curve: 'basis' }
            });
            if (selectedGraph) renderGraph();
        }

        // Panel Controls
        function togglePanel(id) {
            const el = document.getElementById(id);
            // At narrow viewports, panels are drawers - toggle 'open' class
            const isDrawer = window.getComputedStyle(el).position === 'fixed';
            if (isDrawer) {
                el.classList.toggle('open');
            } else {
                el.classList.toggle('collapsed');
            }
        }

        // Zoom Controls
        function initPanzoom() {
            const element = document.getElementById('mermaidDiagram');
            if (panzoomInstance) panzoomInstance.dispose();
            panzoomInstance = panzoom(element, {
                maxZoom: 3,
                minZoom: 0.3,
                initialZoom: 1,
                bounds: true,
                boundsPadding: 0.1
            });
        }

        function zoomIn() {
            if (panzoomInstance) panzoomInstance.zoomIn();
        }

        function zoomOut() {
            if (panzoomInstance) panzoomInstance.zoomOut();
        }

        function resetZoom() {
            if (panzoomInstance) {
                panzoomInstance.moveTo(0, 0);
                panzoomInstance.zoomAbs(0, 0, 1);
            }
        }

        // Tab Controls
        function switchTab(tabId) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelector(`.tab[data-tab="${tabId}"]`).classList.add('active');
            document.getElementById(tabId + 'Tab').classList.add('active');
        }

        // API Calls
        async function checkHealth() {
            try {
                const res = await fetch('/api/health');
                const data = await res.json();
                const dot = document.getElementById('statusDot');
                const text = document.getElementById('statusText');
                if (data.status === 'healthy') {
                    dot.classList.remove('error');
                    text.textContent = 'Connected';
                } else {
                    dot.classList.add('error');
                    text.textContent = 'Disconnected';
                }
            } catch (e) {
                document.getElementById('statusDot').classList.add('error');
                document.getElementById('statusText').textContent = 'Disconnected';
            }
        }

        async function loadGraphs() {
            try {
                const res = await fetch('/api/graphs');
                graphs = await res.json();
                renderWorkflowList();
            } catch (e) {
                console.error('Failed to load graphs:', e);
            }
        }

        async function loadHistory() {
            try {
                const res = await fetch('/api/history');
                runHistory = await res.json();
                renderHistory();
            } catch (e) {
                console.error('Failed to load history:', e);
            }
        }

        // Render Functions
        function renderWorkflowList() {
            const list = document.getElementById('workflowList');
            list.innerHTML = Object.entries(graphs).map(([id, g], i) => {
                let badge = '';
                if (g.is_hierarchical) {
                    badge = '<span class="workflow-badge hierarchical">⚡ Hierarchical</span>';
                } else if (g.is_subgraph) {
                    badge = `<span class="workflow-badge subgraph">📦 Subgraph</span>`;
                }
                return `
                    <div class="workflow-item ${selectedGraph === id ? 'selected' : ''}" onclick="selectWorkflow('${id}')" data-index="${i + 1}">
                        <div class="workflow-item-header">
                            <h3>${g.name}</h3>
                            ${badge}
                        </div>
                        <p>${g.description}</p>
                        ${g.parent_graph ? `<span class="workflow-parent">↑ ${g.parent_graph}</span>` : ''}
                    </div>
                `;
            }).join('');
        }

        function renderHistory() {
            const list = document.getElementById('historyList');
            if (runHistory.length === 0) {
                list.innerHTML = '<p style="font-size: 0.7rem; color: var(--text-muted);">No runs yet</p>';
                return;
            }
            list.innerHTML = runHistory.slice().reverse().slice(0, 15).map(r => `
                <div class="thread-item" onclick="loadRun('${r.thread_id}', '${r.run_id}')">
                    <span class="status-badge ${r.status}">${r.status}</span>
                    <span style="flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${r.graph_name}</span>
                </div>
            `).join('');
        }

        function selectWorkflow(id) {
            selectedGraph = id;
            currentRun = null;
            executionLogs = [];
            completedNodes.clear();
            renderWorkflowList();
            renderGraph();
            renderInputForm();
            document.getElementById('statusCard').style.display = 'none';
            document.getElementById('humanReview').style.display = 'none';
            document.getElementById('outputBox').innerHTML = '';
            document.getElementById('logsBox').innerHTML = '';
        }

        async function renderGraph() {
            const container = document.getElementById('graphWrapper');
            const empty = document.getElementById('graphEmpty');
            const diagram = document.getElementById('mermaidDiagram');
            const legend = document.getElementById('routingLegend');

            if (!selectedGraph) {
                empty.style.display = 'flex';
                diagram.style.display = 'none';
                legend.style.display = 'none';
                return;
            }

            empty.style.display = 'none';
            diagram.style.display = 'block';

            const graph = graphs[selectedGraph];
            const mermaidDef = generateMermaid(graph);
            diagram.innerHTML = mermaidDef;

            // Show legend if graph has conditional edges
            const hasConditionalEdges = graph.edges.some(e => e.condition || e.type);
            legend.style.display = hasConditionalEdges ? 'block' : 'none';

            try {
                await mermaid.run({ nodes: [diagram] });
                initPanzoom();
                setupNodeClicks(graph);
            } catch (e) {
                console.error('Mermaid render error:', e);
            }
        }

        function generateMermaid(graph) {
            let def = 'flowchart TD\\n';
            def += '    __start__((Start))\\n';
            def += '    __end__((End))\\n';

            // Add nodes with shape based on type
            graph.nodes.forEach(n => {
                if (n.interrupt) {
                    // Human review nodes get trapezoid shape
                    def += `    ${n.id}[/"${n.label}"\\\\]\\n`;
                } else if (n.is_parallel && n.invokes_subgraph) {
                    // Parallel subgraph nodes get stadium shape with icon
                    def += `    ${n.id}(["⚡ ${n.label}"])\\n`;
                } else if (n.invokes_subgraph) {
                    // Subgraph-invoking nodes get subroutine shape
                    def += `    ${n.id}[["${n.label}"]]\\n`;
                } else if (n.is_parallel) {
                    // Parallel nodes get stadium shape
                    def += `    ${n.id}(["${n.label}"])\\n`;
                } else {
                    def += `    ${n.id}["${n.label}"]\\n`;
                }
            });

            // Add edges with conditional styling
            graph.edges.forEach((e, idx) => {
                const label = e.label ? `|"${e.label}"|` : '';
                const edgeType = e.type || 'default';

                // Use different arrow styles based on edge type
                let arrow = '-->';
                if (edgeType === 'error') {
                    arrow = '-.->';  // Dotted for error paths
                } else if (edgeType === 'warning') {
                    arrow = '-.->'; // Dashed for warning/alternate paths
                }

                def += `    ${e.from} ${arrow}${label} ${e.to}\\n`;
            });

            // Add styling for different node types
            def += '\\n';
            def += '    classDef errorNode fill:#fee2e2,stroke:#ef4444,color:#dc2626\\n';
            def += '    classDef interruptNode fill:#fef3c7,stroke:#f59e0b,color:#d97706\\n';
            def += '    classDef parallelNode fill:#dbeafe,stroke:#3b82f6,color:#1d4ed8\\n';
            def += '    classDef subgraphNode fill:#f3e8ff,stroke:#a855f7,color:#7c3aed\\n';

            // Apply classes to nodes
            graph.nodes.forEach(n => {
                if (n.id === 'handle_error' || n.id === 'handle_blocked' || n.id === 'handle_failure') {
                    def += `    class ${n.id} errorNode\\n`;
                } else if (n.interrupt) {
                    def += `    class ${n.id} interruptNode\\n`;
                } else if (n.is_parallel && n.invokes_subgraph) {
                    def += `    class ${n.id} subgraphNode\\n`;
                } else if (n.invokes_subgraph) {
                    def += `    class ${n.id} subgraphNode\\n`;
                } else if (n.is_parallel) {
                    def += `    class ${n.id} parallelNode\\n`;
                }
            });

            return def;
        }

        function setupNodeClicks(graph) {
            // Wait a bit for Mermaid to fully render
            setTimeout(() => {
                const svg = document.querySelector('.mermaid svg');
                if (!svg) return;

                // Mermaid creates nodes with class="node" and IDs like "flowchart-nodeid-0"
                const nodeGroups = svg.querySelectorAll('.node');
                nodeGroups.forEach(nodeEl => {
                    const nodeId = nodeEl.id || '';
                    // Find which node this element corresponds to by checking if the ID contains the node id
                    const node = graph.nodes.find(n => nodeId.includes(n.id));
                    if (node) {
                        nodeEl.style.cursor = 'pointer';
                        // Use mouseup instead of click to work better with panzoom
                        nodeEl.addEventListener('mouseup', (e) => {
                            // Only trigger if it wasn't a drag (small movement tolerance)
                            if (e.button === 0) {
                                showNodeDetails(node);
                            }
                        });
                    }
                });

                // Setup edge/path clicks
                setupEdgeClicks(graph, svg);
            }, 200);
        }

        function setupEdgeClicks(graph, svg) {
            // Mermaid creates edges with class="flowchart-link" or paths within edgePaths group
            const edgePaths = svg.querySelectorAll('.flowchart-link, .edgePath path');
            const edgeLabels = svg.querySelectorAll('.edgeLabel');

            // Create a map of edge labels for easier lookup
            const edgeLabelMap = new Map();
            edgeLabels.forEach(label => {
                const text = label.textContent.trim().replace(/"/g, '');
                if (text) {
                    edgeLabelMap.set(label, text);
                }
            });

            // Make edge labels clickable
            edgeLabels.forEach(labelEl => {
                const labelText = labelEl.textContent.trim().replace(/"/g, '');
                const edge = graph.edges.find(e => e.label === labelText);
                if (edge) {
                    labelEl.style.cursor = 'pointer';
                    labelEl.addEventListener('mouseup', (e) => {
                        if (e.button === 0) {
                            showEdgeDetails(edge);
                        }
                    });
                }
            });
        }

        function showEdgeDetails(edge) {
            const existing = document.querySelector('.edge-details');
            if (existing) existing.remove();

            const typeColors = {
                'success': { bg: '#dcfce7', border: '#22c55e', text: '#166534' },
                'error': { bg: '#fee2e2', border: '#ef4444', text: '#dc2626' },
                'warning': { bg: '#fef3c7', border: '#f59e0b', text: '#d97706' },
                'default': { bg: '#f3f4f6', border: '#6b7280', text: '#374151' }
            };
            const colors = typeColors[edge.type] || typeColors.default;

            const details = document.createElement('div');
            details.className = 'edge-details';
            details.style.cssText = `
                background: ${colors.bg};
                border: 2px solid ${colors.border};
                border-radius: 8px;
                padding: 1rem;
                margin-top: 1rem;
                position: relative;
            `;
            details.innerHTML = `
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <span style="font-weight: 600; color: ${colors.text};">
                        ${edge.from} → ${edge.to}
                    </span>
                    <button class="icon-btn" onclick="this.parentElement.parentElement.remove()">×</button>
                </div>
                <div style="display: flex; gap: 0.5rem; margin-bottom: 0.75rem;">
                    <span class="edge-type-badge" style="
                        background: ${colors.border};
                        color: white;
                        padding: 0.125rem 0.5rem;
                        border-radius: 9999px;
                        font-size: 0.75rem;
                        font-weight: 500;
                    ">${edge.type || 'default'}</span>
                    ${edge.label ? `<span style="
                        background: white;
                        color: ${colors.text};
                        padding: 0.125rem 0.5rem;
                        border-radius: 9999px;
                        font-size: 0.75rem;
                        border: 1px solid ${colors.border};
                    ">${edge.label}</span>` : ''}
                </div>
                <div style="font-size: 0.875rem; color: ${colors.text};">
                    <strong>Condition:</strong>
                    <p style="margin: 0.25rem 0 0 0;">${edge.condition || 'No condition specified'}</p>
                </div>
            `;
            document.getElementById('inputTab').appendChild(details);
        }

        function showNodeDetails(node) {
            const existing = document.querySelector('.node-details');
            if (existing) existing.remove();

            // Check if we have execution output for this node
            const nodeOutput = currentState?.values?.[node.id] || null;
            const nodeStatus = completedNodes.has(node.id) ? 'completed' :
                              (currentState?.values?.current_step === node.id ? 'running' : 'pending');

            let toolsHtml = '';
            if (node.tools && node.tools.length > 0) {
                toolsHtml = `
                    <div class="node-section">
                        <div class="node-section-title">MCP Tools</div>
                        <div class="node-tools">${node.tools.map(t => `<span class="tool-tag">${t}</span>`).join('')}</div>
                    </div>
                `;
            }

            let outputsHtml = '';
            if (node.outputs && node.outputs.length > 0) {
                outputsHtml = `
                    <div class="node-section">
                        <div class="node-section-title">Outputs</div>
                        <div class="node-outputs">${node.outputs.map(o => `<span class="output-tag">${o}</span>`).join('')}</div>
                    </div>
                `;
            }

            let executionHtml = '';
            if (nodeOutput) {
                executionHtml = `
                    <div class="node-section">
                        <div class="node-section-title">Execution Result</div>
                        <div class="node-execution-output">${syntaxHighlight(JSON.stringify(nodeOutput, null, 2))}</div>
                    </div>
                `;
            }

            // Function/module info
            let functionHtml = '';
            if (node.function) {
                functionHtml = `
                    <div class="node-function">
                        <code class="function-name">${node.function}</code>
                        ${node.module ? `<span class="function-module">${node.module}</span>` : ''}
                    </div>
                `;
            }

            // Get outgoing edges for this node
            const graph = graphs[selectedGraph];
            const outgoingEdges = graph?.edges?.filter(e => e.from === node.id) || [];

            let routingHtml = '';
            if (outgoingEdges.length > 0) {
                const typeColors = {
                    'success': '#22c55e',
                    'error': '#ef4444',
                    'warning': '#f59e0b',
                    'default': '#6b7280'
                };
                routingHtml = `
                    <div class="node-section">
                        <div class="node-section-title">Conditional Routing</div>
                        <div class="node-routing">
                            ${outgoingEdges.map(e => `
                                <div class="routing-edge" style="border-left: 3px solid ${typeColors[e.type] || typeColors.default}; padding-left: 0.5rem; margin-bottom: 0.5rem;">
                                    <div style="font-weight: 500; font-size: 0.7rem;">
                                        → ${e.to}${e.label ? ` <span style="color: ${typeColors[e.type] || typeColors.default};">(${e.label})</span>` : ''}
                                    </div>
                                    ${e.condition ? `<div style="font-size: 0.65rem; color: var(--text-secondary);">${e.condition}</div>` : ''}
                                </div>
                            `).join('')}
                        </div>
                    </div>
                `;
            }

            // Subgraph and parallel execution info
            let subgraphHtml = '';
            if (node.invokes_subgraph || node.is_parallel) {
                let badges = [];
                if (node.is_parallel) {
                    badges.push('<span class="parallel-badge">⚡ Parallel (Send API)</span>');
                }
                if (node.invokes_subgraph) {
                    badges.push(`<span class="subgraph-badge" onclick="selectWorkflow('${node.invokes_subgraph}')" style="cursor: pointer;">📦 Invokes: ${node.invokes_subgraph}</span>`);
                }
                subgraphHtml = `
                    <div class="node-section">
                        <div class="node-section-title">Execution Type</div>
                        <div class="node-badges">${badges.join('')}</div>
                    </div>
                `;
            }

            const details = document.createElement('div');
            details.className = 'node-details';
            details.innerHTML = `
                <div class="node-details-header">
                    <span class="node-details-title">${node.label}</span>
                    <span class="status-badge ${nodeStatus}">${nodeStatus}</span>
                    <button class="icon-btn" onclick="this.parentElement.parentElement.remove()">×</button>
                </div>
                ${functionHtml}
                <p class="node-details-description">${node.description}</p>
                ${node.details ? `<p class="node-details-full">${node.details}</p>` : ''}
                ${subgraphHtml}
                ${toolsHtml}
                ${outputsHtml}
                ${routingHtml}
                ${node.interrupt ? '<div class="node-interrupt-badge">⏸ Human Review Required</div>' : ''}
                ${executionHtml}
            `;
            document.getElementById('inputTab').appendChild(details);
        }

        function renderInputForm() {
            const form = document.getElementById('inputForm');
            if (!selectedGraph) {
                form.innerHTML = '<div class="empty-state"><p>Select a workflow</p></div>';
                return;
            }

            const graph = graphs[selectedGraph];
            const schema = graph.input_schema;
            const presets = graph.presets || [];

            let html = '';

            // Presets dropdown
            if (presets.length > 0) {
                html += `
                    <div class="presets-dropdown" style="margin-bottom: 0.75rem;">
                        <button class="presets-btn" onclick="togglePresets()">
                            <span>Load preset...</span>
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M6 9l6 6 6-6"/>
                            </svg>
                        </button>
                        <div class="presets-menu" id="presetsMenu">
                            ${presets.map((p, i) => `
                                <div class="preset-item" onclick="applyPreset(${i})">${p.name}</div>
                            `).join('')}
                        </div>
                    </div>
                `;
            }

            // Form fields
            Object.entries(schema).forEach(([key, config]) => {
                const required = config.required ? '<span class="required">*</span>' : '';
                const placeholder = config.placeholder || config.description;
                const fieldType = config.type || 'string';

                let fieldHtml = '';

                if (fieldType === 'search') {
                    fieldHtml = `
                        <div class="search-input-wrapper">
                            <input type="text" class="form-input search-input" id="${key}"
                                   placeholder="${placeholder}"
                                   data-search-type="${config.search_type || 'code'}"
                                   autocomplete="off"
                                   oninput="handleSearchInput(this)"
                                   ${config.required ? 'required' : ''}>
                            <div class="search-results" id="${key}_results"></div>
                        </div>
                    `;
                } else if (fieldType === 'select') {
                    const options = config.options || [];
                    fieldHtml = `
                        <select class="form-select" id="${key}" ${config.required ? 'required' : ''}>
                            <option value="">Select...</option>
                            ${options.map(opt => `<option value="${opt.value}">${opt.label}</option>`).join('')}
                        </select>
                    `;
                } else if (fieldType === 'textarea') {
                    fieldHtml = `
                        <textarea class="form-textarea" id="${key}"
                                  placeholder="${placeholder}"
                                  rows="3"
                                  ${config.required ? 'required' : ''}></textarea>
                    `;
                } else if (fieldType === 'checkbox') {
                    const checked = config.default ? 'checked' : '';
                    fieldHtml = `
                        <label class="checkbox-wrapper">
                            <input type="checkbox" id="${key}" ${checked}>
                            <span class="checkbox-label">${config.description}</span>
                        </label>
                    `;
                } else {
                    fieldHtml = `
                        <input type="text" class="form-input" id="${key}"
                               placeholder="${placeholder}"
                               ${config.required ? 'required' : ''}>
                    `;
                }

                // Don't show separate description for checkbox (it's inline)
                const hint = fieldType !== 'checkbox' ? `<div class="form-hint">${config.description}</div>` : '';

                html += `
                    <div class="form-group">
                        <label class="form-label" for="${key}">${formatLabel(key)} ${required}</label>
                        ${fieldHtml}
                        ${hint}
                    </div>
                `;
            });

            html += `
                <button class="btn btn-full" id="runBtn" onclick="runWorkflow()">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polygon points="5 3 19 12 5 21 5 3"/>
                    </svg>
                    Run Workflow
                </button>
                <div style="text-align: center; margin-top: 0.5rem;">
                    <span class="kbd">R</span>
                </div>
            `;

            form.innerHTML = html;
        }

        function togglePresets() {
            document.getElementById('presetsMenu').classList.toggle('open');
        }

        function applyPreset(index) {
            const graph = graphs[selectedGraph];
            const preset = graph.presets[index];
            Object.entries(preset.values).forEach(([key, value]) => {
                const input = document.getElementById(key);
                if (input) input.value = value;
            });
            document.getElementById('presetsMenu').classList.remove('open');
        }

        // Run Workflow
        async function runWorkflow() {
            if (!selectedGraph) return;
            if (!validateForm()) return;

            const graph = graphs[selectedGraph];
            const inputData = {};
            Object.keys(graph.input_schema).forEach(key => {
                const value = document.getElementById(key).value.trim();
                if (value) inputData[key] = value;
            });

            const runBtn = document.getElementById('runBtn');
            const statusCard = document.getElementById('statusCard');
            const statusTitle = document.getElementById('statusTitle');
            const statusSpinner = document.getElementById('statusSpinner');
            const progressBar = document.getElementById('progressBar');
            const graphStatus = document.getElementById('graphStatus');

            runBtn.disabled = true;
            statusCard.style.display = 'block';
            statusCard.className = 'status-card running';
            statusTitle.textContent = 'Starting...';
            statusSpinner.style.display = 'block';
            progressBar.style.display = 'block';
            document.getElementById('progressFill').style.width = '5%';
            graphStatus.style.display = 'inline-block';
            graphStatus.className = 'status-badge running';
            graphStatus.textContent = 'Running';

            executionLogs = [];
            completedNodes.clear();
            addLog('system', 'Starting workflow...');
            switchTab('output');

            try {
                const res = await fetch('/api/runs', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ graph_id: selectedGraph, input_data: inputData })
                });
                const run = await res.json();
                currentRun = run;

                addLog('system', `Run started: ${run.run_id}`);
                statusTitle.textContent = 'Running...';

                pollStatus(run.thread_id, run.run_id);
                loadHistory();
            } catch (e) {
                statusCard.className = 'status-card error';
                statusTitle.textContent = 'Error: ' + e.message;
                statusSpinner.style.display = 'none';
                graphStatus.className = 'status-badge error';
                graphStatus.textContent = 'Error';
                runBtn.disabled = false;
            }
        }

        function validateForm() {
            const graph = graphs[selectedGraph];
            let valid = true;
            Object.entries(graph.input_schema).forEach(([key, config]) => {
                const input = document.getElementById(key);
                const existing = input.parentElement.querySelector('.form-error');
                if (existing) existing.remove();
                input.classList.remove('error');

                if (config.required && !input.value.trim()) {
                    valid = false;
                    input.classList.add('error');
                    const err = document.createElement('div');
                    err.className = 'form-error';
                    err.textContent = 'Required';
                    input.parentElement.appendChild(err);
                }
            });
            return valid;
        }

        function addLog(type, message) {
            const time = new Date().toLocaleTimeString();
            executionLogs.push({ type, message, time });
            renderLogs();
        }

        function renderLogs() {
            const box = document.getElementById('logsBox');
            box.innerHTML = executionLogs.map(l => `
                <div class="log-entry">
                    <span class="log-time">${l.time}</span>
                    <span class="log-node">[${l.type}]</span> ${l.message}
                </div>
            `).join('');
            box.scrollTop = box.scrollHeight;
        }

        async function pollStatus(threadId, runId) {
            const statusCard = document.getElementById('statusCard');
            const statusTitle = document.getElementById('statusTitle');
            const statusSpinner = document.getElementById('statusSpinner');
            const humanReview = document.getElementById('humanReview');
            const runBtn = document.getElementById('runBtn');
            const progressFill = document.getElementById('progressFill');
            const graphStatus = document.getElementById('graphStatus');

            try {
                const statusRes = await fetch(`/api/threads/${threadId}/runs/${runId}`);
                const status = await statusRes.json();

                const stateRes = await fetch(`/api/threads/${threadId}/state`);
                currentState = await stateRes.json();

                // Update progress
                const graph = graphs[selectedGraph];
                const totalNodes = graph.nodes.length;
                if (currentState?.values?.current_step) {
                    const currentNode = currentState.values.current_step;
                    highlightNode(currentNode, 'active');
                    addLog(currentNode, 'Executing...');

                    const nodeIndex = graph.nodes.findIndex(n => n.id === currentNode);
                    const progress = Math.min(95, ((nodeIndex + 1) / totalNodes) * 100);
                    progressFill.style.width = progress + '%';
                }

                if (status.status === 'success') {
                    statusCard.className = 'status-card success';
                    statusTitle.textContent = 'Completed successfully';
                    statusSpinner.style.display = 'none';
                    graphStatus.className = 'status-badge success';
                    graphStatus.textContent = 'Complete';
                    progressFill.style.width = '100%';
                    addLog('system', 'Workflow completed');
                    highlightNode(null);
                    renderOutput(currentState.values);
                    runBtn.disabled = false;
                    loadHistory();
                } else if (status.status === 'error') {
                    statusCard.className = 'status-card error';
                    statusTitle.textContent = 'Error: ' + (status.error || 'Unknown');
                    statusSpinner.style.display = 'none';
                    graphStatus.className = 'status-badge error';
                    graphStatus.textContent = 'Error';
                    addLog('error', status.error || 'Unknown error');
                    renderOutput(status);
                    runBtn.disabled = false;
                    loadHistory();
                } else if (status.status === 'interrupted') {
                    statusCard.className = 'status-card interrupted';
                    statusTitle.textContent = 'Waiting for review...';
                    statusSpinner.style.display = 'none';
                    graphStatus.className = 'status-badge interrupted';
                    graphStatus.textContent = 'Review';
                    humanReview.style.display = 'block';
                    addLog('human_review', 'Awaiting human decision');
                    renderOutput(currentState.values);
                } else {
                    setTimeout(() => pollStatus(threadId, runId), 800);
                }
            } catch (e) {
                statusCard.className = 'status-card error';
                statusTitle.textContent = 'Error: ' + e.message;
                statusSpinner.style.display = 'none';
                runBtn.disabled = false;
            }
        }

        function highlightNode(nodeId, state = 'active') {
            document.querySelectorAll('.node-active, .node-completed, .node-error').forEach(el => {
                el.classList.remove('node-active', 'node-completed', 'node-error');
            });

            if (!nodeId) return;

            // Mark previous nodes as completed
            const graph = graphs[selectedGraph];
            const nodeIndex = graph.nodes.findIndex(n => n.id === nodeId);
            graph.nodes.slice(0, nodeIndex).forEach(n => {
                const el = document.querySelector(`[id*="${n.id}"]`);
                if (el) {
                    const parent = el.closest('.node') || el.parentElement;
                    if (parent) parent.classList.add('node-completed');
                }
            });

            // Highlight current node
            const el = document.querySelector(`[id*="${nodeId}"]`);
            if (el) {
                const parent = el.closest('.node') || el.parentElement;
                if (parent) parent.classList.add(`node-${state}`);
            }
        }

        function renderOutput(data) {
            const box = document.getElementById('outputBox');
            box.innerHTML = syntaxHighlight(JSON.stringify(data, null, 2));
        }

        function syntaxHighlight(json) {
            return json
                .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
                .replace(/("(\\u[a-zA-Z0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?)/g, match => {
                    let cls = 'json-string';
                    if (/:$/.test(match)) {
                        cls = 'json-key';
                        match = match.slice(0, -1) + '<span class="json-bracket">:</span>';
                    }
                    return `<span class="${cls}">${match}</span>`;
                })
                .replace(/\\b(true|false)\\b/g, '<span class="json-boolean">$1</span>')
                .replace(/\\bnull\\b/g, '<span class="json-null">null</span>')
                .replace(/\\b(\\d+\\.?\\d*)\\b/g, '<span class="json-number">$1</span>')
                .replace(/([{}\\[\\]])/g, '<span class="json-bracket">$1</span>');
        }

        async function submitHumanInput(action) {
            if (!currentRun) return;

            const feedback = document.getElementById('humanFeedback').value;
            const humanReview = document.getElementById('humanReview');
            const statusCard = document.getElementById('statusCard');
            const statusTitle = document.getElementById('statusTitle');
            const statusSpinner = document.getElementById('statusSpinner');

            humanReview.style.display = 'none';
            statusCard.className = 'status-card running';
            statusTitle.textContent = 'Resuming...';
            statusSpinner.style.display = 'block';

            addLog('human_review', `Decision: ${action}${feedback ? ' - ' + feedback : ''}`);

            try {
                const res = await fetch(`/api/threads/${currentRun.thread_id}/runs/${currentRun.run_id}/resume`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ action, feedback })
                });
                const result = await res.json();
                currentRun.run_id = result.run_id;
                pollStatus(currentRun.thread_id, result.run_id);
            } catch (e) {
                statusCard.className = 'status-card error';
                statusTitle.textContent = 'Error: ' + e.message;
                statusSpinner.style.display = 'none';
            }
        }

        async function loadRun(threadId, runId) {
            currentRun = { thread_id: threadId, run_id: runId };
            switchTab('output');

            try {
                const stateRes = await fetch(`/api/threads/${threadId}/state`);
                currentState = await stateRes.json();

                const statusRes = await fetch(`/api/threads/${threadId}/runs/${runId}`);
                const status = await statusRes.json();

                const statusCard = document.getElementById('statusCard');
                const statusTitle = document.getElementById('statusTitle');
                statusCard.style.display = 'block';
                statusCard.className = `status-card ${status.status}`;
                statusTitle.textContent = `Status: ${status.status}`;

                renderOutput(currentState.values);
            } catch (e) {
                console.error('Failed to load run:', e);
            }
        }

        async function clearHistory() {
            await fetch('/api/history', { method: 'DELETE' });
            runHistory = [];
            renderHistory();
        }

        function copyOutput() {
            const text = document.getElementById('outputBox').textContent;
            navigator.clipboard.writeText(text).then(() => {
                showToast('Copied to clipboard');
            });
        }

        function exportOutput() {
            const text = document.getElementById('outputBox').textContent;
            const blob = new Blob([text], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `${selectedGraph || 'output'}-${Date.now()}.json`;
            a.click();
            URL.revokeObjectURL(url);
            showToast('Exported');
        }

        function showToast(message) {
            const toast = document.createElement('div');
            toast.style.cssText = `
                position: fixed;
                bottom: 20px;
                left: 50%;
                transform: translateX(-50%);
                background: var(--bg-secondary);
                color: var(--text-primary);
                padding: 0.5rem 1rem;
                border-radius: 6px;
                font-size: 0.8rem;
                z-index: 3000;
                box-shadow: var(--shadow);
            `;
            toast.textContent = message;
            document.body.appendChild(toast);
            setTimeout(() => toast.remove(), 2000);
        }

        function showShortcuts() {
            document.getElementById('shortcutsModal').classList.add('open');
        }

        function closeShortcuts() {
            document.getElementById('shortcutsModal').classList.remove('open');
        }

        // Keyboard Shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

            switch (e.key) {
                case 'r':
                case 'R':
                    e.preventDefault();
                    runWorkflow();
                    break;
                case 't':
                case 'T':
                    e.preventDefault();
                    toggleTheme();
                    break;
                case '1':
                case '2':
                case '3':
                    const workflows = Object.keys(graphs);
                    const index = parseInt(e.key) - 1;
                    if (workflows[index]) selectWorkflow(workflows[index]);
                    break;
                case '+':
                case '=':
                    e.preventDefault();
                    zoomIn();
                    break;
                case '-':
                    e.preventDefault();
                    zoomOut();
                    break;
                case '0':
                    e.preventDefault();
                    resetZoom();
                    break;
                case 'c':
                case 'C':
                    if (!e.metaKey && !e.ctrlKey) {
                        e.preventDefault();
                        copyOutput();
                    }
                    break;
                case 'e':
                case 'E':
                    e.preventDefault();
                    exportOutput();
                    break;
                case '[':
                    e.preventDefault();
                    togglePanel('sidebar');
                    break;
                case ']':
                    e.preventDefault();
                    togglePanel('rightPanel');
                    break;
                case '?':
                    e.preventDefault();
                    showShortcuts();
                    break;
                case 'Escape':
                    closeShortcuts();
                    break;
            }
        });

        // Resizable Panels
        function initResizers() {
            const leftResizer = document.getElementById('leftResizer');
            const rightResizer = document.getElementById('rightResizer');
            const sidebar = document.getElementById('sidebar');
            const rightPanel = document.getElementById('rightPanel');

            let isResizing = false;
            let currentResizer = null;

            function startResize(resizer) {
                isResizing = true;
                currentResizer = resizer;
                document.body.style.cursor = 'col-resize';
                document.body.style.userSelect = 'none';
            }

            function stopResize() {
                isResizing = false;
                currentResizer = null;
                document.body.style.cursor = '';
                document.body.style.userSelect = '';
            }

            function resize(e) {
                if (!isResizing) return;

                if (currentResizer === leftResizer) {
                    const width = Math.max(180, Math.min(400, e.clientX));
                    sidebar.style.width = width + 'px';
                } else if (currentResizer === rightResizer) {
                    const width = Math.max(280, Math.min(500, window.innerWidth - e.clientX));
                    rightPanel.style.width = width + 'px';
                }
            }

            leftResizer.addEventListener('mousedown', () => startResize(leftResizer));
            rightResizer.addEventListener('mousedown', () => startResize(rightResizer));
            document.addEventListener('mousemove', resize);
            document.addEventListener('mouseup', stopResize);
        }

        // SVG scales via CSS width/height 100% + viewBox, no re-render needed

        // Initialize
        function init() {
            const savedTheme = localStorage.getItem('theme') || 'dark';
            document.documentElement.setAttribute('data-theme', savedTheme);

            checkHealth();
            loadGraphs();
            loadHistory();
            initResizers();

            setInterval(checkHealth, 10000);
            setInterval(loadHistory, 30000);
        }

        init();
    </script>
</body>
</html>'''


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8810)
