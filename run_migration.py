#!/usr/bin/env python3
"""
Run Migration Orchestrator

This script demonstrates how to run the LangGraph migration workflow
against the AcornFlow code graph.

Prerequisites:
1. AcornFlow databases running (PostgreSQL with CodeContext, CodeOrch, etc.)
2. Environment variables set (or .env file in acornflow root)
3. Python dependencies installed: pip install -e .

Usage:
    # Start a new migration
    python run_migration.py start --legacy 156,157 --target 59 --name fi-admin-service

    # Resume after human review
    python run_migration.py resume --thread admin-migration --approval approved

    # Check status
    python run_migration.py status --thread admin-migration
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.mcp_client import MCPClient, set_mcp_client
from src.workflows import (
    start_migration,
    resume_migration,
    create_migration_orchestrator_graph,
    MigrationOrchestratorState,
)


def print_state_summary(state: MigrationOrchestratorState) -> None:
    """Print a summary of the migration state."""
    print("\n" + "=" * 60)
    print("MIGRATION STATE")
    print("=" * 60)

    print(f"\nPhase: {state.get('current_phase', 'unknown')}")
    print(f"Iteration: {state.get('iteration', 0)}")
    print(f"Converged: {state.get('converged', False)}")

    loss = state.get("current_loss", {})
    if loss:
        print(f"\nLoss:")
        print(f"  Line-weighted: {loss.get('line_weighted_loss', 'N/A'):.4f}")
        print(f"  Business-weighted: {loss.get('business_weighted_loss', 'N/A'):.4f}")

        nodes_by_state = loss.get("nodes_by_state", {})
        if nodes_by_state:
            print(f"\nNodes by state:")
            for state_name, count in nodes_by_state.items():
                print(f"  {state_name}: {count}")

    loss_history = state.get("loss_history", [])
    if loss_history:
        print(f"\nLoss history (last 5): {' → '.join(f'{l:.3f}' for l in loss_history[-5:])}")

    stories = state.get("generated_stories", [])
    if stories:
        print(f"\nPending stories ({len(stories)}):")
        for s in stories[:5]:
            print(f"  - {s.get('title', 'Unknown')} (priority: {s.get('priority', 0):.2f})")

    completed = state.get("completed_stories", [])
    if completed:
        print(f"\nCompleted stories: {len(completed)}")

    ingestion = state.get("ingestion_result")
    if ingestion:
        print(f"\nLast ingestion:")
        print(f"  Files changed: {ingestion.get('target_files_changed', 0)}")
        print(f"  Deltas recomputed: {ingestion.get('deltas_recomputed', 0)}")

    if state.get("needs_human_review"):
        print(f"\n⚠️  NEEDS HUMAN REVIEW")
        print(f"   Context: {state.get('review_context', 'No context')}")

    if state.get("errors"):
        print(f"\n❌ Errors:")
        for e in state["errors"]:
            print(f"   - {e}")

    print("\n" + "=" * 60)


def cmd_start(args):
    """Start a new migration."""
    print(f"Starting migration...")
    print(f"  Legacy codebases: {args.legacy}")
    print(f"  Target codebase: {args.target}")
    print(f"  Target name: {args.name}")
    print(f"  Thread ID: {args.thread}")
    print(f"  Batch size: {args.batch_size}")

    # Initialize MCP client
    client = MCPClient(acornflow_path=args.acornflow_path)
    set_mcp_client(client)

    try:
        # Parse legacy IDs
        legacy_ids = [int(x.strip()) for x in args.legacy.split(",")]

        # Start migration
        state = start_migration(
            legacy_codebase_ids=legacy_ids,
            target_codebase_id=args.target,
            target_codebase_name=args.name,
            thread_id=args.thread,
            batch_size=args.batch_size,
        )

        print_state_summary(state)

        # If paused for review, show how to resume
        if state.get("needs_human_review") or state.get("current_phase") == "human_review":
            print("\nTo approve and continue:")
            print(f"  python run_migration.py resume --thread {args.thread} --approval approved")
            print("\nTo skip current batch:")
            print(f"  python run_migration.py resume --thread {args.thread} --approval skip")

    except KeyboardInterrupt:
        print("\n\nMigration interrupted. State is checkpointed.")
        print(f"Resume with: python run_migration.py resume --thread {args.thread}")


def cmd_resume(args):
    """Resume a paused migration."""
    print(f"Resuming migration...")
    print(f"  Thread ID: {args.thread}")
    print(f"  Approval: {args.approval}")

    # Initialize MCP client
    client = MCPClient(acornflow_path=args.acornflow_path)
    set_mcp_client(client)

    try:
        state = resume_migration(
            thread_id=args.thread,
            approval=args.approval,
        )

        print_state_summary(state)

        # If paused again, show how to continue
        if state.get("needs_human_review") or state.get("current_phase") == "human_review":
            print("\nTo approve and continue:")
            print(f"  python run_migration.py resume --thread {args.thread} --approval approved")

    except KeyboardInterrupt:
        print("\n\nMigration interrupted. State is checkpointed.")
        print(f"Resume with: python run_migration.py resume --thread {args.thread}")


def cmd_status(args):
    """Check migration status."""
    print(f"Checking migration status for thread: {args.thread}")

    # Initialize MCP client (needed to reload state)
    client = MCPClient(acornflow_path=args.acornflow_path)
    set_mcp_client(client)

    from langgraph.checkpoint.memory import MemorySaver

    # Create graph with same checkpointer
    graph = create_migration_orchestrator_graph()

    # Get state from checkpoint
    config = {"configurable": {"thread_id": args.thread}}
    state = graph.get_state(config)

    if state and state.values:
        print_state_summary(state.values)
    else:
        print(f"No migration found for thread '{args.thread}'")


def cmd_list_deltas(args):
    """List current MIGRATION_DELTA nodes."""
    print(f"Listing migration deltas for target codebase {args.target}...")

    client = MCPClient(acornflow_path=args.acornflow_path)
    set_mcp_client(client)

    from src.mcp_client import call_mcp_tool

    result = call_mcp_tool("graph/query_nodes", {
        "nodeType": "MIGRATION_DELTA",
        "filters": {"target_codebase_id": args.target}
    })

    if result.get("success"):
        nodes = result.get("data", {}).get("nodes", [])
        print(f"\nFound {len(nodes)} MIGRATION_DELTA nodes:\n")

        # Sort by distance (highest first)
        nodes.sort(key=lambda n: n.get("properties", {}).get("distance", 0), reverse=True)

        for node in nodes[:20]:  # Top 20
            props = node.get("properties", {})
            print(f"  {props.get('domain', 'Unknown'):40} "
                  f"dist={props.get('distance', 0):.2f} "
                  f"state={props.get('migration_state', 'unknown'):20} "
                  f"weight={props.get('business_weight', 0):.1f}")
    else:
        print(f"Error: {result.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(
        description="Run LangGraph Migration Orchestrator with AcornFlow",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start migration of Admin BOL + Omega MVC to fi-admin-service
  python run_migration.py start --legacy 156,157 --target 59 --name fi-admin-service

  # Resume with approval
  python run_migration.py resume --thread admin-migration --approval approved

  # Check current status
  python run_migration.py status --thread admin-migration

  # List migration deltas
  python run_migration.py list-deltas --target 59
        """
    )

    parser.add_argument(
        "--acornflow-path",
        default="/users/shared/acorn/acornflow",
        help="Path to AcornFlow installation"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Start command
    start_parser = subparsers.add_parser("start", help="Start a new migration")
    start_parser.add_argument("--legacy", required=True, help="Comma-separated legacy codebase IDs")
    start_parser.add_argument("--target", type=int, required=True, help="Target codebase ID")
    start_parser.add_argument("--name", required=True, help="Target codebase name")
    start_parser.add_argument("--thread", default="migration-1", help="Thread ID for checkpointing")
    start_parser.add_argument("--batch-size", type=int, default=5, help="Stories per iteration")
    start_parser.set_defaults(func=cmd_start)

    # Resume command
    resume_parser = subparsers.add_parser("resume", help="Resume a paused migration")
    resume_parser.add_argument("--thread", required=True, help="Thread ID")
    resume_parser.add_argument("--approval", default="approved",
                               help="Approval value: approved, skip, abort, continue, recompute")
    resume_parser.set_defaults(func=cmd_resume)

    # Status command
    status_parser = subparsers.add_parser("status", help="Check migration status")
    status_parser.add_argument("--thread", required=True, help="Thread ID")
    status_parser.set_defaults(func=cmd_status)

    # List deltas command
    list_parser = subparsers.add_parser("list-deltas", help="List migration deltas")
    list_parser.add_argument("--target", type=int, required=True, help="Target codebase ID")
    list_parser.set_defaults(func=cmd_list_deltas)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
