#!/usr/bin/env python3
"""
Visualize LangGraph Workflows

Generates Mermaid diagrams and PNG images of the workflow graphs.

Usage:
    python visualize.py                    # Print all Mermaid diagrams
    python visualize.py --png              # Generate PNG images (requires graphviz)
    python visualize.py --workflow migration  # Specific workflow
    python visualize.py --serve            # Start interactive viewer
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def get_migration_graph():
    """Get the migration orchestrator graph."""
    from src.workflows.migration_orchestrator import create_migration_orchestrator_graph
    return create_migration_orchestrator_graph()


def get_impact_graph():
    """Get the impact analysis graph."""
    from src.workflows.impact_analysis import create_impact_analysis_graph
    return create_impact_analysis_graph()


def get_tracer_graph():
    """Get the entry point tracer graph."""
    from src.workflows.entry_point_tracer import create_entry_point_tracer_graph
    return create_entry_point_tracer_graph()


def get_investigation_graph():
    """Get the code investigation graph (requires LLM)."""
    # This one needs an LLM, so we'll create a mock version
    from unittest.mock import MagicMock
    from src.workflows.code_investigation import create_investigation_agent
    from langgraph.checkpoint.memory import MemorySaver

    mock_llm = MagicMock()
    mock_llm.bind_tools = MagicMock(return_value=mock_llm)

    workflow = create_investigation_agent(mock_llm)
    return workflow.compile(checkpointer=MemorySaver())


WORKFLOWS = {
    "migration": ("Migration Orchestrator", get_migration_graph),
    "impact": ("Impact Analysis", get_impact_graph),
    "tracer": ("Entry Point Tracer", get_tracer_graph),
    "investigation": ("Code Investigation", get_investigation_graph),
}


def print_mermaid(name: str, graph) -> str:
    """Generate and print Mermaid diagram."""
    try:
        mermaid = graph.get_graph().draw_mermaid()
        print(f"\n{'='*60}")
        print(f"## {name}")
        print('='*60)
        print("\n```mermaid")
        print(mermaid)
        print("```\n")
        return mermaid
    except Exception as e:
        print(f"Error generating {name}: {e}")
        return ""


def save_png(name: str, graph, output_dir: Path) -> None:
    """Save graph as PNG image."""
    try:
        png_data = graph.get_graph().draw_mermaid_png()
        output_path = output_dir / f"{name}.png"
        with open(output_path, "wb") as f:
            f.write(png_data)
        print(f"Saved: {output_path}")
    except Exception as e:
        print(f"Error saving PNG for {name}: {e}")
        print("  (requires: pip install grandalf and graphviz installed)")


def serve_interactive(graph, port: int = 8123) -> None:
    """Start LangGraph Studio-like interactive viewer."""
    try:
        from langgraph.studio import serve
        print(f"Starting interactive viewer on http://localhost:{port}")
        print("Press Ctrl+C to stop")
        serve(graph, port=port)
    except ImportError:
        print("Interactive viewer requires langgraph-studio:")
        print("  pip install langgraph-studio")
    except Exception as e:
        print(f"Error starting viewer: {e}")


def main():
    parser = argparse.ArgumentParser(description="Visualize LangGraph workflows")
    parser.add_argument(
        "--workflow", "-w",
        choices=list(WORKFLOWS.keys()) + ["all"],
        default="all",
        help="Which workflow to visualize"
    )
    parser.add_argument(
        "--png",
        action="store_true",
        help="Generate PNG images"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("./diagrams"),
        help="Output directory for PNG files"
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start interactive viewer (requires langgraph-studio)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8123,
        help="Port for interactive viewer"
    )

    args = parser.parse_args()

    # Determine which workflows to process
    if args.workflow == "all":
        workflows_to_process = list(WORKFLOWS.items())
    else:
        workflows_to_process = [(args.workflow, WORKFLOWS[args.workflow])]

    # Create output directory if needed
    if args.png:
        args.output.mkdir(parents=True, exist_ok=True)

    # Process each workflow
    for key, (name, get_graph_fn) in workflows_to_process:
        print(f"\nProcessing: {name}...")

        try:
            graph = get_graph_fn()

            if args.serve:
                serve_interactive(graph, args.port)
                return  # Only serve one at a time

            if args.png:
                save_png(key, graph, args.output)
            else:
                print_mermaid(name, graph)

        except Exception as e:
            print(f"Error processing {name}: {e}")
            import traceback
            traceback.print_exc()

    if args.png:
        print(f"\nPNG files saved to: {args.output.absolute()}")
    else:
        print("\nTo generate PNG images: python visualize.py --png")
        print("To view interactively: python visualize.py --serve --workflow migration")


if __name__ == "__main__":
    main()
