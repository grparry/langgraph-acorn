"""
Example Usage: LangGraph + AcornFlow Code Graph

This file demonstrates how to use the three main workflows:
1. Code Investigation Agent - Ask questions about code
2. Impact Analysis - Analyze change impact
3. Entry Point Tracer - Trace API routes to database
"""

import os
from langchain_anthropic import ChatAnthropic

# Import workflows
from src.workflows import (
    # Code Investigation
    create_code_investigation_graph,
    investigate_code,
    # Impact Analysis
    analyze_impact,
    # Entry Point Tracer
    trace_route,
    trace_entry_point,
)


# =============================================================================
# Configuration
# =============================================================================

# Your codebase ID (from AcornFlow)
CODEBASE_ID = 1
CODEBASE_NAME = "MyService"


# =============================================================================
# Example 1: Code Investigation Agent
# =============================================================================

def example_code_investigation():
    """
    Use the Code Investigation Agent to explore code and answer questions.

    This is a ReAct-style agent that iteratively uses graph tools to
    find information.
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: Code Investigation Agent")
    print("="*60)

    # Create the LLM (Claude)
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0
    )

    # Create the investigation graph
    graph = create_code_investigation_graph(llm)

    # Ask a question about the code
    question = "How does user authentication work? What services are involved?"

    print(f"\nQuestion: {question}\n")

    # Run the investigation
    result = investigate_code(
        graph=graph,
        question=question,
        codebase_id=CODEBASE_ID,
        codebase_name=CODEBASE_NAME,
        thread_id="investigation-1",
        max_iterations=8
    )

    # Print results
    print("\n--- Findings ---")
    for finding in result.get("findings", []):
        print(f"  - {finding.get('summary', 'No summary')}")

    print(f"\nRelevant nodes discovered: {len(result.get('relevant_nodes', []))}")
    print(f"Paths discovered: {len(result.get('relevant_paths', []))}")

    # Print final response
    final_message = result.get("messages", [])[-1] if result.get("messages") else None
    if final_message:
        print(f"\n--- Final Response ---\n{final_message.content}")


# =============================================================================
# Example 2: Impact Analysis
# =============================================================================

def example_impact_analysis():
    """
    Analyze the impact of changing a symbol or file.

    This is a structured workflow that:
    1. Finds the target in the graph
    2. Traces direct dependents
    3. Traces transitive dependencies
    4. Identifies affected API endpoints
    5. Assesses risk level
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: Impact Analysis")
    print("="*60)

    # Analyze impact of changing a method
    target = "UserService.ValidateCredentials"

    print(f"\nAnalyzing impact of changing: {target}\n")

    result = analyze_impact(
        change_target=target,
        codebase_id=CODEBASE_ID,
        codebase_name=CODEBASE_NAME,
        max_depth=5
    )

    # Print the summary
    print(result.get("summary", "No summary generated"))

    # Print recommendations
    print("\n--- Recommendations ---")
    for rec in result.get("recommendations", []):
        print(f"  • {rec}")

    # Print detailed metrics
    print("\n--- Metrics ---")
    print(f"  Risk Level: {result.get('risk_level', 'unknown').upper()}")
    print(f"  Direct Impacts: {len(result.get('direct_impacts', []))}")
    print(f"  Transitive Impacts: {len(result.get('transitive_impacts', []))}")
    print(f"  Affected Endpoints: {len(result.get('affected_entry_points', []))}")


# =============================================================================
# Example 3: Entry Point Tracer
# =============================================================================

def example_entry_point_trace():
    """
    Trace an API endpoint through to database persistence.

    This workflow:
    1. Resolves the route to an entry point
    2. Traces the call chain
    3. Identifies database operations
    4. Maps service boundaries
    5. Generates a flow diagram
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: Entry Point Tracer")
    print("="*60)

    # Trace a specific API route
    route = "api/v1/users/{id}"
    verb = "GET"

    print(f"\nTracing: {verb} {route}\n")

    result = trace_route(
        route_url=route,
        codebase_id=CODEBASE_ID,
        http_verb=verb
    )

    # Print the summary (includes Mermaid diagram)
    print(result.get("summary", "No summary generated"))

    # Print additional details
    print("\n--- Details ---")
    print(f"  Total Depth: {result.get('total_depth', 0)} levels")
    print(f"  Reaches Persistence: {result.get('reaches_persistence', False)}")
    print(f"  Services Crossed: {', '.join(result.get('service_boundaries', [])) or 'None'}")

    # Print database operations
    if result.get("read_operations"):
        print("\n  Read Operations:")
        for op in result["read_operations"]:
            print(f"    - {op.get('entity_name')} via {op.get('accessor_name')}")

    if result.get("write_operations"):
        print("\n  Write Operations:")
        for op in result["write_operations"]:
            print(f"    - {op.get('entity_name')} via {op.get('accessor_name')}")


# =============================================================================
# Example 4: Combined Workflow - Code Review Assistant
# =============================================================================

def example_code_review_assistant():
    """
    A more complex example combining multiple workflows for code review.

    Given a list of changed files, this:
    1. Analyzes impact of each change
    2. Traces affected entry points
    3. Generates a comprehensive review summary
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: Code Review Assistant")
    print("="*60)

    # Simulated PR changes
    changed_files = [
        "src/Services/UserService.cs",
        "src/Controllers/AuthController.cs"
    ]

    print(f"\nReviewing changes in:")
    for f in changed_files:
        print(f"  - {f}")

    # Analyze each change
    all_impacts = []
    affected_endpoints = set()

    for file_path in changed_files:
        print(f"\n--- Analyzing: {file_path} ---")

        result = analyze_impact(
            change_target=file_path,
            codebase_id=CODEBASE_ID,
            codebase_name=CODEBASE_NAME,
            max_depth=3
        )

        all_impacts.append({
            "file": file_path,
            "risk": result.get("risk_level", "unknown"),
            "direct": len(result.get("direct_impacts", [])),
            "transitive": len(result.get("transitive_impacts", [])),
            "endpoints": result.get("affected_entry_points", [])
        })

        # Collect affected endpoints
        for ep in result.get("affected_entry_points", []):
            affected_endpoints.add(f"{ep.get('http_verb', 'GET')} {ep.get('route', 'unknown')}")

    # Generate summary
    print("\n" + "="*60)
    print("CODE REVIEW SUMMARY")
    print("="*60)

    # Overall risk
    risk_levels = [i["risk"] for i in all_impacts]
    overall_risk = "critical" if "critical" in risk_levels else \
                   "high" if "high" in risk_levels else \
                   "medium" if "medium" in risk_levels else "low"

    print(f"\n📊 Overall Risk: {overall_risk.upper()}")

    print("\n📁 Changes by File:")
    for impact in all_impacts:
        emoji = "🔴" if impact["risk"] == "critical" else \
                "🟠" if impact["risk"] == "high" else \
                "🟡" if impact["risk"] == "medium" else "🟢"
        print(f"  {emoji} {impact['file']}")
        print(f"      Risk: {impact['risk']}, Direct: {impact['direct']}, Transitive: {impact['transitive']}")

    if affected_endpoints:
        print("\n🌐 Affected API Endpoints:")
        for ep in sorted(affected_endpoints):
            print(f"  - {ep}")

    print("\n✅ Recommendations:")
    if overall_risk in ["critical", "high"]:
        print("  • Request additional reviewer for high-risk changes")
        print("  • Ensure integration tests cover affected endpoints")
    if affected_endpoints:
        print(f"  • Verify API contract compatibility for {len(affected_endpoints)} endpoints")
    print("  • Run full regression test suite before merge")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    # Ensure ANTHROPIC_API_KEY is set
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("Warning: ANTHROPIC_API_KEY not set. Code investigation example will fail.")

    # Run examples
    # example_code_investigation()  # Requires LLM API key
    example_impact_analysis()
    example_entry_point_trace()
    example_code_review_assistant()
