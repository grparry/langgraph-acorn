"""
Code Investigation Agent

A LangGraph workflow that uses the code graph to investigate codebases,
answer questions about code structure, and trace dependencies.

This is a ReAct-style agent that iteratively:
1. Reasons about what to investigate
2. Uses graph/code analysis tools
3. Synthesizes findings
"""

from typing import Annotated, Literal, TypedDict
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages import AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from ..mcp_adapter import CODE_INVESTIGATION_TOOLS


# =============================================================================
# State Definition
# =============================================================================

class CodeInvestigationState(TypedDict):
    """State for code investigation workflow."""

    # Conversation messages with reducer for accumulation
    messages: Annotated[list[AnyMessage], add_messages]

    # Codebase context
    codebase_id: int
    codebase_name: str

    # Investigation tracking
    investigation_goal: str
    findings: list[dict]  # Accumulated findings from tools

    # Graph context - key nodes/paths discovered
    relevant_nodes: list[dict]
    relevant_paths: list[dict]

    # Iteration tracking
    iteration_count: int
    max_iterations: int


# =============================================================================
# System Prompt
# =============================================================================

INVESTIGATION_SYSTEM_PROMPT = """You are a code investigation agent with access to a semantic code graph.

Your capabilities:
- **Graph Traversal**: Find paths between code components, identify central/important nodes
- **Call Analysis**: Trace callers and callees, understand call chains
- **Impact Analysis**: Determine what's affected by changes
- **Entry Point Tracing**: Follow API endpoints through to persistence
- **Search**: Find code by keyword or semantic meaning

When investigating:
1. Start with search or entry points to locate relevant code
2. Use graph traversal to understand relationships
3. Trace call chains to see how components connect
4. Analyze impact for understanding change scope

Current codebase: {codebase_name} (ID: {codebase_id})
Investigation goal: {investigation_goal}

Be systematic and thorough. Build up understanding iteratively.
When you have sufficient information, provide a clear summary of your findings."""


# =============================================================================
# Workflow Nodes
# =============================================================================

def create_investigation_agent(llm):
    """Create the investigation agent with code graph tools."""

    # Bind tools to the LLM
    llm_with_tools = llm.bind_tools(CODE_INVESTIGATION_TOOLS)

    def investigation_node(state: CodeInvestigationState) -> dict:
        """Main reasoning node - decides what to investigate next."""

        # Build system message with context
        system_msg = SystemMessage(content=INVESTIGATION_SYSTEM_PROMPT.format(
            codebase_name=state["codebase_name"],
            codebase_id=state["codebase_id"],
            investigation_goal=state["investigation_goal"]
        ))

        # Include findings context if we have any
        if state.get("findings"):
            findings_summary = "\n\nFindings so far:\n" + "\n".join(
                f"- {f.get('summary', str(f))}" for f in state["findings"][-5:]  # Last 5
            )
            system_msg = SystemMessage(content=system_msg.content + findings_summary)

        # Get messages, prepend system
        messages = [system_msg] + state["messages"]

        # Invoke LLM
        response = llm_with_tools.invoke(messages)

        # Update iteration count
        new_iteration = state.get("iteration_count", 0) + 1

        return {
            "messages": [response],
            "iteration_count": new_iteration
        }

    def process_tool_results(state: CodeInvestigationState) -> dict:
        """Process tool results and extract findings."""

        # Get the last message - should be tool results
        last_messages = state["messages"]
        findings = state.get("findings", [])
        relevant_nodes = state.get("relevant_nodes", [])
        relevant_paths = state.get("relevant_paths", [])

        # Look for recent tool messages
        for msg in reversed(last_messages[-10:]):
            if isinstance(msg, ToolMessage):
                try:
                    import json
                    result = json.loads(msg.content)

                    # Extract findings based on tool type
                    if result.get("success"):
                        data = result.get("data", {})

                        # Track nodes found
                        if "nodes" in data:
                            relevant_nodes.extend(data["nodes"][:10])

                        # Track paths found
                        if "path" in data or "paths" in data:
                            paths = data.get("paths", [data.get("path")])
                            relevant_paths.extend(p for p in paths if p)

                        # Add to findings
                        findings.append({
                            "tool": result.get("tool", "unknown"),
                            "summary": _summarize_result(result),
                            "data": data
                        })
                except (json.JSONDecodeError, TypeError):
                    pass

        return {
            "findings": findings,
            "relevant_nodes": relevant_nodes[-50:],  # Keep last 50
            "relevant_paths": relevant_paths[-20:]   # Keep last 20
        }

    def should_continue(state: CodeInvestigationState) -> Literal["tools", "synthesize", END]:
        """Determine if we should continue investigating or synthesize."""

        # Check iteration limit
        if state.get("iteration_count", 0) >= state.get("max_iterations", 10):
            return "synthesize"

        # Check if last message has tool calls
        last_message = state["messages"][-1] if state["messages"] else None
        if last_message and isinstance(last_message, AIMessage):
            if last_message.tool_calls:
                return "tools"
            else:
                # No tool calls - agent is done or wants to respond
                return END

        return END

    def synthesize_findings(state: CodeInvestigationState) -> dict:
        """Synthesize all findings into a final response."""

        findings = state.get("findings", [])
        relevant_nodes = state.get("relevant_nodes", [])

        synthesis_prompt = f"""Based on your investigation of {state['codebase_name']},
synthesize your findings about: {state['investigation_goal']}

Key findings:
{chr(10).join(f'- {f.get("summary", "")}' for f in findings[-10:])}

Relevant code components discovered: {len(relevant_nodes)}

Provide a clear, structured summary of what you learned."""

        # This would invoke the LLM for final synthesis
        # For now, return a structured response
        return {
            "messages": [AIMessage(content=f"Investigation complete. Found {len(findings)} relevant items across {len(relevant_nodes)} code components.")]
        }

    # Build the graph
    workflow = StateGraph(CodeInvestigationState)

    # Add nodes
    workflow.add_node("investigate", investigation_node)
    workflow.add_node("tools", ToolNode(CODE_INVESTIGATION_TOOLS))
    workflow.add_node("process_results", process_tool_results)
    workflow.add_node("synthesize", synthesize_findings)

    # Add edges
    workflow.add_edge(START, "investigate")
    workflow.add_conditional_edges("investigate", should_continue)
    workflow.add_edge("tools", "process_results")
    workflow.add_edge("process_results", "investigate")
    workflow.add_edge("synthesize", END)

    return workflow


def _summarize_result(result: dict) -> str:
    """Create a brief summary of a tool result."""
    tool = result.get("tool", "")
    data = result.get("data", {})

    if "callers" in data:
        return f"Found {len(data['callers'])} callers"
    elif "path" in data:
        return f"Found path with {len(data['path'])} steps"
    elif "nodes" in data:
        return f"Found {len(data['nodes'])} nodes"
    elif "entryPoints" in data:
        return f"Found {len(data['entryPoints'])} entry points"
    elif "impacts" in data:
        return f"Found {len(data['impacts'])} impacted components"
    else:
        return f"Tool {tool} returned data"


# =============================================================================
# Factory Function
# =============================================================================

def create_code_investigation_graph(llm, checkpointer=None):
    """
    Create a compiled code investigation graph.

    Args:
        llm: LangChain LLM instance (e.g., ChatAnthropic)
        checkpointer: Optional checkpointer for persistence

    Returns:
        Compiled LangGraph workflow
    """
    workflow = create_investigation_agent(llm)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)


# =============================================================================
# Convenience Functions
# =============================================================================

def investigate_code(
    graph,
    question: str,
    codebase_id: int,
    codebase_name: str,
    thread_id: str = "default",
    max_iterations: int = 10
) -> dict:
    """
    Run a code investigation.

    Args:
        graph: Compiled investigation graph
        question: The question to investigate
        codebase_id: ID of the codebase to investigate
        codebase_name: Name of the codebase
        thread_id: Thread ID for conversation persistence
        max_iterations: Maximum investigation iterations

    Returns:
        Final state with investigation results
    """
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "codebase_id": codebase_id,
        "codebase_name": codebase_name,
        "investigation_goal": question,
        "findings": [],
        "relevant_nodes": [],
        "relevant_paths": [],
        "iteration_count": 0,
        "max_iterations": max_iterations
    }

    config = {"configurable": {"thread_id": thread_id}}

    return graph.invoke(initial_state, config)
