"""
Story Executor Subgraph

The innermost unit of work in the migration system.
Executes a single migration story with proper error handling and validation.

This subgraph:
1. Analyzes the target component
2. Generates migration code
3. Applies changes
4. Runs tests
5. Validates the migration

Each story execution is isolated - failures don't affect siblings.
Results are aggregated by the parent domain processor.
"""

from typing import TypedDict, Optional, Literal
from enum import Enum
from dataclasses import dataclass

from langgraph.graph import StateGraph, START, END

from ..mcp_adapter import call_mcp_tool


# =============================================================================
# Types
# =============================================================================

class StoryStatus(str, Enum):
    PENDING = "pending"
    ANALYZING = "analyzing"
    GENERATING = "generating"
    APPLYING = "applying"
    TESTING = "testing"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class StoryResult:
    """Result of executing a single story."""
    story_id: str
    delta_node_id: int
    status: StoryStatus
    files_modified: list[str]
    tests_passed: int
    tests_failed: int
    validation_score: float
    error_message: Optional[str]
    old_distance: float
    new_distance: float


# =============================================================================
# State Definition
# =============================================================================

class StoryExecutorState(TypedDict):
    """State for executing a single migration story."""

    # Input - provided by parent
    story_id: str
    delta_node_id: int
    domain: str
    title: str
    description: str
    acceptance_criteria: list[str]
    target_component_id: int
    legacy_codebase_id: int
    target_codebase_id: int

    # Component analysis
    component_analysis: Optional[dict]
    migration_plan: Optional[dict]

    # Code generation
    generated_changes: list[dict]  # {file_path, change_type, content}

    # Execution tracking
    applied_changes: list[dict]
    rollback_info: list[dict]  # For reverting on failure

    # Testing
    test_results: Optional[dict]
    tests_passed: int
    tests_failed: int

    # Validation
    validation_result: Optional[dict]
    old_distance: float
    new_distance: float

    # Status tracking
    status: str
    error_message: Optional[str]

    # Phase routing
    current_phase: str


# =============================================================================
# Node Functions
# =============================================================================

def analyze_component(state: StoryExecutorState) -> dict:
    """
    Analyze the target component to understand what needs to change.
    """
    target_id = state["target_component_id"]
    legacy_id = state["legacy_codebase_id"]

    # Get component details from the graph
    result = call_mcp_tool("graph/get_node", {
        "nodeId": target_id,
        "includeRelations": True
    })

    if not result.get("success"):
        return {
            "status": StoryStatus.FAILED.value,
            "error_message": f"Failed to analyze component: {result.get('error', 'Unknown error')}",
            "current_phase": "failed"
        }

    component = result.get("data", {})

    # Analyze the migration requirements
    analysis_result = call_mcp_tool("analysis/migration_requirements", {
        "targetComponentId": target_id,
        "legacyCodebaseId": legacy_id,
        "acceptanceCriteria": state["acceptance_criteria"]
    })

    return {
        "component_analysis": {
            "component": component,
            "requirements": analysis_result.get("data", {}),
            "dependencies": component.get("dependencies", []),
            "interfaces": component.get("interfaces", [])
        },
        "status": StoryStatus.ANALYZING.value,
        "current_phase": "generate"
    }


def generate_migration_code(state: StoryExecutorState) -> dict:
    """
    Generate the code changes needed for this migration.
    """
    analysis = state.get("component_analysis", {})

    # Call LLM to generate migration plan and code
    result = call_mcp_tool("codegen/migration", {
        "title": state["title"],
        "description": state["description"],
        "componentAnalysis": analysis,
        "acceptanceCriteria": state["acceptance_criteria"],
        "targetCodebaseId": state["target_codebase_id"]
    })

    if not result.get("success"):
        return {
            "status": StoryStatus.FAILED.value,
            "error_message": f"Code generation failed: {result.get('error', 'Unknown error')}",
            "current_phase": "failed"
        }

    changes = result.get("data", {}).get("changes", [])

    if not changes:
        # No changes needed - component already meets requirements
        return {
            "status": StoryStatus.SKIPPED.value,
            "generated_changes": [],
            "current_phase": "complete"
        }

    return {
        "migration_plan": result.get("data", {}).get("plan", {}),
        "generated_changes": changes,
        "status": StoryStatus.GENERATING.value,
        "current_phase": "apply"
    }


def apply_changes(state: StoryExecutorState) -> dict:
    """
    Apply the generated code changes to the codebase.
    Track rollback information in case we need to revert.
    """
    changes = state.get("generated_changes", [])
    applied = []
    rollback_info = []

    for change in changes:
        file_path = change.get("file_path")
        change_type = change.get("change_type")  # create, modify, delete
        content = change.get("content")

        # Store original content for rollback
        if change_type in ["modify", "delete"]:
            original = call_mcp_tool("file/read", {"path": file_path})
            if original.get("success"):
                rollback_info.append({
                    "file_path": file_path,
                    "original_content": original.get("data", {}).get("content"),
                    "change_type": change_type
                })

        # Apply the change
        if change_type == "create":
            result = call_mcp_tool("file/write", {
                "path": file_path,
                "content": content
            })
        elif change_type == "modify":
            result = call_mcp_tool("file/write", {
                "path": file_path,
                "content": content
            })
        elif change_type == "delete":
            result = call_mcp_tool("file/delete", {"path": file_path})
        else:
            continue

        if result.get("success"):
            applied.append({
                "file_path": file_path,
                "change_type": change_type,
                "success": True
            })
        else:
            # Rollback all changes made so far
            for rb in rollback_info:
                call_mcp_tool("file/write", {
                    "path": rb["file_path"],
                    "content": rb["original_content"]
                })

            return {
                "status": StoryStatus.FAILED.value,
                "error_message": f"Failed to apply change to {file_path}: {result.get('error')}",
                "applied_changes": applied,
                "current_phase": "failed"
            }

    return {
        "applied_changes": applied,
        "rollback_info": rollback_info,
        "status": StoryStatus.APPLYING.value,
        "current_phase": "test"
    }


def run_tests(state: StoryExecutorState) -> dict:
    """
    Run tests to validate the changes.
    """
    applied = state.get("applied_changes", [])
    affected_files = [c["file_path"] for c in applied]

    # Find and run affected tests
    result = call_mcp_tool("test/run_affected", {
        "affectedFiles": affected_files,
        "codebaseId": state["target_codebase_id"]
    })

    if not result.get("success"):
        # Test execution failed - might need rollback
        return {
            "test_results": {"error": result.get("error")},
            "tests_passed": 0,
            "tests_failed": 0,
            "status": StoryStatus.TESTING.value,
            "current_phase": "validate"  # Still try to validate
        }

    test_data = result.get("data", {})
    passed = test_data.get("passed", 0)
    failed = test_data.get("failed", 0)

    # If critical tests failed, rollback
    if failed > 0 and test_data.get("has_critical_failures", False):
        for rb in state.get("rollback_info", []):
            call_mcp_tool("file/write", {
                "path": rb["file_path"],
                "content": rb["original_content"]
            })

        return {
            "test_results": test_data,
            "tests_passed": passed,
            "tests_failed": failed,
            "status": StoryStatus.FAILED.value,
            "error_message": f"Critical test failures: {failed} tests failed",
            "current_phase": "failed"
        }

    return {
        "test_results": test_data,
        "tests_passed": passed,
        "tests_failed": failed,
        "status": StoryStatus.TESTING.value,
        "current_phase": "validate"
    }


def validate_migration(state: StoryExecutorState) -> dict:
    """
    Validate the migration by recomputing the distance metric.
    """
    delta_node_id = state["delta_node_id"]
    legacy_id = state["legacy_codebase_id"]
    target_id = state["target_codebase_id"]
    old_distance = state.get("old_distance", 1.0)

    # Recompute the delta distance
    result = call_mcp_tool("graph/recompute_delta", {
        "deltaNodeId": delta_node_id,
        "legacyCodebaseId": legacy_id,
        "targetCodebaseId": target_id
    })

    if not result.get("success"):
        # Validation failed but changes were applied
        return {
            "validation_result": {"error": result.get("error")},
            "new_distance": old_distance,  # Assume no change
            "status": StoryStatus.COMPLETED.value,
            "current_phase": "complete"
        }

    new_distance = result.get("data", {}).get("distance", old_distance)

    # Check if we made progress
    progress = old_distance - new_distance

    return {
        "validation_result": {
            "old_distance": old_distance,
            "new_distance": new_distance,
            "progress": progress,
            "acceptance_met": progress > 0
        },
        "new_distance": new_distance,
        "status": StoryStatus.COMPLETED.value,
        "current_phase": "complete"
    }


def handle_failure(state: StoryExecutorState) -> dict:
    """
    Handle story execution failure.
    Ensure proper cleanup and error reporting.
    """
    error = state.get("error_message", "Unknown error")

    # Attempt rollback if we have rollback info
    rollback_info = state.get("rollback_info", [])
    for rb in rollback_info:
        call_mcp_tool("file/write", {
            "path": rb["file_path"],
            "content": rb["original_content"]
        })

    return {
        "status": StoryStatus.FAILED.value,
        "error_message": error,
        "current_phase": "done"
    }


def finalize_story(state: StoryExecutorState) -> dict:
    """
    Finalize story execution and prepare result for parent.
    """
    return {
        "status": state.get("status", StoryStatus.COMPLETED.value),
        "current_phase": "done"
    }


# =============================================================================
# Routing
# =============================================================================

def route_after_analyze(state: StoryExecutorState) -> str:
    if state.get("current_phase") == "failed":
        return "handle_failure"
    return "generate_migration_code"


def route_after_generate(state: StoryExecutorState) -> str:
    phase = state.get("current_phase", "")
    if phase == "failed":
        return "handle_failure"
    if phase == "complete":
        return "finalize_story"  # Skipped - no changes needed
    return "apply_changes"


def route_after_apply(state: StoryExecutorState) -> str:
    if state.get("current_phase") == "failed":
        return "handle_failure"
    return "run_tests"


def route_after_test(state: StoryExecutorState) -> str:
    if state.get("current_phase") == "failed":
        return "handle_failure"
    return "validate_migration"


def route_after_validate(state: StoryExecutorState) -> str:
    return "finalize_story"


ROUTING_MAP = {
    "analyze_component": {
        "function": route_after_analyze,
        "edges": {
            "generate_migration_code": "Analysis complete, generate code",
            "handle_failure": "Analysis failed"
        }
    },
    "generate_migration_code": {
        "function": route_after_generate,
        "edges": {
            "apply_changes": "Code generated, apply changes",
            "finalize_story": "No changes needed (already migrated)",
            "handle_failure": "Code generation failed"
        }
    },
    "apply_changes": {
        "function": route_after_apply,
        "edges": {
            "run_tests": "Changes applied, run tests",
            "handle_failure": "Failed to apply changes (rolled back)"
        }
    },
    "run_tests": {
        "function": route_after_test,
        "edges": {
            "validate_migration": "Tests complete, validate migration",
            "handle_failure": "Critical test failures (rolled back)"
        }
    },
    "validate_migration": {
        "function": route_after_validate,
        "edges": {
            "finalize_story": "Validation complete"
        }
    }
}


# =============================================================================
# Graph Construction
# =============================================================================

def create_story_executor_graph():
    """
    Create the story executor subgraph.

    This is the innermost unit of work - processes a single story
    with full error handling and rollback capability.
    """
    workflow = StateGraph(StoryExecutorState)

    # Add nodes
    workflow.add_node("analyze_component", analyze_component)
    workflow.add_node("generate_migration_code", generate_migration_code)
    workflow.add_node("apply_changes", apply_changes)
    workflow.add_node("run_tests", run_tests)
    workflow.add_node("validate_migration", validate_migration)
    workflow.add_node("handle_failure", handle_failure)
    workflow.add_node("finalize_story", finalize_story)

    # Add edges
    workflow.add_edge(START, "analyze_component")
    workflow.add_conditional_edges("analyze_component", route_after_analyze)
    workflow.add_conditional_edges("generate_migration_code", route_after_generate)
    workflow.add_conditional_edges("apply_changes", route_after_apply)
    workflow.add_conditional_edges("run_tests", route_after_test)
    workflow.add_conditional_edges("validate_migration", route_after_validate)
    workflow.add_edge("handle_failure", END)
    workflow.add_edge("finalize_story", END)

    return workflow.compile()


# Export the compiled subgraph
story_executor = create_story_executor_graph()


def execute_story(story_input: dict) -> StoryResult:
    """
    Convenience function to execute a single story.

    Args:
        story_input: Dict with story details

    Returns:
        StoryResult with execution outcome
    """
    initial_state: StoryExecutorState = {
        "story_id": story_input["story_id"],
        "delta_node_id": story_input["delta_node_id"],
        "domain": story_input["domain"],
        "title": story_input["title"],
        "description": story_input["description"],
        "acceptance_criteria": story_input.get("acceptance_criteria", []),
        "target_component_id": story_input["target_component_id"],
        "legacy_codebase_id": story_input["legacy_codebase_id"],
        "target_codebase_id": story_input["target_codebase_id"],
        "component_analysis": None,
        "migration_plan": None,
        "generated_changes": [],
        "applied_changes": [],
        "rollback_info": [],
        "test_results": None,
        "tests_passed": 0,
        "tests_failed": 0,
        "validation_result": None,
        "old_distance": story_input.get("old_distance", 1.0),
        "new_distance": 1.0,
        "status": StoryStatus.PENDING.value,
        "error_message": None,
        "current_phase": "analyze"
    }

    result = story_executor.invoke(initial_state)

    return StoryResult(
        story_id=result["story_id"],
        delta_node_id=result["delta_node_id"],
        status=StoryStatus(result["status"]),
        files_modified=[c["file_path"] for c in result.get("applied_changes", [])],
        tests_passed=result.get("tests_passed", 0),
        tests_failed=result.get("tests_failed", 0),
        validation_score=1.0 - result.get("new_distance", 1.0),
        error_message=result.get("error_message"),
        old_distance=result.get("old_distance", 1.0),
        new_distance=result.get("new_distance", 1.0)
    )
