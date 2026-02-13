"""
Playwright tests for the LangGraph Studio UI.
"""

import pytest
from playwright.sync_api import Page, expect, sync_playwright
import time


BASE_URL = "http://localhost:8810"


@pytest.fixture(scope="module")
def browser():
    """Create a browser instance for all tests."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    """Create a new page for each test."""
    context = browser.new_context()
    page = context.new_page()
    yield page
    context.close()


class TestStudioUIBasics:
    """Test basic UI functionality."""

    def test_page_loads(self, page: Page):
        """Test that the main page loads successfully."""
        page.goto(BASE_URL)

        # Check title
        expect(page).to_have_title("LangGraph Studio")

        # Check header is visible
        header = page.locator(".header")
        expect(header).to_be_visible()
        expect(header.locator(".logo")).to_contain_text("LangGraph Studio")

    def test_connection_status(self, page: Page):
        """Test that connection status is shown."""
        page.goto(BASE_URL)

        # Wait for health check
        page.wait_for_timeout(2000)

        # Check status indicator
        status_text = page.locator("#statusText")
        expect(status_text).to_be_visible()
        # Should show "Connected" if LangGraph API is running
        expect(status_text).to_have_text("Connected")

    def test_sidebar_shows_workflows(self, page: Page):
        """Test that the sidebar shows all three workflows."""
        page.goto(BASE_URL)

        # Wait for graphs to load
        page.wait_for_timeout(1000)

        # Check sidebar
        sidebar = page.locator(".sidebar")
        expect(sidebar).to_be_visible()

        # Check workflow list
        workflow_items = page.locator(".workflow-item")
        expect(workflow_items).to_have_count(3)

        # Check workflow names
        expect(page.locator(".workflow-item h3")).to_contain_text([
            "Migration Orchestrator",
            "Impact Analysis",
            "Entry Point Tracer"
        ])


class TestWorkflowSelection:
    """Test workflow selection functionality."""

    def test_select_migration_orchestrator(self, page: Page):
        """Test selecting the Migration Orchestrator workflow."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click on Migration Orchestrator
        page.locator(".workflow-item", has_text="Migration Orchestrator").click()

        # Wait for graph to render
        page.wait_for_timeout(1000)

        # Check that mermaid diagram is rendered
        mermaid = page.locator(".mermaid")
        expect(mermaid).to_be_visible()

    def test_select_impact_analysis(self, page: Page):
        """Test selecting the Impact Analysis workflow."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click on Impact Analysis
        page.locator(".workflow-item", has_text="Impact Analysis").click()
        page.wait_for_timeout(1000)

        # Check mermaid diagram is rendered
        expect(page.locator(".mermaid")).to_be_visible()

    def test_select_entry_point_tracer(self, page: Page):
        """Test selecting the Entry Point Tracer workflow."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click on Entry Point Tracer
        page.locator(".workflow-item", has_text="Entry Point Tracer").click()
        page.wait_for_timeout(1000)

        # Check mermaid diagram is rendered
        expect(page.locator(".mermaid")).to_be_visible()

    def test_workflow_selection_updates_form(self, page: Page):
        """Test that selecting a workflow updates the input form."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Initially, form should show empty state
        input_form = page.locator("#inputForm")
        expect(input_form).to_contain_text("Select a workflow")

        # Select Migration Orchestrator
        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Form should now show input fields
        expect(page.locator("#migration_name")).to_be_visible()
        expect(page.locator("#legacy_node_ids")).to_be_visible()
        expect(page.locator("#target_node_id")).to_be_visible()

        # Select Impact Analysis
        page.locator(".workflow-item", has_text="Impact Analysis").click()
        page.wait_for_timeout(500)

        # Form should update
        expect(page.locator("#target_identifier")).to_be_visible()

    def test_selected_workflow_highlighted(self, page: Page):
        """Test that selected workflow is highlighted in sidebar."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click on Impact Analysis
        impact_item = page.locator(".workflow-item", has_text="Impact Analysis")
        impact_item.click()
        page.wait_for_timeout(500)

        # Check that it has 'selected' class
        expect(impact_item).to_have_class("workflow-item selected")


class TestInputForms:
    """Test input form functionality."""

    def test_migration_orchestrator_form_fields(self, page: Page):
        """Test Migration Orchestrator form has correct fields."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Check all fields exist
        expect(page.locator("#migration_name")).to_be_visible()
        expect(page.locator("#legacy_node_ids")).to_be_visible()
        expect(page.locator("#target_node_id")).to_be_visible()

        # Check labels contain field names
        expect(page.locator(".form-label").first).to_contain_text("migration_name")

        # Check run button
        expect(page.locator("#runBtn")).to_contain_text("Run Workflow")

    def test_impact_analysis_form_fields(self, page: Page):
        """Test Impact Analysis form has correct fields."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Impact Analysis").click()
        page.wait_for_timeout(500)

        # Check fields
        expect(page.locator("#target_identifier")).to_be_visible()
        expect(page.locator("#change_description")).to_be_visible()

    def test_entry_point_tracer_form_fields(self, page: Page):
        """Test Entry Point Tracer form has correct fields."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Entry Point Tracer").click()
        page.wait_for_timeout(500)

        # Check fields
        expect(page.locator("#entry_point")).to_be_visible()

    def test_form_input_works(self, page: Page):
        """Test that form inputs accept text."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Impact Analysis").click()
        page.wait_for_timeout(500)

        # Fill in form
        page.locator("#target_identifier").fill("UserService.createUser")
        page.locator("#change_description").fill("Adding validation")

        # Verify values
        expect(page.locator("#target_identifier")).to_have_value("UserService.createUser")
        expect(page.locator("#change_description")).to_have_value("Adding validation")

    def test_required_field_validation(self, page: Page):
        """Test that required fields show validation errors."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Click run without filling required fields
        page.locator("#runBtn").click()
        page.wait_for_timeout(500)

        # Check for error styling on required fields
        expect(page.locator("#migration_name")).to_have_class("form-input error")
        # All 3 required fields should show error messages
        error_msgs = page.locator(".form-error")
        expect(error_msgs).to_have_count(3)
        expect(error_msgs.first).to_have_text("Required")

    def test_required_field_asterisk(self, page: Page):
        """Test that required fields have asterisk indicator."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Check for required indicator
        required_indicator = page.locator(".form-label .required").first
        expect(required_indicator).to_be_visible()
        expect(required_indicator).to_have_text("*")


class TestGraphVisualization:
    """Test graph visualization functionality."""

    def test_mermaid_renders_svg(self, page: Page):
        """Test that Mermaid renders an SVG diagram."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(2000)  # Give mermaid time to render

        # Check for SVG in mermaid container
        svg = page.locator(".mermaid svg")
        expect(svg).to_be_visible()

    def test_graph_shows_nodes(self, page: Page):
        """Test that graph shows workflow nodes."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Impact Analysis").click()
        page.wait_for_timeout(2000)

        # Check that SVG contains node elements (use innerHTML since SVG doesn't support innerText)
        svg_html = page.locator(".mermaid").inner_html()
        assert "Identify Target" in svg_html or "identify" in svg_html.lower()

    def test_empty_state_before_selection(self, page: Page):
        """Test that empty state is shown before workflow selection."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Check for empty state
        empty_state = page.locator("#graphEmpty")
        expect(empty_state).to_be_visible()
        expect(empty_state).to_contain_text("Select a workflow")


class TestZoomControls:
    """Test zoom/pan controls for graph."""

    def test_zoom_controls_exist(self, page: Page):
        """Test that zoom controls are visible."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Check zoom controls
        zoom_controls = page.locator(".graph-zoom-controls")
        expect(zoom_controls).to_be_visible()

        # Check individual buttons
        expect(page.locator(".zoom-btn")).to_have_count(3)

    def test_zoom_in_button(self, page: Page):
        """Test zoom in button has correct label."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        zoom_in_btn = page.locator(".zoom-btn").first
        expect(zoom_in_btn).to_have_text("+")

    def test_zoom_out_button(self, page: Page):
        """Test zoom out button has correct label."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        zoom_out_btn = page.locator(".zoom-btn").nth(1)
        expect(zoom_out_btn).to_have_text("−")

    def test_reset_zoom_button(self, page: Page):
        """Test reset zoom button has correct label."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        reset_btn = page.locator(".zoom-btn").nth(2)
        expect(reset_btn).to_have_text("⊙")


class TestThemeToggle:
    """Test dark/light theme toggle."""

    def test_theme_toggle_button_exists(self, page: Page):
        """Test that theme toggle button exists."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Theme toggle button with themeIcon
        theme_btn = page.locator("#themeIcon")
        expect(theme_btn).to_have_count(1)

    def test_default_theme_is_dark(self, page: Page):
        """Test that default theme is dark."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Check data-theme attribute
        theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        assert theme == "dark"

    def test_theme_toggle_changes_theme(self, page: Page):
        """Test that clicking theme toggle changes theme."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click theme toggle
        page.locator("button:has(#themeIcon)").click()
        page.wait_for_timeout(500)

        # Check theme changed to light
        theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        assert theme == "light"

        # Click again to go back to dark
        page.locator("button:has(#themeIcon)").click()
        page.wait_for_timeout(500)

        theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        assert theme == "dark"


class TestPresets:
    """Test input presets functionality."""

    def test_presets_dropdown_exists(self, page: Page):
        """Test that presets dropdown exists when workflow selected."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Check presets button
        presets_btn = page.locator(".presets-btn")
        expect(presets_btn).to_be_visible()
        expect(presets_btn).to_contain_text("Load preset")

    def test_presets_dropdown_opens(self, page: Page):
        """Test that clicking presets button opens dropdown."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        # Click presets button
        page.locator(".presets-btn").click()
        page.wait_for_timeout(300)

        # Check menu is open
        presets_menu = page.locator("#presetsMenu")
        expect(presets_menu).to_have_class("presets-menu open")

    def test_preset_items_exist(self, page: Page):
        """Test that preset items are shown in dropdown."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        page.locator(".presets-btn").click()
        page.wait_for_timeout(300)

        # Check preset items
        preset_items = page.locator(".preset-item")
        expect(preset_items).to_have_count(2)

    def test_selecting_preset_fills_form(self, page: Page):
        """Test that selecting a preset fills form fields."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(500)

        page.locator(".presets-btn").click()
        page.wait_for_timeout(300)

        # Click first preset
        page.locator(".preset-item").first.click()
        page.wait_for_timeout(300)

        # Check form is filled
        expect(page.locator("#migration_name")).to_have_value("user-service-migration")
        expect(page.locator("#legacy_node_ids")).to_have_value("101,102,103")
        expect(page.locator("#target_node_id")).to_have_value("200")


class TestHistoryPanel:
    """Test run history panel functionality."""

    def test_history_section_exists(self, page: Page):
        """Test that history section exists in sidebar."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        history_list = page.locator("#historyList")
        expect(history_list).to_be_visible()

    def test_history_section_title(self, page: Page):
        """Test that history section has correct title."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        section_title = page.locator("#threadSection .section-title")
        expect(section_title).to_have_text("Recent Runs")

    def test_clear_history_button_exists(self, page: Page):
        """Test that clear history button exists."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        clear_btn = page.locator("#threadSection .btn-outline")
        expect(clear_btn).to_be_visible()
        expect(clear_btn).to_have_text("Clear")


class TestOutputTabs:
    """Test output tabs functionality."""

    def test_tabs_exist(self, page: Page):
        """Test that output tabs exist."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Tabs exist in the DOM
        tabs = page.locator(".tabs .tab")
        expect(tabs).to_have_count(3)

    def test_input_tab_active_by_default(self, page: Page):
        """Test that input tab is active by default."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        input_tab = page.locator(".tab[data-tab='input']")
        expect(input_tab).to_have_class("tab active")

    def test_tab_labels(self, page: Page):
        """Test that tabs have correct labels."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        expect(page.locator(".tab[data-tab='input']")).to_have_text("Input")
        expect(page.locator(".tab[data-tab='output']")).to_have_text("Output")
        expect(page.locator(".tab[data-tab='logs']")).to_have_text("Logs")

    def test_clicking_tab_switches_content(self, page: Page):
        """Test that clicking a tab switches the content."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click output tab
        page.locator(".tab[data-tab='output']").click()
        page.wait_for_timeout(300)

        # Check output tab is now active
        expect(page.locator(".tab[data-tab='output']")).to_have_class("tab active")
        expect(page.locator("#outputTab")).to_have_class("tab-content active")


class TestHumanReview:
    """Test human-in-the-loop review UI."""

    def test_human_review_hidden_initially(self, page: Page):
        """Test that human review panel is hidden by default."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        human_review = page.locator("#humanReview")
        # Check style instead of visibility since it uses display:none
        expect(human_review).to_have_attribute("style", "display: none;")

    def test_human_review_has_buttons(self, page: Page):
        """Test that human review panel has approve/reject buttons."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        approve_btn = page.locator("#humanReview .btn-success")
        reject_btn = page.locator("#humanReview .btn-danger")

        expect(approve_btn).to_contain_text("Approve")
        expect(reject_btn).to_contain_text("Reject")

    def test_human_review_feedback_textarea(self, page: Page):
        """Test that human review panel has feedback textarea."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Feedback textarea exists in the DOM (hidden when review panel is hidden)
        feedback = page.locator("#humanFeedback")
        expect(feedback).to_have_count(1)
        expect(feedback).to_have_attribute("placeholder", "Optional feedback...")


class TestOutputActions:
    """Test output action buttons."""

    def test_copy_button_exists(self, page: Page):
        """Test that copy button exists in output section."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Copy button exists in output actions
        copy_btn = page.locator(".output-actions button", has_text="Copy")
        expect(copy_btn).to_have_count(1)

    def test_export_button_exists(self, page: Page):
        """Test that export button exists in output section."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Export button exists in output actions
        export_btn = page.locator(".output-actions button", has_text="Export")
        expect(export_btn).to_have_count(1)


class TestKeyboardShortcuts:
    """Test keyboard shortcuts functionality."""

    def test_shortcuts_modal_exists(self, page: Page):
        """Test that shortcuts modal exists in DOM."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        shortcuts_modal = page.locator("#shortcutsModal")
        expect(shortcuts_modal).to_have_count(1)

    def test_shortcuts_modal_hidden_initially(self, page: Page):
        """Test that shortcuts modal is hidden by default."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        shortcuts_modal = page.locator("#shortcutsModal")
        # Modal should not have 'open' class
        expect(shortcuts_modal).not_to_have_class("modal-overlay open")

    def test_question_mark_shows_shortcuts(self, page: Page):
        """Test that pressing ? shows shortcuts modal."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Press ? key
        page.keyboard.press("Shift+?")
        page.wait_for_timeout(300)

        # Modal should be visible
        shortcuts_modal = page.locator("#shortcutsModal")
        expect(shortcuts_modal).to_have_class("modal-overlay open")

    def test_escape_closes_modal(self, page: Page):
        """Test that pressing Escape closes shortcuts modal."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Open modal first
        page.keyboard.press("Shift+?")
        page.wait_for_timeout(300)

        # Press Escape
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)

        # Modal should be hidden
        shortcuts_modal = page.locator("#shortcutsModal")
        expect(shortcuts_modal).not_to_have_class("modal-overlay open")

    def test_t_toggles_theme(self, page: Page):
        """Test that pressing T toggles theme."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Initial theme is dark
        theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        assert theme == "dark"

        # Press T
        page.keyboard.press("t")
        page.wait_for_timeout(300)

        # Theme should be light
        theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
        assert theme == "light"

    def test_number_keys_select_workflow(self, page: Page):
        """Test that number keys 1-3 select workflows."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Press 1 to select first workflow
        page.keyboard.press("1")
        page.wait_for_timeout(500)

        # First workflow should be selected
        first_item = page.locator(".workflow-item").first
        expect(first_item).to_have_class("workflow-item selected")

        # Press 2 to select second workflow
        page.keyboard.press("2")
        page.wait_for_timeout(500)

        # Second workflow should be selected
        second_item = page.locator(".workflow-item").nth(1)
        expect(second_item).to_have_class("workflow-item selected")


class TestPanelControls:
    """Test resizable/collapsible panels."""

    def test_sidebar_collapse_button_exists(self, page: Page):
        """Test that sidebar has collapse button."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        collapse_btn = page.locator("#sidebar .collapse-btn")
        expect(collapse_btn).to_be_visible()

    def test_right_panel_collapse_button_exists(self, page: Page):
        """Test that right panel has collapse button."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        collapse_btn = page.locator("#rightPanel .collapse-btn")
        expect(collapse_btn).to_be_visible()

    def test_sidebar_can_be_collapsed(self, page: Page):
        """Test that sidebar can be collapsed."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        # Click collapse button
        page.locator("#sidebar .collapse-btn").click()
        page.wait_for_timeout(300)

        # Sidebar should have collapsed class
        sidebar = page.locator("#sidebar")
        expect(sidebar).to_have_class("panel sidebar collapsed")

    def test_resizer_exists(self, page: Page):
        """Test that resizer elements exist."""
        page.goto(BASE_URL)
        page.wait_for_timeout(1000)

        left_resizer = page.locator("#leftResizer")
        right_resizer = page.locator("#rightResizer")

        expect(left_resizer).to_have_count(1)
        expect(right_resizer).to_have_count(1)


class TestAPIEndpoints:
    """Test API endpoints via the UI."""

    def test_health_endpoint(self, page: Page):
        """Test the health API endpoint."""
        response = page.request.get(f"{BASE_URL}/api/health")
        assert response.ok
        data = response.json()
        assert data["status"] == "healthy"

    def test_graphs_endpoint(self, page: Page):
        """Test the graphs API endpoint."""
        response = page.request.get(f"{BASE_URL}/api/graphs")
        assert response.ok
        data = response.json()
        assert "migration_orchestrator" in data
        assert "impact_analysis" in data
        assert "entry_point_tracer" in data

    def test_single_graph_endpoint(self, page: Page):
        """Test getting a single graph."""
        response = page.request.get(f"{BASE_URL}/api/graphs/impact_analysis")
        assert response.ok
        data = response.json()
        assert data["name"] == "Impact Analysis"
        assert "nodes" in data
        assert "edges" in data

    def test_history_endpoint(self, page: Page):
        """Test the history API endpoint."""
        response = page.request.get(f"{BASE_URL}/api/history")
        assert response.ok
        data = response.json()
        assert isinstance(data, list)

    def test_threads_endpoint(self, page: Page):
        """Test the threads API endpoint."""
        response = page.request.get(f"{BASE_URL}/api/threads")
        assert response.ok
        data = response.json()
        assert isinstance(data, list)

    def test_presets_endpoint(self, page: Page):
        """Test the presets API endpoint."""
        response = page.request.get(f"{BASE_URL}/api/presets/migration_orchestrator")
        assert response.ok
        data = response.json()
        assert "builtin" in data
        assert "user" in data
        assert len(data["builtin"]) == 2

    def test_graph_has_node_descriptions(self, page: Page):
        """Test that graph nodes include descriptions."""
        response = page.request.get(f"{BASE_URL}/api/graphs/migration_orchestrator")
        assert response.ok
        data = response.json()
        # Check that nodes have descriptions
        for node in data["nodes"]:
            assert "description" in node
            assert len(node["description"]) > 0


class TestResponsiveness:
    """Test UI responsiveness and visual elements."""

    def test_dark_theme_applied(self, page: Page):
        """Test that dark theme is applied."""
        page.goto(BASE_URL)

        # Check body background color (should be dark)
        body_bg = page.evaluate("getComputedStyle(document.body).backgroundColor")
        # Dark theme should have low RGB values - #0f0f17 = rgb(15, 15, 23)
        assert "15" in body_bg or "0f" in body_bg.lower()

    def test_no_console_errors(self, page: Page):
        """Test that there are no JavaScript console errors."""
        errors = []
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

        page.goto(BASE_URL)
        page.wait_for_timeout(2000)

        # Select a workflow to trigger more JS
        page.locator(".workflow-item", has_text="Migration Orchestrator").click()
        page.wait_for_timeout(2000)

        # Filter out known benign errors
        real_errors = [e for e in errors if "favicon" not in e.lower()]
        assert len(real_errors) == 0, f"Console errors found: {real_errors}"

    def test_header_fixed(self, page: Page):
        """Test that header is fixed positioned."""
        page.goto(BASE_URL)

        header_position = page.evaluate("getComputedStyle(document.querySelector('.header')).position")
        assert header_position == "fixed"

    def test_logo_icon_gradient(self, page: Page):
        """Test that logo icon has gradient background."""
        page.goto(BASE_URL)

        logo_bg = page.evaluate("getComputedStyle(document.querySelector('.logo-icon')).backgroundImage")
        assert "gradient" in logo_bg


def run_quick_test():
    """Run a quick manual test to check basic functionality."""
    print("Running quick UI test...")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            # Test 1: Page loads
            print("  1. Testing page load...", end=" ")
            page.goto(BASE_URL)
            assert "LangGraph Studio" in page.title()
            print("OK")

            # Test 2: Workflows visible
            print("  2. Testing workflows visible...", end=" ")
            page.wait_for_timeout(1000)
            items = page.locator(".workflow-item").count()
            assert items == 3, f"Expected 3 workflows, got {items}"
            print("OK")

            # Test 3: Can select workflow
            print("  3. Testing workflow selection...", end=" ")
            page.locator(".workflow-item", has_text="Impact Analysis").click()
            page.wait_for_timeout(1000)
            selected = page.locator(".workflow-item.selected").count()
            assert selected == 1
            print("OK")

            # Test 4: Graph renders
            print("  4. Testing graph rendering...", end=" ")
            page.wait_for_timeout(1500)
            svg_count = page.locator(".mermaid svg").count()
            assert svg_count > 0, "No SVG rendered"
            print("OK")

            # Test 5: Form shows
            print("  5. Testing input form...", end=" ")
            input_field = page.locator("#target_identifier")
            assert input_field.is_visible()
            input_field.fill("test_value")
            assert input_field.input_value() == "test_value"
            print("OK")

            # Test 6: Connection status
            print("  6. Testing connection status...", end=" ")
            status = page.locator("#statusText").text_content()
            assert status == "Connected", f"Status is '{status}'"
            print("OK")

            # Test 7: History panel
            print("  7. Testing history panel...", end=" ")
            history_list = page.locator("#historyList")
            assert history_list.is_visible()
            print("OK")

            # Test 8: Output tabs
            print("  8. Testing output tabs...", end=" ")
            tabs = page.locator(".tabs .tab").count()
            assert tabs == 3, f"Expected 3 tabs, got {tabs}"
            print("OK")

            # Test 9: Validation
            print("  9. Testing form validation...", end=" ")
            page.locator(".workflow-item", has_text="Migration Orchestrator").click()
            page.wait_for_timeout(500)
            page.locator("#runBtn").click()
            page.wait_for_timeout(500)
            error_msg = page.locator(".form-error")
            assert error_msg.count() > 0
            print("OK")

            # Test 10: Presets
            print("  10. Testing presets...", end=" ")
            presets_btn = page.locator(".presets-btn")
            assert presets_btn.is_visible()
            presets_btn.click()
            page.wait_for_timeout(300)
            preset_items = page.locator(".preset-item").count()
            assert preset_items == 2, f"Expected 2 presets, got {preset_items}"
            print("OK")

            # Test 11: Theme toggle
            print("  11. Testing theme toggle...", end=" ")
            theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
            assert theme == "dark"
            page.keyboard.press("t")
            page.wait_for_timeout(300)
            theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
            assert theme == "light"
            print("OK")

            # Test 12: Zoom controls
            print("  12. Testing zoom controls...", end=" ")
            zoom_btns = page.locator(".zoom-btn").count()
            assert zoom_btns == 3, f"Expected 3 zoom buttons, got {zoom_btns}"
            print("OK")

            print("\nAll quick tests passed!")
            return True

        except Exception as e:
            print(f"FAILED: {e}")
            return False

        finally:
            browser.close()


if __name__ == "__main__":
    run_quick_test()
