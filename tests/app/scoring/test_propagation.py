"""Numeric acceptance journeys through real controls, stores and rendered tables.

Model A starts with B1=.5, B2=.3, B3=.9, Alpha=.4, Beta=.9,
overall=.65. All expected values below are independent of production scoring.
"""

from __future__ import annotations

import re

from conftest import set_model_visible
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect
import pytest

from ml_peg.app.utils import browser_profiling

A = "mace-mp-0a"
B = "mace-mp-0b3"
# Absent from B2, so its B2 cell is NaN while every other model's is a score
D = "mace-omat-0"


def test_profiler_edits_clientside_settings(ready_page, page_errors):
    """Profiling waits for committed settings and their full score propagation."""
    page = ready_page
    visit(page, "/category/alpha")
    browser_profiling.edit(page, '[id="B1-table-M1-input"]')
    stored_score(page, "B1-table", (0.8 * 1.1 + 0.2) / 2.1)
    browser_profiling.edit(page, '[id="B1-table-M1-bad-threshold"]')
    stored_score(page, "B1-table", ((1 - 2 / 10.1) * 1.1 + 0.2) / 2.1)


def visit(page, path):
    """Use SPA navigation, retaining the same browser session."""
    page.locator(f'#sidebar-nav a[href="{path}"]').first.click()
    expect(page.locator("#page-content h1").first).to_be_visible()


def edit(page, field, value):
    """Commit a numeric edit through its real control."""
    control = page.locator(f'[id="{field}"]')
    control.fill(str(value))
    control.press("Enter")


def score(page, table, expected, model=A):
    """Wait for the named model's rendered score, allowing display rounding."""
    try:
        _wait_rendered_score(page, table, expected, model)
    except PlaywrightTimeoutError:
        state = page.evaluate(
            """table => ({
                selected: sessionStorage.getItem('selected-models-store'),
                computed: sessionStorage.getItem(table + '-computed-store'),
                rendered: document.getElementById(table)?.innerText
            })""",
            table,
        )
        pytest.fail(f"Expected {table}/{model}={expected}; state: {state}")


def _wait_rendered_score(page, table, expected, model):
    """Wait for a rendered score, separate from failure diagnostics."""
    page.wait_for_function(
        """([table, model, expected]) => {
        const rows = document.querySelectorAll(`[id="${table}"] tbody tr`);
        const row = [...rows].find(r =>
            r.querySelector('[data-dash-column="MLIP"]')?.textContent.trim() === model);
        const text = row?.querySelector('[data-dash-column="Score"]')
            ?.textContent.trim();
        return text && Math.abs(Number(text) - expected) < 0.00051;
    }""",
        arg=[table, model, expected],
        timeout=15000,
    )


def stored_score(page, table, expected, model=A):
    """Check full precision in the Store even when the table is unmounted."""
    try:
        _wait_stored_score(page, table, expected, model)
    except PlaywrightTimeoutError:
        pytest.fail(
            f"Expected {table}/{model}={expected}; stores: "
            f"{page.evaluate('() => ({...sessionStorage})')}"
        )


def _wait_stored_score(page, table, expected, model):
    """Wait for the full precision store value."""
    page.wait_for_function(
        """([table, model, expected]) => {
        const rows = JSON.parse(
            sessionStorage.getItem(table + '-computed-store') || 'null');
        const row = rows?.find(r => r.MLIP === model);
        return row && typeof row.Score === 'number'
            && Math.abs(row.Score - expected) < 1e-10;
    }""",
        arg=[table, model, expected],
        timeout=15000,
    )


def chain(page, benchmark, category, overall):
    """Verify both group branches before visiting their pages."""
    for table, value in [
        ("B1-table", benchmark),
        ("Alpha-summary-table", category),
        ("mace-polar-1-test-suite-summary-table", benchmark),
        ("mace-multihead-test-suite-summary-table", category),
    ]:
        stored_score(page, table, value)
    visit(page, "/")
    score(page, "summary-table", overall)
    score(page, "test-suite-summary-table", (benchmark + category + 0.9) / 3)
    visit(page, "/category/alpha")
    score(page, "B1-table", benchmark)
    score(page, "Alpha-summary-table", category)
    visit(page, "/test-suite/mace-polar-1")
    score(page, "B1-table", benchmark)
    score(page, "mace-polar-1-test-suite-summary-table", benchmark)


def test_weight_threshold_and_navigation(ready_page, page_errors):
    """Exact values propagate in both directions between category/test-suite views."""
    page = ready_page
    score(page, "summary-table", 0.65)
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    edit(page, "B1-table-M1-input", 3)
    chain(page, 0.65, 0.475, 0.6875)
    edit(page, "B1-table-M1-bad-threshold", 20)
    chain(page, 0.725, 0.5125, 0.70625)
    expect(page.locator('[id="B1-table-M1-input"]')).to_have_value("3")
    expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("20")
    page.locator(".mlpeg-bench-header").first.click()
    expect(page.locator("#B1-table")).to_have_count(0)
    page.locator(".mlpeg-bench-header").first.click()
    score(page, "B1-table", 0.725)
    page.reload()
    score(page, "B1-table", 0.725)


def test_multiple_edits_and_resets(ready_page, page_errors):
    """Multiple settled edits survive and independent resets restore defaults."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    score(page, "B1-table", 0.65)
    edit(page, "B1-table-M2-input", 2)
    score(page, "B1-table", 0.56)
    edit(page, "B1-table-M1-bad-threshold", 20)
    score(page, "B1-table", 0.62)
    edit(page, "B1-table-M2-bad-threshold", 20)
    chain(page, 0.78, 0.54, 0.72)
    page.locator("#B1-table-reset-button").click()
    chain(page, 0.75, 0.525, 0.7125)
    page.locator("#B1-table-reset-thresholds-button").click()
    chain(page, 0.5, 0.4, 0.65)


def test_hidden_model_receives_edits(ready_page, page_errors):
    """Visibility affects rendered rows, not the complete scoring state."""
    page = ready_page
    score(page, "summary-table", 0.65)
    set_model_visible(page, A, False)
    expect(
        page.locator('#summary-table td[data-dash-column="MLIP"]').get_by_text(
            A, exact=True
        )
    ).to_have_count(0)
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    stored_score(page, "B1-table", 0.65)
    stored_score(page, "B1-table", 0.45, B)
    visit(page, "/")
    set_model_visible(page, A, True)
    score(page, "summary-table", 0.6875)
    chain(page, 0.65, 0.475, 0.6875)


def test_independent_browser_sessions(ready_page, browser, app_url, page_errors):
    """Edits in one context must not affect a second context sharing the server."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    chain(page, 0.65, 0.475, 0.6875)
    with browser.new_context() as context:
        other = context.new_page()
        other.add_init_script(
            "localStorage.setItem('onboarding-state-store', "
            "JSON.stringify({completed:true}))"
        )
        other.goto(app_url)
        score(other, "summary-table", 0.65)
        visit(other, "/category/alpha")
        score(other, "B1-table", 0.5)
        edit(other, "B1-table-M1-input", 0)
        score(other, "B1-table", 0.2)
        score(page, "B1-table", 0.65)


@pytest.mark.parametrize("normalized", [False, True])
def test_display_options_preserve_scores(ready_page, page_errors, normalized):
    """Normalisation affects metric display, not any aggregate value."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    score(page, "B1-table", 0.65)
    if normalized:
        page.locator("#B1-table-normalized-toggle input").check()
    chain(page, 0.65, 0.475, 0.6875)


def test_group_weights_are_independent(ready_page, page_errors):
    """Category, test suite and overall weights have separate scopes."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "Alpha-summary-table-B1 Score-input", 3)
    score(page, "Alpha-summary-table", 0.45)
    visit(page, "/")
    score(page, "summary-table", 0.675)
    edit(page, "summary-table-Alpha Score-input", 3)
    score(page, "summary-table", 0.5625)
    visit(page, "/test-suite/mace-multihead")
    score(page, "mace-multihead-test-suite-summary-table", 0.4)
    edit(page, "mace-multihead-test-suite-summary-table-B1 Score-input", 3)
    score(page, "mace-multihead-test-suite-summary-table", 0.45)
    visit(page, "/")
    score(page, "summary-table", 0.5625)
    score(page, "test-suite-summary-table", (0.5 + 0.45 + 0.9) / 3)


def test_excluded_failure_can_reenter_summary(ready_page, page_errors):
    """A model with a failed benchmark becomes scoreable at zero group weight."""
    page = ready_page
    visit(page, "/category/alpha")
    # C has a valid B1 M1 but missing M2. Exclude that metric first.
    edit(page, "B1-table-M2-input", 0)
    score(page, "B1-table", 0.8, "mace-mpa-0")
    edit(page, "Alpha-summary-table-B2 Score-input", 0)
    score(page, "Alpha-summary-table", 0.8, "mace-mpa-0")
    visit(page, "/")
    score(page, "summary-table", 0.85, "mace-mpa-0")


def test_element_apply_waits_for_scores(ready_page, page_errors):
    """Apply must disable locally even if the server cannot respond yet."""
    page = ready_page
    visit(page, "/")
    page.locator("#element-filter-details summary").click()
    page.get_by_role("button", name="O", exact=True).click()
    held = []

    def hold_filter(route):
        """Hold one benchmark response and any server-side show request."""
        data = route.request.post_data_json
        if "element-filter.data" in data.get("changedPropIds", []) and (
            "B1-table-computed-store.data" in data["output"]
            or "element-filter-apply.disabled" in data["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", hold_filter)
    apply = page.locator("#element-filter-apply")
    apply.click()
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held
    expect(apply).to_be_disabled()
    for route, response in held:
        route.fulfill(response=response)
    score(page, "summary-table", 0.7)
    expect(apply).to_be_enabled()


def test_element_filter_round_trip(ready_page, page_errors):
    """Excluding B2's element changes scoring, then clearing restores edits."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    score(page, "B1-table", 0.65)
    visit(page, "/")
    page.locator("#element-filter-details summary").click()
    page.get_by_role("button", name="O", exact=True).click()
    page.locator("#element-filter-apply").click()
    score(page, "summary-table", 0.775)
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.65)
    score(page, "Alpha-summary-table", 0.65)
    visit(page, "/")
    page.locator("#element-filter-clear").click()
    page.locator("#element-filter-apply").click()
    chain(page, 0.65, 0.475, 0.6875)


def test_filtered_benchmark_stops_blocking_absent_model(ready_page, page_errors):
    """Emptying a benchmark must discard it for every model, not just those in it.

    D is absent from B2, so its B2 cell is NaN while A's and B's hold scores:
    D rightly has no Alpha or overall score. Filtering out B2's element leaves
    the column with nothing for anybody, so it stops counting for everyone, and
    D scores on B1 alone exactly as A does.
    """
    page = ready_page
    visit(page, "/category/alpha")
    expect(
        page.locator('[id="Alpha-summary-table"] tbody tr', has_text=D).locator(
            '[data-dash-column="Score"]'
        )
    ).to_have_text("NaN")

    visit(page, "/")
    page.locator("#element-filter-details summary").click()
    page.get_by_role("button", name="O", exact=True).click()
    page.locator("#element-filter-apply").click()

    score(page, "summary-table", 0.7, D)
    score(page, "summary-table", 0.7, A)
    visit(page, "/category/alpha")
    score(page, "Alpha-summary-table", 0.5, D)


def test_edits_while_element_filter_active(ready_page, page_errors):
    """Filtered scores propagate new settings and clearing retains those edits."""
    page = ready_page
    score(page, "summary-table", 0.65)
    page.locator("#element-filter-details summary").click()
    page.get_by_role("button", name="O", exact=True).click()
    page.locator("#element-filter-apply").click()
    score(page, "summary-table", 0.7)
    visit(page, "/category/alpha")
    score(page, "Alpha-summary-table", 0.5)
    edit(page, "B1-table-M1-input", 3)
    score(page, "B1-table", 0.65)
    edit(page, "B1-table-M1-bad-threshold", 20)
    score(page, "B1-table", 0.725)
    stored_score(page, "Alpha-summary-table", 0.725)
    stored_score(page, "mace-multihead-test-suite-summary-table", 0.725)
    stored_score(page, "mace-polar-1-test-suite-summary-table", 0.725)
    visit(page, "/")
    score(page, "summary-table", 0.8125)
    page.locator("#element-filter-clear").click()
    page.locator("#element-filter-apply").click()
    chain(page, 0.725, 0.5125, 0.70625)


def test_repeated_default_resets_preserve_scores(ready_page, page_errors):
    """Resetting defaults repeatedly leaves controls and downstream scores intact."""
    page = ready_page
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    for _ in range(2):
        page.locator("#B1-table-reset-button").click()
        page.locator("#B1-table-reset-thresholds-button").click()
        chain(page, 0.5, 0.4, 0.65)
        expect(page.locator('[id="B1-table-M1-input"]')).to_have_value("1")
        expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("10")


@pytest.mark.parametrize(
    "field,button,default",
    [
        ("B1-table-M1-input", "B1-table-reset-button", "1"),
        ("B1-table-M1-bad-threshold", "B1-table-reset-thresholds-button", "10"),
    ],
)
def test_reset_pending_edit(ready_page, page_errors, field, button, default):
    """Reset restores an edited control before its debounced value is stored."""
    page = ready_page
    visit(page, "/category/alpha")
    control = page.locator(f'[id="{field}"]')
    expect(control).to_have_value(default)
    control.fill("7")
    page.locator(f"#{button}").click()
    expect(control).to_have_value(default)
    score(page, "B1-table", 0.5)


def test_global_weights_sync_and_propagate(ready_page, page_errors):
    """Central edits reach hidden pages, local edits sync back, and resets agree."""
    page = ready_page
    score(page, "summary-table", 0.65)
    page.locator("#global-weights > summary").click()
    category = page.locator(".mlpeg-global-weight-category").filter(
        has=page.locator('label[for="global-summary-table-Alpha Score-input"]')
    )
    category.locator("summary").click()
    expect(
        category.locator('label[for="global-Alpha-summary-table-B1 Score-input"]')
    ).to_have_text("B1 References: PBE+D3, r2SCAN-3c")
    edit(page, "global-Alpha-summary-table-B1 Score-input", 3)
    stored_score(page, "Alpha-summary-table", 0.45)
    score(page, "summary-table", 0.675)
    edit(page, "global-summary-table-Alpha Score-input", 3)
    score(page, "summary-table", 0.5625)
    expect(page.locator('[id="summary-table-Alpha Score-input"]')).to_have_value("3")
    visit(page, "/category/alpha")
    expect(page.locator('[id="Alpha-summary-table-B1 Score-input"]')).to_have_value("3")
    score(page, "Alpha-summary-table", 0.45)
    edit(page, "Alpha-summary-table-B1 Score-input", 1)
    stored_score(page, "Alpha-summary-table", 0.4)
    expect(
        page.locator('[id="global-Alpha-summary-table-B1 Score-input"]')
    ).to_have_value("1")
    stored_score(page, "Alpha-summary-table", 0.4)
    edit(page, "global-Alpha-summary-table-B1 Score-input", 0)
    stored_score(page, "Alpha-summary-table", 0.3)
    page.locator('[id="global-Alpha-summary-table-reset"]').click()
    expect(page.locator('[id="Alpha-summary-table-B1 Score-input"]')).to_have_value("1")
    stored_score(page, "Alpha-summary-table", 0.4)
    page.locator("#global-category-weights-reset").click()
    visit(page, "/")
    score(page, "summary-table", 0.65)


def test_global_weights_presets_and_reload(ready_page, page_errors):
    """Presets and persisted weights populate both central and local controls."""
    page = ready_page
    score(page, "summary-table", 0.65)
    page.get_by_text("Weight presets", exact=True).click()
    page.get_by_role("button", name="Test Beta", exact=True).click()
    page.locator("#weight-preset-apply").click()
    page.wait_for_function(
        """() => JSON.parse(sessionStorage.getItem(
            'summary-table-weight-store'))['Alpha Score'] === 0"""
    )
    weights = page.evaluate(
        "JSON.parse(sessionStorage.getItem('summary-table-weight-store'))"
    )
    assert weights == {"Alpha Score": 0, "Beta Score": 1}
    value = "0"
    expect(page.locator('[id="global-summary-table-Alpha Score-input"]')).to_have_value(
        value
    )
    page.reload()
    expect(page.locator('[id="global-summary-table-Alpha Score-input"]')).to_have_value(
        value
    )
    expect(page.locator('[id="summary-table-Alpha Score-input"]')).to_have_value(value)
    page.get_by_text("Weight presets", exact=True).click()
    page.locator("#weight-preset-reset").click()
    expect(page.locator('[id="global-summary-table-Alpha Score-input"]')).to_have_value(
        "1"
    )
    score(page, "summary-table", 0.65)


@pytest.mark.parametrize("central", [False, True])
@pytest.mark.parametrize("commit", ["Enter", "Tab"])
def test_empty_weight_restores_stored_value(ready_page, page_errors, central, commit):
    """Empty edits restore the displayed weight without changing stored scores."""
    page = ready_page
    score(page, "summary-table", 0.65)
    page.locator("#global-weights > summary").click()
    prefix = "global-" if central else ""
    field = f"{prefix}summary-table-Alpha Score-input"
    edit(page, field, 3)
    score(page, "summary-table", 0.525)
    control = page.locator(f'[id="{field}"]')
    control.fill("")
    control.press(commit)
    expect(control).to_have_value("3")
    for other in ["", "global-"]:
        expect(
            page.locator(f'[id="{other}summary-table-Alpha Score-input"]')
        ).to_have_value("3")
    assert (
        page.evaluate(
            "JSON.parse(sessionStorage.getItem('summary-table-weight-store'))"
            "['Alpha Score']"
        )
        == 3
    )
    score(page, "summary-table", 0.525)


@pytest.mark.parametrize("panel_width", [320, 480])
def test_global_reset_remains_accessible_when_scrolled(ready_page, panel_width):
    """The category reset stays inside a scrolled panel and resets its weights."""
    page = ready_page
    page.locator("#global-weights > summary").click()
    edit(page, "global-summary-table-Alpha Score-input", 3)
    score(page, "summary-table", 0.525)
    panel = page.locator(".mlpeg-global-weights-body")
    # Constrain the fixture's short list to exercise overflow at both widths.
    panel.evaluate(
        """(el, width) => {
            el.style.width = width + 'px';
            el.style.maxHeight = '150px';
            el.scrollTop = el.scrollHeight;
        }""",
        panel_width,
    )
    assert panel.evaluate("el => el.scrollTop") > 0
    reset = page.locator("#global-category-weights-reset")
    bounds = panel.bounding_box()
    button = reset.bounding_box()
    assert bounds["y"] <= button["y"]
    assert button["y"] + button["height"] <= bounds["y"] + bounds["height"]
    assert bounds["x"] <= button["x"]
    assert button["x"] + button["width"] <= bounds["x"] + bounds["width"]
    reset.click()
    score(page, "summary-table", 0.65)


@pytest.mark.parametrize("kind", ["weight", "threshold"])
def test_overlapping_metric_edits(ready_page, page_errors, kind):
    """A slow first response must not overwrite a newer edit to another metric."""
    page = ready_page
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    suffix = "input" if kind == "weight" else "bad-threshold"
    first = f"B1-table-M1-{suffix}"
    second = f"B1-table-M2-{suffix}"
    held = []

    def delay_first(route):
        """Hold one completed response while the browser submits the second edit."""
        payload = route.request.post_data_json
        changed_store = (
            f"B1-table-{'weight' if kind == 'weight' else 'thresholds'}-store.data"
        )
        if (
            not held
            and changed_store in payload.get("changedPropIds", [])
            and "B1-table-computed-store.data" in payload["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", delay_first)
    edit(page, first, 3 if kind == "weight" else 20)
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held, "The first edit was not intercepted"
    edit(page, second, 2 if kind == "weight" else 20)
    expected = 0.56 if kind == "weight" else 0.75
    stored_score(page, "B1-table", expected)
    route, response = held[0]
    route.fulfill(response=response)
    page.unroute("**/_dash-update-component*", delay_first)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    chain(page, expected, (expected + 0.3) / 2, ((expected + 0.3) / 2 + 0.9) / 2)


@pytest.mark.parametrize("path", ["/", "/category/alpha", "/test-suite/mace-polar-1"])
@pytest.mark.parametrize("collapsed", [False, True])
def test_saved_settings_are_ready_at_direct_entry(
    page, app_url, page_errors, path, collapsed
):
    """Restored scores are fully propagated when the startup mask disappears."""
    from conftest import wait_for_app_ready

    page.add_init_script("""
        localStorage.setItem('onboarding-state-store', '{"completed":true}');
        sessionStorage.setItem('B1-table-weight-store', '{"M1":3,"M2":2}');
        sessionStorage.setItem('B1-table-thresholds-store', JSON.stringify({
            M1: {good: 0, bad: 20, unit: 'eV'},
            M2: {good: 0, bad: 10, unit: 'eV'}
        }));
    """)
    if collapsed:
        page.add_init_script(
            "localStorage.setItem('bench-expand-store', '\"collapsed\"')"
        )
    page.goto(app_url + path)
    wait_for_app_ready(page)
    # Read immediately, without waiting for values to eventually converge.
    actual = page.evaluate("""() => Object.fromEntries([
        'B1-table', 'Alpha-summary-table', 'summary-table',
        'mace-polar-1-test-suite-summary-table', 'test-suite-summary-table'
    ].map(id => [id, JSON.parse(sessionStorage.getItem(id + '-computed-store'))
        .find(row => row.MLIP === 'mace-mp-0a').Score]))""")
    assert actual == pytest.approx(
        {
            "B1-table": 0.62,
            "Alpha-summary-table": 0.46,
            "summary-table": 0.68,
            "mace-polar-1-test-suite-summary-table": 0.62,
            "test-suite-summary-table": 0.66,
        },
        abs=1e-10,
    )
    visit(page, "/category/alpha")
    if collapsed:
        page.locator(".mlpeg-bench-header").first.click()
    expect(page.locator('[id="B1-table-M1-input"]')).to_have_value("3")
    expect(page.locator('[id="B1-table-M2-input"]')).to_have_value("2")
    expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("20")


def test_control_restoration_is_local(ready_page, page_errors):
    """Restoring a control group never makes a server request for input values."""
    page = ready_page
    dependencies = page.request.get(page.url + "_dash-dependencies").json()
    restorers = [
        dep
        for dep in dependencies
        if any(
            item["id"].endswith(("-weight-store", "-thresholds-store"))
            for item in dep["inputs"]
        )
        and ("-input.value" in dep["output"] or "-threshold.value" in dep["output"])
    ]
    assert restorers
    assert all(dep["clientside_function"] for dep in restorers)
    # Both M1/M2 controls are restored together, including their four bounds.
    weights = [dep for dep in restorers if "B1-table-M1-input.value" in dep["output"]]
    thresholds = [
        dep for dep in restorers if "B1-table-M1-good-threshold.value" in dep["output"]
    ]
    assert len(weights) == len(thresholds) == 1
    assert "B1-table-M2-input.value" in weights[0]["output"]
    for metric in ("M1", "M2"):
        for field in ("good", "bad"):
            bound = f"B1-table-{metric}-{field}-threshold.value"
            assert bound in thresholds[0]["output"]


@pytest.mark.parametrize("kind", ["weight", "threshold"])
@pytest.mark.parametrize("action", ["replace", "reset"])
def test_latest_edit_wins_over_delayed_response(ready_page, page_errors, kind, action):
    """A delayed earlier response cannot undo a newer value or an explicit reset."""
    page = ready_page
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    field = "B1-table-M1-" + ("input" if kind == "weight" else "bad-threshold")
    if action == "reset":
        # Reset's target is the default score, so the table must hold a
        # different one first. Otherwise every assertion below is satisfied by
        # the starting state and the case cannot tell a working reset from a
        # reset that did nothing at all.
        # Distinct from the held edit below, so that edit is a real change.
        edit(page, field, 2 if kind == "weight" else 5)
        stored_score(page, "B1-table", 0.6 if kind == "weight" else 0.4)
        page.wait_for_function("""() =>
            Object.entries(window.store.getState().callbacks)
            .every(([key, value]) => ['stored', 'completed'].includes(key) ||
                (Array.isArray(value) && value.length === 0))""")
    held = []

    def delay_first(route):
        """Hold only the first committed edit, leaving subsequent requests runnable."""
        payload = route.request.post_data_json
        changed_store = (
            f"B1-table-{'weight' if kind == 'weight' else 'thresholds'}-store.data"
        )
        if (
            not held
            and changed_store in payload.get("changedPropIds", [])
            and "B1-table-computed-store.data" in payload["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", delay_first)
    edit(page, field, 3 if kind == "weight" else 20)
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held
    if action == "replace":
        edit(page, field, 4 if kind == "weight" else 30)
        expected = 0.68 if kind == "weight" else (1 - 2 / 30 + 0.2) / 2
    else:
        button = "reset-button" if kind == "weight" else "reset-thresholds-button"
        page.locator(f"#B1-table-{button}").click()
        expected = 0.5
    stored_score(page, "B1-table", expected)
    route, response = held[0]
    route.fulfill(response=response)
    page.unroute("**/_dash-update-component*", delay_first)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    chain(page, expected, (expected + 0.3) / 2, ((expected + 0.3) / 2 + 0.9) / 2)


@pytest.mark.parametrize(
    "group,path",
    [
        ("Alpha-summary-table", "/category/alpha"),
        ("mace-multihead-test-suite-summary-table", "/test-suite/mace-multihead"),
    ],
)
def test_group_weight_then_benchmark_edit(ready_page, page_errors, group, path):
    """A delayed group-weight response cannot replace newer benchmark scores."""
    page = ready_page
    visit(page, path)
    score(page, "B1-table", 0.5)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    held = []

    def delay_group(route):
        """Hold the group propagation response after a weight edit."""
        payload = route.request.post_data_json
        if (
            not held
            and group + "-weight-store.data" in payload.get("changedPropIds", [])
            and group + "-computed-store.data" in payload["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", delay_group)
    edit(page, group + "-B1 Score-input", 3)
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held
    edit(page, "B1-table-M1-input", 3)
    stored_score(page, group, 0.5625)
    route, response = held[0]
    route.fulfill(response=response)
    page.unroute("**/_dash-update-component*", delay_group)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    stored_score(page, group, 0.5625)
    score(page, group, 0.5625)


def test_settings_survive_interrupted_score_requests(ready_page, app_url):
    """A failed calculation response cannot lose edits, and reload recomputes them."""
    from conftest import wait_for_app_ready

    page = ready_page
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    aborted = []

    def abort_scores(route):
        """Fail every request, noting those that would have rescored the table."""
        payload = route.request.post_data_json or {}
        if "B1-table-computed-store.data" in payload.get("output", ""):
            aborted.append(payload)
        route.abort("failed")

    page.route("**/_dash-update-component*", abort_scores)
    edit(page, "B1-table-M1-input", 3)
    edit(page, "B1-table-M1-bad-threshold", 20)
    page.wait_for_function("""() =>
        JSON.parse(sessionStorage.getItem('B1-table-weight-store')).M1 === 3 &&
        JSON.parse(sessionStorage.getItem('B1-table-thresholds-store')).M1.bad === 20
    """)
    # Settings are saved in the browser, so the stores above would converge even
    # if no scoring request were ever made. Require a failed one, or this test
    # stops covering the interruption its name describes.
    for _ in range(50):
        if aborted:
            break
        page.wait_for_timeout(100)
    assert aborted, "No scoring request was attempted, so none was interrupted"
    page.unroute("**/_dash-update-component*", abort_scores)
    page.reload()
    wait_for_app_ready(page)
    chain(page, 0.725, 0.5125, 0.70625)


def test_consecutive_threshold_corrections_keep_the_previous_correction(
    ready_page, page_errors
):
    """Consecutive edits retain earlier corrections of the other bound."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-good-threshold", 12)
    expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("12.0001")
    edit(page, "B1-table-M1-good-threshold", 8)
    expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("12.0001")
    edit(page, "B1-table-M1-bad-threshold", 7)
    expect(page.locator('[id="B1-table-M1-good-threshold"]')).to_have_value("6.9999")
    chain(page, 0.6, 0.45, 0.675)


@pytest.mark.parametrize("seed", [101, 102, 103])
def test_rapid_edits_preserve_full_precision(ready_page, page_errors, seed):
    """Rapid edits and an obsolete response converge for visible and hidden models."""
    import random

    page = ready_page
    rng = random.Random(seed)
    if seed == 102:
        set_model_visible(page, B, False)
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    held = []

    def hold_first_score(route):
        """Retain the first score result while later setting changes continue."""
        payload = route.request.post_data_json
        if (
            not held
            and "B1-table-weight-store.data" in payload.get("changedPropIds", [])
            and "B1-table-computed-store.data" in payload["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", hold_first_score)
    weights, bounds = [3, 1], [10, 10]
    edit(page, "B1-table-M1-input", 3)
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held
    for _ in range(20):
        metric = rng.randrange(2)
        if rng.randrange(2):
            weights[metric] = rng.randrange(5)
            edit(page, f"B1-table-M{metric + 1}-input", weights[metric])
        else:
            bounds[metric] = rng.choice([5, 10, 20, 30])
            edit(page, f"B1-table-M{metric + 1}-bad-threshold", bounds[metric])
    if sum(weights) == 0:
        weights[0] = 1
        edit(page, "B1-table-M1-input", 1)
    expected_a = sum(
        weight * max(0, min(1, 1 - value / bound))
        for weight, value, bound in zip(weights, [2, 8], bounds, strict=True)
    ) / sum(weights)
    stored_score(page, "B1-table", expected_a)
    route, response = held[0]
    route.fulfill(response=response)
    page.unroute("**/_dash-update-component*", hold_first_score)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    # Independent arithmetic from the fixture's raw values, with no scorer import.
    for model, raw, b2, beta in [(A, [2, 8], 0.3, 0.9), (B, [6, 4], 0.5, 0.7)]:
        normalized = [
            max(0, min(1, 1 - value / bound))
            for value, bound in zip(raw, bounds, strict=True)
        ]
        expected = sum(
            weight * value for weight, value in zip(weights, normalized, strict=True)
        ) / sum(weights)
        alpha = (expected + b2) / 2
        stored_score(page, "B1-table", expected, model)
        stored_score(page, "Alpha-summary-table", alpha, model)
        stored_score(page, "mace-multihead-test-suite-summary-table", alpha, model)
        stored_score(page, "summary-table", (alpha + beta) / 2, model)
        stored_score(
            page, "test-suite-summary-table", (expected + alpha + beta) / 3, model
        )
    for index in range(2):
        expect(page.locator(f'[id="B1-table-M{index + 1}-input"]')).to_have_value(
            str(weights[index])
        )
        expect(
            page.locator(f'[id="B1-table-M{index + 1}-bad-threshold"]')
        ).to_have_value(str(bounds[index]))


@pytest.mark.parametrize("commit", ["Enter", "Tab"])
@pytest.mark.parametrize("source", ["correction", "restoration"])
def test_threshold_can_return_to_pre_sync_value(
    ready_page, page_errors, commit, source
):
    """One commit must accept the old default after programmatic bound restoration."""
    page = ready_page
    visit(page, "/category/alpha")
    if source == "correction":
        edit(page, "B1-table-M1-good-threshold", 15)
        expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value(
            "15.0001"
        )
        expected_good = "9.9999"
    else:
        edit(page, "B1-table-M1-bad-threshold", 20)
        stored_score(page, "B1-table", 0.55)
        visit(page, "/")
        visit(page, "/category/alpha")
        expect(page.locator('[id="B1-table-M1-bad-threshold"]')).to_have_value("20")
        expected_good = "0"
    control = page.locator('[id="B1-table-M1-bad-threshold"]')
    control.fill("10")
    control.press(commit)
    page.wait_for_function(
        """() =>
        JSON.parse(sessionStorage.getItem('B1-table-thresholds-store')).M1.bad === 10
    """,
        timeout=5000,
    )
    expect(page.locator('[id="B1-table-M1-good-threshold"]')).to_have_value(
        expected_good
    )


@pytest.mark.parametrize("kind", ["weight", "threshold", "global"])
def test_first_edit_commits_on_blur(ready_page, page_errors, kind):
    """The first edit on a fresh control must commit when the user clicks away."""
    page = ready_page
    if kind == "global":
        page.locator("#global-weights > summary").click()
        field, value, table, expected = (
            "global-summary-table-Alpha Score-input",
            "3",
            "summary-table",
            0.525,
        )
    else:
        visit(page, "/category/alpha")
        if kind == "weight":
            field, value, table, expected = "B1-table-M1-input", "3", "B1-table", 0.65
        else:
            field, value, table, expected = (
                "B1-table-M1-bad-threshold",
                "20",
                "B1-table",
                0.55,
            )
    page.locator(f'[id="{field}"]').fill(value)
    page.locator("#page-content h1").first.click()
    score(page, table, expected)


def toggle_reference(page, group):
    """Toggle one method in the open reference controls."""
    page.locator("#reference-picker").click()
    page.get_by_role("option", name=re.compile(rf"^{re.escape(group)} \(")).get_by_role(
        "checkbox"
    ).press("Space")
    page.keyboard.press("Escape")


def test_reference_change_restyles_equal_scores(ready_page, page_errors):
    """B3's two columns have identical scores, so only their styles change."""
    page = ready_page
    visit(page, "/category/beta")
    score(page, "B3-table", 0.9)
    cell = page.locator('#B3-table td[data-dash-column="M2"]').first
    expect(cell).to_have_css("opacity", "1")
    page.locator("#reference-summary").click()
    note = page.locator("#B3-table-M2-reference-note")
    expect(note).to_have_text("Excluded by reference filter")
    for opacity in ("0.4", "1"):
        toggle_reference(page, "Unspecified")
        page.locator("#reference-apply").click()
        expect(cell).to_have_css("opacity", opacity)
        expect(note).to_be_visible(visible=opacity == "0.4")
        score(page, "B3-table", 0.9)


def test_threshold_edit_wins_over_delayed_reference_filter(ready_page, page_errors):
    """An older PBE-only response must not revert a newer threshold edit."""
    page = ready_page
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.5)
    page.locator("#reference-summary").click()
    page.locator("#reference-picker").click()
    page.get_by_role("button", name="Deselect All", exact=True).click()
    page.keyboard.press("Escape")
    toggle_reference(page, "PBE")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 1 metric across 1 benchmark",
            "Nonzero weight: 1 metric across 1 benchmark",
        ]
    )
    held = []

    def delay_filter(route):
        """Hold B1's response with the old bad threshold of 10."""
        payload = route.request.post_data_json
        if (
            not held
            and "reference-filter.data" in payload.get("changedPropIds", [])
            and "B1-table-computed-store.data" in payload["output"]
        ):
            held.append((route, route.fetch()))
        else:
            route.continue_()

    page.route("**/_dash-update-component*", delay_filter)
    page.locator("#reference-apply").click()
    for _ in range(50):
        if held:
            break
        page.wait_for_timeout(100)
    assert held
    edit(page, "B1-table-M1-bad-threshold", 20)
    stored_score(page, "B1-table", 0.9)
    route, response = held[0]
    route.fulfill(response=response)
    page.unroute("**/_dash-update-component*", delay_filter)
    page.wait_for_function("""() => Object.entries(window.store.getState().callbacks)
        .every(([key, value]) => ['stored', 'completed'].includes(key) ||
            (Array.isArray(value) && value.length === 0))""")
    # Only B1 M1 contributes to either summary. Its score is 1 - 2/20.
    stored_score(page, "B1-table", 0.9)
    stored_score(page, "Alpha-summary-table", 0.9)
    score(page, "B1-table", 0.9)
    visit(page, "/")
    score(page, "summary-table", 0.9)
    score(page, "test-suite-summary-table", 0.9)


def test_reference_search_headings(ready_page, page_errors):
    """Filtering out trailing families removes their headings too."""
    page = ready_page
    page.locator("#reference-summary").click()
    page.locator("#reference-picker").click()
    headings = page.locator(".mlpeg-reference-heading")
    families = ["GGA", "GGA + U", "Meta-GGA", "Unspecified"]
    expect(headings).to_have_text(families)
    search = page.locator(".dash-dropdown-search:visible")
    search.fill("PBE")
    expect(headings).to_have_text(["GGA", "GGA + U"])
    search.clear()
    expect(headings).to_have_text(families)


def test_reference_selection(ready_page, page_errors):
    """Mask off-screen benchmarks and retain manual weights across selection changes."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 3)
    score(page, "B1-table", 0.65)
    visit(page, "/")
    page.locator("#reference-summary").click()

    picker = page.locator("#reference-picker")
    picker.click()
    for family in ("GGA", "GGA + U", "Meta-GGA"):
        heading = page.get_by_role("heading", name=family, exact=True)
        expect(heading).to_be_visible()
        assert not heading.evaluate("el => Boolean(el.closest('label, [role=option]'))")
    page.get_by_role("heading", name="GGA", exact=True).click()
    for group in ("PBE", "r²SCAN", "PBE+U", "PBEsol", "Unspecified"):
        expect(
            page.get_by_role("option", name=re.compile(rf"^{re.escape(group)} \("))
        ).to_have_attribute("aria-selected", "true")
    page.get_by_role("button", name="Deselect All", exact=True).click()
    page.keyboard.press("Escape")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 0 metrics across 0 benchmarks",
            "Nonzero weight: 0 metrics across 0 benchmarks",
        ]
    )
    page.locator("#reference-apply").click()
    expect(page.locator("#reference-summary")).to_have_text(
        "Filter metrics by reference method · None"
    )
    page.wait_for_function("""() => JSON.parse(sessionStorage.getItem(
        'B1-table-computed-store')).every(row => row.Score === null)""")
    toggle_reference(page, "PBE")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 1 metric across 1 benchmark",
            "Nonzero weight: 1 metric across 1 benchmark",
        ]
    )
    page.locator("#reference-apply").click()
    score(page, "summary-table", 0.8)
    score(page, "test-suite-summary-table", 0.8)
    stored_score(page, "B1-table", 0.8)
    toggle_reference(page, "r²SCAN")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 3 metrics across 2 benchmarks",
            "Nonzero weight: 3 metrics across 2 benchmarks",
        ]
    )
    page.locator("#reference-apply").click()
    score(page, "summary-table", 0.775)
    page.get_by_text("Weight presets", exact=True).click()
    page.get_by_role("button", name="Test Beta", exact=True).click()
    page.locator("#weight-preset-apply").click()
    score(page, "summary-table", 0.9)
    page.locator("#weight-preset-reset").click()
    score(page, "summary-table", 0.775)
    visit(page, "/category/alpha")
    score(page, "B1-table", 0.65)
    expect(page.locator('[id="B1-table-M1-input"]')).to_have_value("3")
    visit(page, "/")
    picker.click()
    page.get_by_role("button", name="Select All", exact=True).click()
    page.keyboard.press("Escape")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 6 metrics across 3 benchmarks",
            "Nonzero weight: 6 metrics across 3 benchmarks",
        ]
    )
    page.locator("#reference-apply").click()
    expect(page.locator("#reference-summary")).to_have_text(
        "Filter metrics by reference method"
    )
    stored_score(page, "B2-table", 0.3)
    stored_score(page, "Alpha-summary-table", 0.475)
    score(page, "summary-table", 0.6875)


def test_reference_counts_follow_weight_edits(ready_page, page_errors):
    """Zero weights count as matches but do not contribute to benchmark scores."""
    page = ready_page
    visit(page, "/category/alpha")
    edit(page, "B1-table-M1-input", 0)
    score(page, "B1-table", 0.2)
    page.locator("#reference-summary").click()
    page.locator("#reference-picker").click()
    expect(page.get_by_role("option", name="PBE (1)", exact=True)).to_be_visible()
    expect(page.get_by_role("option", name="r²SCAN (2)", exact=True)).to_be_visible()
    page.get_by_role("button", name="Deselect All", exact=True).click()
    page.keyboard.press("Escape")
    toggle_reference(page, "PBE")
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 1 metric across 1 benchmark",
            "Nonzero weight: 0 metrics across 0 benchmarks",
        ]
    )
    expect(page.locator("#B1-table-M2-reference-note")).to_be_hidden()
    page.locator("#reference-apply").click()
    expect(page.locator("#B1-table-M2-reference-note")).to_be_visible()
    expect(page.locator("#B1-table-M1-reference-note")).to_be_hidden()
    expect(page.locator("#B1-table-M1-input")).to_have_value("0")
    expect(page.locator("#B1-table-M2-input")).to_have_value("1")
    edit(page, "B1-table-M1-input", 2)
    expect(page.locator("#reference-preview > div")).to_have_text(
        [
            "Matching: 1 metric across 1 benchmark",
            "Nonzero weight: 1 metric across 1 benchmark",
        ]
    )
