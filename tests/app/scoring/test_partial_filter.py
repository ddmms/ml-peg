"""Browser journeys for partial element filtering.

B4 holds four systems with absolute errors giving MAEs of 4, 6, 5 and 6, scoring
0.6, 0.4, 0.5 and 0.4. Dropping the systems containing oxygen leaves MAEs of 2, 4,
0 and 6, scoring 0.8, 0.6, 1.0 and 0.4. Expected values are hand calculated.
"""

from __future__ import annotations

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect
import pytest

# Apply button label while the staged selection is uncommitted, from `flag_unapplied`
PENDING_LABEL = "Apply •"

A = "mace-mp-0a"
B = "mace-mp-0b3"
C = "mace-mpa-0"
# Its errors are the same for every system, so filtering never changes its score
D = "mace-omat-0"
# It failed both oxygen systems, leaving it no MAE until they are filtered out
E = "mace-omol"


def visit(page, path) -> None:
    """Use SPA navigation, retaining the same browser session."""
    page.locator(f'#sidebar-nav a[href="{path}"]').first.click()
    expect(page.locator("#page-content h1").first).to_be_visible()


def commit(page) -> None:
    """Apply the staged selection, once staging it has actually registered.

    Apply reads the pending selection as State and does nothing if it still
    matches the committed one, so clicking too early would silently no-op. The
    button is marked while the two differ, and unmarked once they agree.
    """
    expect(page.locator("#element-filter-apply")).to_have_text(PENDING_LABEL)
    page.locator("#element-filter-apply").click()
    expect(page.locator("#element-filter-apply")).to_have_text("Apply")


def apply_filter(page, *elements: str) -> None:
    """Deselect elements through the real filter controls."""
    # Clicking the summary toggles, so re-opening a panel left open closes it
    if not page.locator("#element-filter-details").evaluate("el => el.open"):
        page.locator("#element-filter-details summary").click()
    for element in elements:
        page.get_by_role("button", name=element, exact=True).click()
    commit(page)


def clear_filter(page) -> None:
    """Clear the filter through the real controls."""
    page.locator("#element-filter-clear").click()
    commit(page)


def score(page, table, expected, model=A) -> None:
    """Wait for the named model's rendered score, allowing display rounding."""
    try:
        page.wait_for_function(
            """([table, model, expected]) => {
            const rows = document.querySelectorAll(`[id="${table}"] tbody tr`);
            const row = [...rows].find(r =>
                r.querySelector('[data-dash-column="MLIP"]')?.textContent.trim()
                    === model);
            const text = row?.querySelector('[data-dash-column="Score"]')
                ?.textContent.trim();
            return text && Math.abs(Number(text) - expected) < 0.00051;
        }""",
            arg=[table, model, expected],
            timeout=15000,
        )
    except PlaywrightTimeoutError:
        rendered = page.locator(f'[id="{table}"]').inner_text()
        pytest.fail(f"Expected {table}/{model}={expected}; rendered: {rendered}")


def metric(page, table, model) -> str:
    """Read a model's rendered MAE cell."""
    return (
        row(page, table, model).locator('[data-dash-column="MAE"]').inner_text().strip()
    )


def row(page, table, model):
    """Locate a model's row in the named table."""
    return page.locator(f'[id="{table}"] tbody tr', has_text=model)


def test_rescores_surviving_systems(partial_page, page_errors) -> None:
    """Filtering drops only the systems holding the element, and rescores."""
    page = partial_page
    visit(page, "/category/gamma")
    for model, before in [(A, 0.6), (B, 0.4), (C, 0.5), (D, 0.4)]:
        score(page, "B4-table", before, model)

    apply_filter(page, "O")

    for model, after in [(A, 0.8), (B, 0.6), (C, 1.0), (D, 0.4)]:
        score(page, "B4-table", after, model)


def test_recovers_failed_model(partial_page, page_errors) -> None:
    """A model hidden for failing every system reappears when its failures go."""
    page = partial_page
    visit(page, "/category/gamma")
    expect(row(page, "B4-table", E)).to_have_count(0)

    apply_filter(page, "O")

    expect(row(page, "B4-table", E)).to_have_count(1)
    score(page, "B4-table", 0.9, E)

    clear_filter(page)
    expect(row(page, "B4-table", E)).to_have_count(0)


def test_recovered_score_does_not_outlast_the_filter(partial_page, page_errors) -> None:
    """Clearing the filter takes the recovered score out of the summary."""
    page = partial_page
    expect(row(page, "summary-table", E)).to_have_count(0)

    apply_filter(page, "O")
    expect(row(page, "summary-table", E)).to_have_count(1)

    clear_filter(page)
    expect(row(page, "summary-table", E)).to_have_count(0)


def test_unrecovered_model_stays_hidden(partial_page, page_errors) -> None:
    """A filter leaving a model's failures in place keeps it hidden.

    Recovered through oxygen first, so the row has to be taken away again.
    """
    page = partial_page
    visit(page, "/category/gamma")
    apply_filter(page, "O")
    expect(row(page, "B4-table", E)).to_have_count(1)

    # Swap oxygen for hydrogen, dropping only one of the two systems it failed
    apply_filter(page, "O", "H")

    expect(row(page, "B4-table", E)).to_have_count(0)
    score(page, "B4-table", 0.6)


def test_propagates_to_summary(partial_page, page_errors) -> None:
    """Recomputed benchmark scores reach the overall summary table."""
    page = partial_page
    score(page, "summary-table", 0.6)

    apply_filter(page, "O")

    score(page, "summary-table", 0.8)
    score(page, "summary-table", 0.4, D)


def test_round_trip(partial_page, page_errors) -> None:
    """Clearing the filter restores the original metrics and scores."""
    page = partial_page
    visit(page, "/category/gamma")
    before = metric(page, "B4-table", A)

    apply_filter(page, "O")
    score(page, "B4-table", 0.8)

    clear_filter(page)

    score(page, "B4-table", 0.6)
    assert metric(page, "B4-table", A) == before


def test_no_systems_blanks_benchmark(partial_page, page_errors) -> None:
    """Filtering every system reports no metric, rather than a failed one."""
    page = partial_page
    visit(page, "/category/gamma")
    assert metric(page, "B4-table", A) == "4.00"

    apply_filter(page, "H", "C")

    expect(
        page.locator('[id="B4-table"] tbody tr', has_text=A).locator(
            '[data-dash-column="MAE"]'
        )
    ).to_have_text("")


def test_unmatched_filter_changes_nothing(partial_page, page_errors) -> None:
    """A filter dropping systems that do not shift the mean leaves scores alone.

    Filtered through oxygen first, so the score has to move back to 0.6 rather
    than the assertion passing on a value the page is already showing.
    """
    page = partial_page
    visit(page, "/category/gamma")

    apply_filter(page, "O")
    score(page, "B4-table", 0.8)
    clear_filter(page)

    apply_filter(page, "H")

    score(page, "B4-table", 0.6)
