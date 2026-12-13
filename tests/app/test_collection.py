"""Collection page: picking benchmarks scores them together."""

from __future__ import annotations

from conftest import wait_for_app_ready
from playwright.sync_api import Locator, Page, expect

TIMEOUT = 60_000
OXIDATION = "Iron Oxidation States"


def open_collection(page: Page) -> None:
    """
    Navigate to the collection page.

    Parameters
    ----------
    page
        Loaded, hydrated page.
    """
    page.get_by_role("link", name="Custom suite", exact=True).click()
    expect(page.get_by_role("heading", name="Custom suite")).to_be_visible(
        timeout=TIMEOUT
    )


def result(page: Page, name: str) -> Locator:
    """
    Find a benchmark's toggle in the query results.

    Parameters
    ----------
    page
        Page showing the collection.
    name
        Benchmark name.

    Returns
    -------
    Locator
        The result toggle.
    """
    return page.locator(".mlpeg-collection-result", has_text=name)


def add_oxidation(page: Page) -> None:
    """
    Add the one benchmark with an experimental reference.

    Parameters
    ----------
    page
        Page showing the collection.
    """
    page.locator("#collection-query").fill("theory:Experimental")
    page.locator("#collection-add").click()
    expect(page.locator(".mlpeg-bench-card")).to_have_count(1, timeout=TIMEOUT)


def test_empty_collection_shows_no_table(ready_page: Page) -> None:
    """Before anything is picked the page offers a prompt, not a blank score."""
    open_collection(ready_page)

    empty = ready_page.locator("#collection-empty")
    expect(empty).to_be_visible()
    expect(empty).to_contain_text("No benchmarks picked yet")
    expect(ready_page.locator("#collection-summary")).to_be_hidden()
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(0)
    expect(ready_page.locator("#collection-add")).to_be_disabled()


def test_query_previews_matches(ready_page: Page) -> None:
    """Typing lists matches like the sidebar does, before anything is added."""
    open_collection(ready_page)

    ready_page.locator("#collection-query").fill("theory:Experimental")

    match = result(ready_page, OXIDATION)
    expect(match).to_be_visible(timeout=TIMEOUT)
    expect(match).to_contain_text("Physicality")
    expect(match.locator(".mlpeg-search-badge").first).to_be_visible()
    expect(ready_page.locator(".mlpeg-collection-result")).to_have_count(1)
    expect(ready_page.locator("#collection-add")).to_have_text("Add all 1")
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(0)


def test_adding_by_query_scores_the_matches(ready_page: Page) -> None:
    """Add all collects every match, and only those."""
    open_collection(ready_page)

    add_oxidation(ready_page)

    expect(ready_page.locator("#collection-summary")).to_be_visible(timeout=TIMEOUT)
    expect(ready_page.locator("#collection-picker")).to_contain_text(OXIDATION)
    expect(result(ready_page, OXIDATION)).to_contain_text("Added")
    expect(ready_page.locator("#collection-add")).to_be_disabled()

    headers = ready_page.locator("#collection-table th")
    expect(headers.filter(has_text="Iron Oxidation")).to_have_count(1)
    expect(headers.filter(has_text="IONPI19")).to_have_count(0)

    # With one member, the collection score is that benchmark's score
    scored = ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    expect(scored.first).to_contain_text("0.224", timeout=TIMEOUT)


def test_result_toggles_membership(ready_page: Page) -> None:
    """Clicking a result adds it; clicking it again takes it back out."""
    open_collection(ready_page)
    ready_page.locator("#collection-query").fill("ionpi")

    result(ready_page, "IONPI19").click()
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(1, timeout=TIMEOUT)
    expect(result(ready_page, "IONPI19")).to_contain_text("Added")

    result(ready_page, "IONPI19").click()
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(0, timeout=TIMEOUT)
    expect(result(ready_page, "IONPI19")).not_to_contain_text("Added")


def test_card_remove_button(ready_page: Page) -> None:
    """A card's own remove button takes it out of the collection."""
    open_collection(ready_page)
    add_oxidation(ready_page)

    ready_page.get_by_role("button", name=f"Remove {OXIDATION}").click()

    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(0, timeout=TIMEOUT)
    expect(ready_page.locator("#collection-summary")).to_be_hidden()


def test_clearing_empties_the_collection(ready_page: Page) -> None:
    """Clear puts the page back to its empty state."""
    open_collection(ready_page)
    add_oxidation(ready_page)

    ready_page.locator("#collection-clear").click()

    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(0, timeout=TIMEOUT)
    expect(ready_page.locator("#collection-summary")).to_be_hidden()
    expect(ready_page.locator("#collection-empty")).to_contain_text(
        "No benchmarks picked yet"
    )


def test_collection_survives_navigation(ready_page: Page) -> None:
    """Leaving the page and coming back keeps the collection."""
    open_collection(ready_page)
    add_oxidation(ready_page)

    ready_page.get_by_role("link", name="Physicality", exact=True).click()
    expect(ready_page.get_by_role("heading", name="Physicality")).to_be_visible(
        timeout=TIMEOUT
    )
    open_collection(ready_page)

    expect(ready_page.locator("#collection-picker")).to_contain_text(
        OXIDATION, timeout=TIMEOUT
    )
    expect(ready_page.locator("#collection-summary")).to_be_visible(timeout=TIMEOUT)


def test_weights_follow_membership(ready_page: Page) -> None:
    """Only collected benchmarks get weight boxes, and the table fits them."""
    open_collection(ready_page)
    add_oxidation(ready_page)

    grid = ready_page.locator("#collection-table-weight-grid")
    expect(grid.locator("input:visible")).to_have_count(1, timeout=TIMEOUT)
    expect(
        grid.locator(f'[id="collection-table-{OXIDATION} Score-input"]')
    ).to_be_visible()

    # Sized to the shown columns, not to every benchmark in the app
    wrapper = ready_page.locator("#collection-table-wrapper").bounding_box()
    table = ready_page.locator("#collection-table table").first.bounding_box()
    assert wrapper["width"] <= table["width"] + 2


def test_stale_saved_scores_are_rescored(ready_page: Page, app_url: str) -> None:
    """Scores saved by an older session are recomputed on arrival, not shown."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    scored = ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    expect(scored.first).to_contain_text("0.224", timeout=TIMEOUT)

    # As left by a build that scored with different weights
    ready_page.evaluate(
        """() => {
            const key = 'collection-table-computed-store';
            const rows = JSON.parse(sessionStorage.getItem(key));
            rows.forEach(row => { row.Score = null; });
            sessionStorage.setItem(key, JSON.stringify(rows));
        }"""
    )
    ready_page.goto(f"{app_url}/custom-suite")
    wait_for_app_ready(ready_page)

    scored = ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    expect(scored.first.locator('td[data-dash-column="Score"]')).to_have_text(
        "0.224", timeout=TIMEOUT
    )


def test_reset_keeps_non_members_out(ready_page: Page) -> None:
    """Reset restores members to full weight without scoring everything else."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    box = ready_page.locator(f'[id="collection-table-{OXIDATION} Score-input"]')
    box.fill("3")
    box.press("Enter")
    expect(box).to_have_value("3", timeout=TIMEOUT)

    ready_page.locator("#collection-table-reset-button").click()

    expect(box).to_have_value("1", timeout=TIMEOUT)
    weights = ready_page.evaluate(
        "() => JSON.parse(sessionStorage.getItem('collection-table-weight-store'))"
    )
    assert {key for key, value in weights.items() if value} == {f"{OXIDATION} Score"}
    scored = ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    expect(scored.first.locator('td[data-dash-column="Score"]')).to_have_text(
        "0.224", timeout=TIMEOUT
    )
