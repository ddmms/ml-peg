"""Collection page: picking benchmarks scores them together."""

from __future__ import annotations

from pathlib import Path
import time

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
    ready_page.evaluate(
        """() => {
            window.weightWrites = [];
            const original = sessionStorage.setItem.bind(sessionStorage);
            sessionStorage.setItem = (key, value) => {
                if (key === 'collection-table-weight-store') {
                    window.weightWrites.push(JSON.parse(value));
                }
                return original(key, value);
            };
        }"""
    )

    ready_page.locator("#collection-table-reset-button").click()

    expect(box).to_have_value("1", timeout=TIMEOUT)
    # One writer: the members never pass through zero on the way
    writes = ready_page.evaluate("() => window.weightWrites")
    assert writes
    assert all(write[f"{OXIDATION} Score"] for write in writes), writes
    weights = ready_page.evaluate(
        "() => JSON.parse(sessionStorage.getItem('collection-table-weight-store'))"
    )
    assert {key for key, value in weights.items() if value} == {f"{OXIDATION} Score"}
    scored = ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    expect(scored.first.locator('td[data-dash-column="Score"]')).to_have_text(
        "0.224", timeout=TIMEOUT
    )


def score_cells(page: Page, model: str, columns: list[str]) -> list[float]:
    """
    Read a model's displayed values in the collection table.

    Parameters
    ----------
    page
        Page showing the collection.
    model
        Model whose row to read.
    columns
        Column ids to read, in order.

    Returns
    -------
    list[float]
        The cells' values.
    """
    row = page.locator("#collection-table tbody tr", has_text=model).first
    return [
        float(row.locator(f'td[data-dash-column="{column}"]').inner_text())
        for column in columns
    ]


def set_weight(page: Page, name: str, value: str) -> None:
    """
    Type a weight for a member and apply it.

    Parameters
    ----------
    page
        Page showing the collection.
    name
        Benchmark name.
    value
        Weight to enter.
    """
    box = page.locator(f'[id="collection-table-{name} Score-input"]')
    box.fill(value)
    box.press("Enter")
    expect(box).to_have_value(value, timeout=TIMEOUT)


def add_by_result(page: Page, query: str, name: str) -> None:
    """
    Search for a benchmark and click its result to add it.

    Parameters
    ----------
    page
        Page showing the collection.
    query
        Search text.
    name
        Benchmark to click.
    """
    page.locator("#collection-query").fill(query)
    result(page, name).click()
    expect(result(page, name)).to_contain_text("Added", timeout=TIMEOUT)


def test_score_is_weighted_mean_of_members(ready_page: Page) -> None:
    """With two members the score follows their weights, and nothing else."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    add_by_result(ready_page, "ionpi", "IONPI19")
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    columns = ["Score", "IONPI19 Score", f"{OXIDATION} Score"]
    model = "mace-matpes-r2scan"

    def assert_weighted(weights: tuple[float, float]) -> None:
        """Wait for the score to match the members' weighted mean."""
        deadline = time.monotonic() + TIMEOUT / 1000
        while True:
            score, ionpi, oxidation = score_cells(ready_page, model, columns)
            mean = (weights[0] * ionpi + weights[1] * oxidation) / sum(weights)
            # Cells are shown to 3 dp, so the mean of them can be 0.001 out
            if abs(score - mean) <= 0.0015:
                return
            assert time.monotonic() < deadline, (score, mean)
            ready_page.wait_for_timeout(200)

    assert_weighted((1, 1))
    set_weight(ready_page, OXIDATION, "3")
    assert_weighted((1, 3))


def test_zero_weight_survives_membership_change(ready_page: Page) -> None:
    """A member deliberately weighted zero stays zero when another is added."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    set_weight(ready_page, OXIDATION, "0")

    add_by_result(ready_page, "ionpi", "IONPI19")

    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    box = ready_page.locator(f'[id="collection-table-{OXIDATION} Score-input"]')
    expect(box).to_have_value("0")
    expect(
        ready_page.locator('[id="collection-table-IONPI19 Score-input"]')
    ).to_have_value("1")


def test_models_without_member_results_are_hidden(ready_page: Page) -> None:
    """Rows only scored by benchmarks outside the suite are not listed."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    expect(
        ready_page.locator("#collection-table tbody tr", has_text="mace-mh-1-omat")
    ).to_have_count(1, timeout=TIMEOUT)

    cells = ready_page.locator(
        f'#collection-table td[data-dash-column="{OXIDATION} Score"]'
    )
    texts = cells.all_inner_texts()
    assert texts
    assert all(text not in ("", "NaN") for text in texts)


def test_csv_download_has_only_members(ready_page: Page) -> None:
    """The exported table carries the suite's columns, not every benchmark."""
    open_collection(ready_page)
    add_oxidation(ready_page)

    with ready_page.expect_download(timeout=TIMEOUT) as download:
        ready_page.locator("#collection-table-download-button").click()

    header = Path(download.value.path()).read_text().splitlines()[0].split(",")
    assert header == ["MLIP", "Score", f"{OXIDATION} Score"]


def test_open_card_stays_open_when_adding(ready_page: Page) -> None:
    """Adding a benchmark leaves the cards already on the page as they were."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    toggle = ready_page.locator('[id*="bench-toggle"]', has_text=OXIDATION)
    expect(toggle).to_have_attribute("aria-expanded", "true", timeout=TIMEOUT)

    add_by_result(ready_page, "ionpi", "IONPI19")

    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    expect(toggle).to_have_attribute("aria-expanded", "true")
    ionpi = ready_page.locator('[id*="bench-toggle"]', has_text="IONPI19")
    expect(ionpi).to_have_attribute("aria-expanded", "false")


def test_weights_survive_navigation_and_reload(ready_page: Page, app_url: str) -> None:
    """Tuned weights, including a deliberate zero, are kept between visits."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    add_by_result(ready_page, "ionpi", "IONPI19")
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    set_weight(ready_page, OXIDATION, "3")
    set_weight(ready_page, "IONPI19", "0")
    oxidation = ready_page.locator(f'[id="collection-table-{OXIDATION} Score-input"]')
    ionpi = ready_page.locator('[id="collection-table-IONPI19 Score-input"]')

    ready_page.get_by_role("link", name="Physicality", exact=True).click()
    expect(ready_page.get_by_role("heading", name="Physicality")).to_be_visible(
        timeout=TIMEOUT
    )
    open_collection(ready_page)
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    ready_page.wait_for_timeout(1000)
    expect(oxidation).to_have_value("3")
    expect(ionpi).to_have_value("0")

    ready_page.goto(f"{app_url}/custom-suite")
    wait_for_app_ready(ready_page)
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    ready_page.wait_for_timeout(1000)
    expect(oxidation).to_have_value("3")
    expect(ionpi).to_have_value("0")


def test_removed_benchmark_cannot_count_after_reset(
    ready_page: Page, app_url: str
) -> None:
    """A column left by an older build stays out of the score, even on reset."""
    open_collection(ready_page)
    add_oxidation(ready_page)
    score = ready_page.locator(
        "#collection-table tbody tr", has_text="mace-mh-1-omat"
    ).first.locator('td[data-dash-column="Score"]')
    expect(score).to_have_text("0.224", timeout=TIMEOUT)

    # As left in the session by a build that had a benchmark this one lacks
    ready_page.evaluate(
        """() => {
            const rowsKey = 'collection-table-computed-store';
            const rows = JSON.parse(sessionStorage.getItem(rowsKey));
            rows.forEach(row => { row['Gone Score'] = 1.0; });
            sessionStorage.setItem(rowsKey, JSON.stringify(rows));
            const weightsKey = 'collection-table-weight-store';
            const weights = JSON.parse(sessionStorage.getItem(weightsKey));
            weights['Gone Score'] = 0;
            sessionStorage.setItem(weightsKey, JSON.stringify(weights));
        }"""
    )
    ready_page.goto(f"{app_url}/custom-suite")
    wait_for_app_ready(ready_page)
    expect(score).to_have_text("0.224", timeout=TIMEOUT)

    ready_page.locator("#collection-table-reset-button").click()
    ready_page.wait_for_timeout(2000)

    expect(score).to_have_text("0.224")
    rows = ready_page.evaluate(
        "() => JSON.parse(sessionStorage.getItem('collection-table-computed-store'))"
    )
    assert not any("Gone Score" in row for row in rows)


def test_category_picker_stages_changes(ready_page: Page) -> None:
    """Browse across categories, cancel a draft, then apply and remove a chip."""
    page = ready_page
    open_collection(page)
    browse = page.get_by_role("button", name="Browse by category")
    browse.click()
    dialog = page.get_by_role("dialog")
    physicality = dialog.get_by_role("button", name="Physicality, 2 benchmarks")
    expect(physicality.locator(".suite-count")).to_have_text("2")
    physicality.click()
    dialog.get_by_label(OXIDATION).check()
    expect(dialog).to_contain_text("1 selected")
    dialog.get_by_text("← Categories").click()
    expect(physicality.locator(".suite-count")).to_have_text("2")
    page.keyboard.press("Escape")
    expect(dialog).to_have_count(0)
    expect(page.locator(".mlpeg-bench-card")).to_have_count(0)

    browse.click()
    dialog.get_by_role("button", name="Physicality, 2 benchmarks").click()
    expect(dialog.get_by_label(OXIDATION)).not_to_be_checked()
    dialog.get_by_text("Select all in category").click()
    dialog.get_by_text("← Categories").click()
    expect(physicality.locator(".suite-count")).to_have_text("2")
    dialog.get_by_role("button", name="Bulk Crystals,").click()
    dialog.get_by_text("Select all in category").click()
    expect(dialog).to_contain_text("3 selected")
    expect(page.locator(".mlpeg-bench-card")).to_have_count(0)
    dialog.get_by_text("Apply selection").click()
    expect(page.locator(".mlpeg-bench-card")).to_have_count(3, timeout=TIMEOUT)
    headings = page.locator("#collection-benchmarks > h2")
    expect(headings).to_have_text(["Bulk Crystals", "Physicality"])
    page.locator(".mlpeg-suite-chip", has_text=OXIDATION).click()
    expect(page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)
    expect(headings).to_have_text(["Bulk Crystals", "Physicality"])
    page.locator(".mlpeg-suite-chip", has_text="Extensivity").click()
    expect(headings).to_have_text(["Bulk Crystals"])
    page.locator("#collection-clear").click()
    expect(headings).to_have_count(0)


def test_category_picker_mobile(ready_page: Page, app_url: str) -> None:
    """The dialog fits on a phone, including the selection footer."""
    ready_page.goto(f"{app_url}/custom-suite")
    wait_for_app_ready(ready_page)
    ready_page.set_viewport_size({"width": 375, "height": 700})
    ready_page.locator("#collection-browse").click()
    dialog = ready_page.get_by_role("dialog")
    expect(dialog.locator(".suite-category")).to_have_count(3)
    expect(dialog.get_by_text("Apply selection")).to_be_in_viewport()
    assert dialog.evaluate("el => el.scrollWidth <= el.clientWidth")
    dialog.get_by_role("button", name="Physicality,").click()
    dialog.get_by_text("Select all in category").click()
    dialog.get_by_text("Clear all").click()
    expect(dialog).to_contain_text("0 selected")
    expect(dialog.get_by_text("Apply selection")).to_be_in_viewport()


def test_category_picker_search(ready_page: Page) -> None:
    """Search across categories and keep draft selections when clearing the query."""
    open_collection(ready_page)
    ready_page.locator("#collection-browse").click()
    dialog = ready_page.get_by_role("dialog")
    search = dialog.get_by_role("searchbox")
    search.fill("PHYSICALITY")
    expect(dialog.get_by_role("checkbox")).to_have_count(2)
    search.fill("phys oxid")
    expect(dialog.get_by_role("checkbox")).to_have_count(1)
    dialog.get_by_label(OXIDATION).check()
    search.fill("unmatched query")
    expect(dialog).to_contain_text("No matching categories or benchmarks")
    search.fill("ionpi")
    dialog.get_by_label("IONPI19").check()
    expect(dialog).to_contain_text("2 selected")
    search.fill("")
    expect(dialog.locator(".suite-category")).to_have_count(3)
    dialog.get_by_role("button", name="Physicality,").click()
    expect(dialog.get_by_label(OXIDATION)).to_be_checked()
    dialog.get_by_text("Apply selection").click()
    expect(ready_page.locator(".mlpeg-bench-card")).to_have_count(2, timeout=TIMEOUT)


def test_category_picker_back_discards_draft(ready_page: Page) -> None:
    """Back closes the picker without applying the draft to the saved suite."""
    page = ready_page
    open_collection(page)
    add_oxidation(page)
    page.locator("#collection-browse").click()
    dialog = page.get_by_role("dialog")
    dialog.get_by_role("searchbox").fill("ionpi")
    dialog.get_by_label("IONPI19").check()
    expect(dialog).to_contain_text("2 selected")
    page.go_back()
    expect(page.locator(".mlpeg-suite-dialog")).to_have_count(0)
    open_collection(page)
    expect(page.locator(".mlpeg-suite-chip")).to_have_count(1)
    expect(page.locator("#collection-picker")).to_contain_text(OXIDATION)


def test_collection_chip_keyboard_focus(ready_page: Page) -> None:
    """Removing a chip focuses its successor, predecessor or the browse button."""
    page = ready_page
    open_collection(page)
    page.locator("#collection-browse").click()
    dialog = page.get_by_role("dialog")
    for category in ("Bulk Crystals", "Physicality"):
        dialog.get_by_role("button", name=f"{category},").click()
        dialog.get_by_text("Select all in category").click()
        dialog.get_by_text("← Categories").click()
    dialog.get_by_text("Apply selection").click()
    chips = page.locator(".mlpeg-suite-chip")
    expect(chips).to_have_count(3, timeout=TIMEOUT)
    chips.nth(1).press("Enter")
    expect(chips).to_have_count(2)
    expect(chips.last).to_be_focused()
    chips.last.press("Space")
    expect(chips).to_have_count(1)
    expect(chips.first).to_be_focused()
    chips.first.press("Enter")
    expect(chips).to_have_count(0)
    expect(page.locator("#collection-browse")).to_be_focused()
